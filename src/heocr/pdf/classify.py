"""Page signals and the text-layer classes T1–T6 (heocr-engine proposal ``document-pipeline-package.md`` §3.3).

Every threshold is a named constant with its reason. They are provisional until D-bench
measures them (``planning/milestones/d1-foundations.md``). The classes are tried in a fixed
order, and the first one that applies wins.
"""

from __future__ import annotations

import ctypes
import re
import unicodedata
from dataclasses import dataclass, field

from heocr.pdf.lines import WORD_GAP_EM, BuiltLine
from heocr.textflags import is_private_use

# Fewer drawn characters than this is no usable text layer, when images or paths are present.
MIN_TEXT_CHARS = 5
# Image coverage at which an image is the page (a scan), and below which images are decoration.
PAGE_IMAGE = 0.85
FIGURE_IMAGE = 0.10
# This many vector paths with no text suggests text drawn as outlines. On a page without any text its outlines are
# counted as well: some programs draw a whole line of letters as one path.
VECTOR_TEXT_PATHS = 100
# Hebrew words (two letters or more) starting with a final letter: none in logical text; about a third
# of words end with one, so a reversed layer shows many.
FINAL_START_RATE = 0.15
MIN_HEBREW_WORDS = 5
# A poor OCR layer loses letters, final ones too, and a reversed one can stay under that rate. There the two ends of
# its words are compared: read backwards, final letters stand at the start of words and hardly ever at the end.
FINAL_START_MIN_WORDS = 5
FINAL_START_OVER_END = 4
# Broken mapping: U+FFFD above max(2, 0.5%) of the characters counts as unmapped.
BROKEN_MIN = 3
BROKEN_SHARE = 0.005
# Verify only small standalone space objects. The probe budget caps the raster work on a page.
SPACE_PROBE_MAX_PT = 48
SPACE_PROBE_LIMIT = 128
# An OCR layer (invisible text over a page image) is foreign OCR; below this Hebrew share it is garbage.
INVISIBLE_SHARE = 0.5
OCR_HEBREW_SHARE = 0.3
# A layer with little Hebrew is foreign (another language's OCR read the page) only when it holds Latin text:
# Latin letters in words without a digit, at least this many and this share of the layer's letters and digits.
# A table of amounts, dates and codes ("QX-418") has a few Latin letters and no Hebrew, and its layer may well
# be right; its digits decide instead (``ocr_layer_numbers_and_codes``).
FOREIGN_MIN_LATIN_WORD_LETTERS = 10
FOREIGN_MIN_LATIN_WORD_SHARE = 0.25
# A two-page spread is twice a standard portrait page at the same height (the volunteer's rule).
# Aspect alone cannot tell: A4 landscape has the same aspect as two A4 pages side by side.
# A5 is left out on purpose: two A5 pages are exactly A4 landscape, which is common (slides).
STANDARD_PORTRAIT = ((595.0, 842.0), (612.0, 792.0), (612.0, 1008.0), (842.0, 1191.0))
SPREAD_TOLERANCE = 0.02

_FINALS = frozenset("ךםןףץ")
_MATH_SIGNS = frozenset("\u00d7\u00f7")  # × and ÷ are Latin-1 but not letters
_HEBREW_LETTER = re.compile(r"[א-ת]")
_LATIN_LETTER = re.compile(r"[A-Za-z]")
_WORD = re.compile(r"[א-ת֑-ׇ׳״\"']+")
# A sign that no Hebrew word holds, between its letters: "עול%מות", or a character without Unicode. Brackets, *, \, _ and |
# are left out: print has them inside words ("ה[ו]א", "ו\או") or right against them.
_STRAY_SIGN = re.compile("\ufffd|[א-ת][֑-ׇ]*[-־]?[%#$~^@©®§¢£¥°•■□◊]+[א-ת]")


@dataclass
class ObjectStats:
    images: int = 0
    image_coverage: float = 0.0
    paths: int = 0
    outlines: int = 0  # separate shapes in the paths, counted up to ``VECTOR_TEXT_PATHS``
    text_objects: int = 0
    stream_text: str = ""
    painted_whitespace: bool = False
    image_boxes: list[list[float]] = field(default_factory=list)  # top-left origin, points
    image_digests: list[str] = field(default_factory=list)  # each image box's stream digest (repeated images)
    possible_cover: bool = False  # rectangle over type or matching black type on black


def _image_digest(obj) -> str:
    """A digest of an image object's stream data (as stored, still encoded) and pixel size: the
    same picture drawn again (a letterhead, a logo on every page) has the same digest."""
    import hashlib

    try:
        data = bytes(obj.get_data(decode_simple=False))
        width, height = obj.get_px_size()
    except Exception:  # an image pdfium cannot give: never taken for a repeat
        return ""
    return hashlib.blake2b(data + f"{width}x{height}".encode(), digest_size=16).hexdigest()


def _union_area(rects: list[tuple[float, float, float, float]]) -> float:
    """Exact area of a union of axis-aligned rectangles (coordinate compression)."""
    if not rects:
        return 0.0
    xs = sorted({x for r in rects for x in (r[0], r[2])})
    area = 0.0
    for left, right in zip(xs, xs[1:]):
        spans = sorted((r[1], r[3]) for r in rects if r[0] <= left and r[2] >= right)
        covered, current_start, current_end = 0.0, None, None
        for start, end in spans:
            if current_end is None or start > current_end:
                if current_end is not None:
                    covered += current_end - current_start
                current_start, current_end = start, end
            else:
                current_end = max(current_end, end)
        if current_end is not None:
            covered += current_end - current_start
        area += covered * (right - left)
    return area


def _type3_space_candidate(raw, obj, box) -> bool:
    """Type 3 glyphs have drawing programs and no embedded font-file stream."""
    x0, y0, x1, y1 = box
    if not (0 < x1 - x0 <= SPACE_PROBE_MAX_PT and 0 < y1 - y0 <= SPACE_PROBE_MAX_PT):
        return False
    if raw.FPDFTextObj_GetTextRenderMode(obj) != 0:
        return False
    font = raw.FPDFTextObj_GetFont(obj)
    size = ctypes.c_size_t()
    return bool(font and raw.FPDFFont_GetIsEmbedded(font) == 1
                and raw.FPDFFont_GetFontData(font, None, 0, ctypes.byref(size)) and size.value == 0)


def _paints_ink(raw, page, obj) -> bool:
    """Test the object in isolation so ink from neighboring letters cannot count."""
    bitmap = raw.FPDFTextObj_GetRenderedBitmap(page.pdf, page, obj, 2.0)
    if not bitmap:
        return False
    try:
        if raw.FPDFBitmap_GetFormat(bitmap) != raw.FPDFBitmap_BGRA:
            return False
        stride = raw.FPDFBitmap_GetStride(bitmap)
        row_bytes = raw.FPDFBitmap_GetWidth(bitmap) * 4
        size = stride * raw.FPDFBitmap_GetHeight(bitmap)
        pixels = ctypes.string_at(raw.FPDFBitmap_GetBuffer(bitmap), size)
        # The fourth byte of each BGRA pixel is alpha. Skip any row padding.
        return any(any(pixels[row + 3 : row + row_bytes : 4]) for row in range(0, size, stride))
    finally:
        raw.FPDFBitmap_Destroy(bitmap)


def _outlines(raw, path, most: int) -> int:
    """How many separate shapes a path draws, counted up to ``most``: each begins with a move of the pen."""
    found = 0
    for n in range(raw.FPDFPath_CountSegments(path)):
        if found >= most:
            break
        found += raw.FPDFPathSegment_GetType(raw.FPDFPath_GetPathSegment(path, n)) == raw.FPDF_SEGMENT_MOVETO
    return found


class _CoverCheck:
    """Rule out backgrounds in the existing object pass, before reading the layer again."""

    def __init__(self):
        self.pending = []
        self.rows = {}
        self.uncertain = False

    def add(self, obj, box=None):
        if box is None:
            from pypdfium2 import PdfiumError

            try:
                box = obj.get_bounds()
            except PdfiumError:
                self.uncertain = True
                return
        # Reuse the bounds already read for the text. Defer transformed or
        # unusually large objects to the full check in page coordinates.
        if obj.container is not None or not 0 <= box[3] - box[1] <= 128:
            self.uncertain = True
        elif not self.uncertain:
            self.pending.append(box)

    def overlaps(self, obj, bounds=None):
        from pypdfium2 import PdfiumError

        from heocr.pdf.solid_box import BAND_HEIGHT

        if self.uncertain or obj.container is not None:
            return True
        try:
            x, y, u, v = obj.get_bounds() if bounds is None else bounds
        except PdfiumError:
            return True
        if not 0 <= v - y <= 16000:
            return True
        # Index only when there is something to compare.
        for box in self.pending:
            for row in range(int(box[1] // BAND_HEIGHT), int(box[3] // BAND_HEIGHT) + 1):
                self.rows.setdefault(row, []).append(box)
        self.pending.clear()
        return any(a < u and x < c and b < v and y < d
                   for row in range(int(y // BAND_HEIGHT), int(v // BAND_HEIGHT) + 1)
                   for a, b, c, d in self.rows.get(row, ()))


def object_stats(page, max_objects: int = 20000) -> ObjectStats:
    """Images, paths and text objects of a page, with the text objects' text in content-stream order."""
    import pypdfium2.raw as raw

    from heocr.pdf.forms import page_bounds
    from heocr.pdf.frame import frame_of
    from heocr.pdf.solid_box import black_fill

    stats = ObjectStats()
    frame = frame_of(page)
    width, height = frame.width, frame.height
    rects = []
    digests: list[str] = []
    textpage = page.get_textpage()
    pieces: list[str] = []
    previous_box = None
    covers = _CoverCheck()
    backgrounds = None
    tested_spaces = painted_spaces = 0
    try:
        for count, obj in enumerate(page.get_objects(max_depth=8)):
            if count >= max_objects:
                break
            kind = obj.type
            if kind == raw.FPDF_PAGEOBJ_IMAGE:
                stats.images += 1
                x0, y0, x1, y1 = frame.box(*page_bounds(obj))  # top-left origin, in the visible box
                x0, x1 = max(0.0, x0), min(width, x1)
                y0, y1 = max(0.0, y0), min(height, y1)
                if x1 > x0 and y1 > y0 and len(rects) < 500:
                    rects.append((x0, y0, x1, y1))
                    digests.append(_image_digest(obj))
            elif kind == raw.FPDF_PAGEOBJ_PATH:
                stats.paths += 1
                if not stats.possible_cover and raw.FPDFPath_CountSegments(obj) == 5:
                    stats.possible_cover = bool(stats.text_objects and covers.overlaps(obj))
                    if not stats.possible_cover and black_fill(raw, obj):
                        if backgrounds is None:
                            backgrounds = _CoverCheck()
                        backgrounds.add(obj)
                stats.outlines += _outlines(raw, obj.raw, VECTOR_TEXT_PATHS - stats.outlines)
            elif kind == raw.FPDF_PAGEOBJ_TEXT:
                stats.text_objects += 1
                size = raw.FPDFTextObj_GetText(obj.raw, textpage, None, 0)
                if size <= 2:
                    covers.uncertain = True
                    continue
                buffer = ctypes.create_string_buffer(size)
                raw.FPDFTextObj_GetText(obj.raw, textpage, ctypes.cast(buffer, ctypes.POINTER(raw.FPDF_WCHAR)), size)
                text = buffer.raw[: size - 2].decode("utf-16-le", "replace")
                box = obj.get_bounds()
                if not stats.possible_cover:
                    covers.add(obj, box)
                    if backgrounds is not None and backgrounds.overlaps(obj, box):
                        stats.possible_cover = black_fill(raw, obj)
                # Chrome can draw a letter whose entire text object decodes to one space.
                if (text == " " and tested_spaces < SPACE_PROBE_LIMIT and painted_spaces < BROKEN_MIN
                        and _type3_space_candidate(raw, obj, box) and not frame.outside(frame.box(*box))):
                    tested_spaces += 1
                    painted_spaces += _paints_ink(raw, page, obj)
                # pdfium attaches its own inserted spaces to object text; keep only drawn space glyphs.
                text = " " if text.isspace() else text.strip()
                if previous_box is not None:
                    font_gap = WORD_GAP_EM * max(box[3] - box[1], 1.0)
                    same_line = abs((box[1] + box[3]) / 2 - (previous_box[1] + previous_box[3]) / 2) < (box[3] - box[1]) / 2
                    near = min(abs(box[0] - previous_box[2]), abs(previous_box[0] - box[2])) <= font_gap
                    if not (same_line and near):
                        pieces.append(" ")
                pieces.append(text)
                previous_box = box
    finally:
        textpage.close()
    stats.image_coverage = _union_area(rects) / (width * height) if width * height > 0 else 0.0
    stats.image_boxes = [list(rect) for rect in rects]
    stats.image_digests = digests
    stats.stream_text = "".join(pieces)
    stats.painted_whitespace = painted_spaces >= BROKEN_MIN
    return stats


def _final_letters(text: str) -> tuple[int, int, int]:
    """How many Hebrew words of two letters or more start with a final letter, how many end with one, and how many there are."""
    words = [letters for w in _WORD.findall(text) if len(letters := _HEBREW_LETTER.findall(w)) >= 2]
    return sum(w[0] in _FINALS for w in words), sum(w[-1] in _FINALS for w in words), len(words)


def _final_start_rate(text: str) -> tuple[float, int]:
    starts, _, words = _final_letters(text)
    return (starts / words if words else 0.0), words


def _reads_backwards(signals: dict) -> bool:
    """The built lines hold Hebrew words written from their last letter to their first."""
    if signals["hebrew_words"] >= MIN_HEBREW_WORDS and signals["final_start_rate"] >= FINAL_START_RATE:
        return True
    starts = signals.get("final_start_words", 0)
    return starts >= FINAL_START_MIN_WORDS and starts >= FINAL_START_OVER_END * signals.get("final_end_words", 0)


def damaged_words(text: str) -> int:
    """How many Hebrew words of two letters or more hold a sign no Hebrew word has: an OCR layer's misreadings. A word with
    Latin letters is left out: a web address printed over Hebrew mixes its "%d7" into the words."""
    return sum(1 for w in text.split() if len(_HEBREW_LETTER.findall(w)) >= 2 and _STRAY_SIGN.search(w) and not _LATIN_LETTER.search(w))


def text_signals(chars: str, lines: list[BuiltLine], invisible: int, total: int, symbol_pua: frozenset[str] | set[str] = frozenset()) -> dict:
    """Text-layer signals. ``symbol_pua``: private-use codes the page draws only in symbol fonts."""
    hebrew = len(_HEBREW_LETTER.findall(chars))
    letters = sum(1 for ch in chars if unicodedata.category(ch).startswith("L"))
    latin = sum(1 for ch in chars if "LATIN" in unicodedata.name(ch, "") and unicodedata.category(ch).startswith("L"))
    built = "\n".join(line.text for line in lines)
    starts, ends, words = _final_letters(built)
    alnum = sum(1 for ch in built if ch.isalnum())
    latin_word_letters = sum(
        sum(1 for ch in word if "LATIN" in unicodedata.name(ch, "") and unicodedata.category(ch).startswith("L"))
        for word in built.split()
        if not any(ch.isdigit() for ch in word)
    )
    latin1_adjacent = 0
    for word in re.findall(r"\S+", built):
        if _HEBREW_LETTER.search(word):
            latin1_adjacent += sum(1 for ch in word if 0xC0 <= ord(ch) <= 0xFF and ch not in _MATH_SIGNS)
    # Private-use codes inside Hebrew words are broken letters (the volunteer's rule); symbol-font
    # bullets at line start are not.
    pua_hebrew = 0
    for line in built.split("\n"):
        for i, ch in enumerate(line):
            if is_private_use(ch) and ch not in symbol_pua:
                neighbours = line[max(i - 1, 0) : i] + line[i + 1 : i + 2]
                pua_hebrew += any(_HEBREW_LETTER.match(n) for n in neighbours)
    return {
        "chars": total,
        "hebrew_letters": hebrew,
        "latin_letters": latin,
        "latin_word_letters": latin_word_letters,
        "latin_word_share": round(latin_word_letters / alnum, 4) if alnum else 0.0,
        "hebrew_share": round(hebrew / letters, 4) if letters else 0.0,
        "hebrew_words": words,
        "final_start_rate": round(starts / words, 4) if words else 0.0,
        "final_start_words": starts,
        "final_end_words": ends,
        "replacement_chars": chars.count("�"),
        "private_use_chars": sum(1 for ch in chars if is_private_use(ch)),
        "private_use_next_to_hebrew": pua_hebrew,
        "latin1_next_to_hebrew": latin1_adjacent,
        "invisible_share": round(invisible / total, 4) if total else 0.0,
    }


def is_spread(width: float, height: float) -> bool:
    for w, h in STANDARD_PORTRAIT:
        if abs(height - h) <= SPREAD_TOLERANCE * h and abs(width - 2 * w) <= SPREAD_TOLERANCE * 2 * w:
            return True
    return False


def classify(signals: dict) -> tuple[str, list[str]]:
    """The page's class and the flags that explain it."""
    flags: list[str] = []
    chars = signals["chars"]
    coverage = signals["image_coverage"]
    paths = signals["paths"]
    if is_spread(signals.get("width", 0.0), signals.get("height", 0.0)):
        flags.append("possible_spread")
    if signals.get("painted_whitespace"):
        return "T3", flags + ["broken_font_mapping", "text_layer_whitespace_draws_ink"]
    if chars == 0:
        if signals["images"] and coverage > 0:
            return "T5", flags
        if max(paths, signals.get("outlines", 0)) >= VECTOR_TEXT_PATHS:
            return "T5", flags + ["text_may_be_vector_paths"]
        return "empty", flags
    if chars < MIN_TEXT_CHARS and (coverage >= PAGE_IMAGE or paths >= VECTOR_TEXT_PATHS):
        return "T5", flags + ["text_layer_too_small"]
    reversed_words = _reads_backwards(signals)
    ocr_layer = signals["invisible_share"] >= INVISIBLE_SHARE and coverage >= PAGE_IMAGE
    if ocr_layer:
        low_hebrew = signals["hebrew_share"] < OCR_HEBREW_SHARE
        latin_text = (signals.get("latin_word_letters", signals["latin_letters"]) >= FOREIGN_MIN_LATIN_WORD_LETTERS
                      and signals.get("latin_word_share", 1.0) >= FOREIGN_MIN_LATIN_WORD_SHARE)
        if reversed_words:
            return "T4", flags + ["foreign_ocr_layer", "reversed_after_line_building"]
        if low_hebrew and latin_text:
            return "T4", flags + ["foreign_ocr_layer"]
        if low_hebrew:
            # Neither Hebrew nor Latin text: the reader keeps the layer only when its digits agree with a
            # second reading (``LayerCheck.digits_agree``), and otherwise reads the page as foreign.
            return "T1", flags + ["text_layer_is_ocr", "ocr_layer_numbers_and_codes"]
        flags.append("text_layer_is_ocr")
    broken = signals["replacement_chars"] + signals["private_use_next_to_hebrew"] + signals["latin1_next_to_hebrew"]
    if broken >= BROKEN_MIN and broken >= BROKEN_SHARE * chars:
        return "T3", flags + ["broken_font_mapping"]
    stream_reversed = (
        signals["stream_hebrew_words"] >= MIN_HEBREW_WORDS and signals["stream_final_start_rate"] >= FINAL_START_RATE
    )
    if reversed_words:
        # Words read backwards even after our line building: the page itself draws them reversed.
        # Geometry cannot fix that, so the page is classified T2 but not read (D2a).
        return "T2", flags + ["text_layer_visual_order", "reversed_after_line_building"]
    if stream_reversed:
        # The content stream is in visual order; the geometric line building reads it in logical order.
        return "T2", flags + ["text_layer_visual_order"]
    if not ocr_layer and coverage >= FIGURE_IMAGE:
        return "T6", flags + ["images_may_hold_text"]
    return "T1", flags


def stream_signals(stream_text: str) -> dict:
    rate, words = _final_start_rate(stream_text)
    return {"stream_final_start_rate": round(rate, 4), "stream_hebrew_words": words}
