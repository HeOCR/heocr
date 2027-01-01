"""The PDF route: per-page text-layer reading through pypdfium2.

Characters and their boxes come from pdfium; line building and reading order are ours
(``heocr.pdf.lines``). pdfium's own text order is not used: it already reorders lines,
and that is the step this package owns.
"""

from __future__ import annotations

import copy
import ctypes
from bisect import bisect_right
from collections import Counter, defaultdict
from contextlib import contextmanager
from itertools import groupby, pairwise
import math
import re
import statistics
import unicodedata
from dataclasses import dataclass, field, replace

from heocr import progress, repairs
from heocr.contract import Block, Cell, Document, Line, Page, Unread, _now, page_limit, pages_left_unread, time_left, time_up
from heocr.ocr import OcrUnavailable, block_ocr, call_failures, engine_for, latin_reviewer_for, number_engine_for, number_model_for, routes, unavailable_reason
from heocr.ocr import layout as ocr_layout
from heocr.ocr import beside, lone, orientation, rowsums, shallow_skew
from heocr.ocr import signs as mark_shapes
from heocr.ocr.tesseract import AHEAD_BATCH, Asking, OcrLine, OcrResult, OcrWord, ReadLater, Tesseract, forget_ahead, read_wanted
from heocr.ocr.wordorder import PAGE_LINES, is_hebrew
from heocr.ocr.apart import columns_apart, rows_apart
from heocr.ocr import digitboxes, overprint, tickboxes
from heocr.ocr.leaders import drop_leaders
from heocr.ocr.regions import (  # noqa: F401  (re-exported for callers of the PDF route)
    INK_LEVEL,
    MAX_RENDER_PIXELS,
    MIN_INK_PIXELS,
    MIN_REGION_PX,
    REGION_MIN_CONFIDENCE,
    REGION_MIN_PAGE_SHARE,
    SHORT_INK_MIN_PX,
    SHORT_INK_SHARE,
    RENDER_DPI,
    border_level,
    dense_ink_outside,
    has_ink,
    ink_outside,
    in_flat_tones,
    one_even_tone,
    is_photo,
    mask_layer_text,
    paper_level,
    photo_skew_angle,
    short_for_ink,
    skew_angle,
    text_marks,
    text_rows,
    unrotate_box,
)
from heocr.pdf import numberflags, ocrfound, ocrmerged, ocrretryfigures, ocrspots, regiontext
from heocr.pdf.across_columns import tables_without_columns
from heocr.pdf.column_lists import cells_from_text, lists_in_columns, put_list
from heocr.pdf.pdfium_lock import PDFIUM
from heocr.pdf.classify import (
    FIGURE_IMAGE, INVISIBLE_SHARE, PAGE_IMAGE, classify, damaged_words, object_stats, stream_signals, text_signals,
)
from heocr.pdf.clip import hidden
from heocr.pdf.fontcodes import unreadable_codes
from heocr.pdf.fontdigits import MIN_SPACE_HEIGHT_EM, DigitFont, DigitFonts, char_shape, letters_mapped_to_spaces
from heocr.pdf.frame import char_angle, frame_of
from heocr.pdf.outlines import outlined_headings
from heocr.pdf.tall_rows import split_tall_rows, widen_figure_columns
from heocr.pdf.toc_rows import toc_tables_to_lists
from heocr.pdf.lines import TALL_BOX_EM, TIGHT_BOX_EM, WRONG_SIZE_EM, Atom, PageLines, build_lines, has_hebrew, line_is_rtl, logical_text, paragraphs
from heocr.pdf.pagesize import correct_sizes, render_scale as _render_scale
from heocr.pdf.columns import UNRESOLVED, Segment, arrange, compact_table_hint
from heocr.pdf.ocrlines import recover_photo_lines, retry_photo_dpi
from heocr.pdf.ocrforms import needs_form_probe, preserve_form_cell_lines
from heocr.pdf.ocrmargins import attach_margin_numbers
from heocr.pdf.ocrorder import order_across_disjoint_gaps
from heocr.pdf.ocrpanels import TextPanels, headed_panels
from heocr.pdf.ocrrows import (TableRows, page_columns, place_column_lists, split_table_sidebar, table_rows, verse_columns,
                               with_header_lines)
from heocr.pdf.ocrfragments import join_camera_line_fragments, recover_narrow_lines, suppress_contained_fragments
from heocr.pdf.ocrpixel import ink_rows, recover_pixel_lines, uncovered_lines, without_pale
from heocr.pdf.ocrsparse import recover_scan_lines
from heocr.pdf.ocrlatin import reread_latin_edges, reread_latin_runs
from heocr.pdf.ocrtables import (
    CELL_PSM, CELL_TEXT_PAGE_EDGE, LINE_PSM, cell_crop, cell_has_faint_ink, cell_has_ink, cell_has_only_lines, cell_psm, cell_window,
    cells_with_a_line_of_their_own, faint_cell_image,
    image_rulings, isolated_cell_text, isolated_cell_text_geometry, tables_in,
)
from heocr.pdf.perspective import rectify_grid
from heocr.pdf.proposed import PROPOSED, image_spans, merge_proposals
from heocr.pdf.tables import find_tables, rulings, table_blocks, usable_tables
from heocr.pdf.textcolumns import COLUMN_MAJOR, Part, column_parts
from heocr.pdf.desnake import desnake
from heocr.pdf.tabletidy import tidy
from heocr.textflags import is_private_use, text_flags

TOOL = "heocr.pdf"
# A document is RTL when Hebrew is at least this share of its letters: a Hebrew tender with English
# tables stays RTL, an English document with a Hebrew quotation does not.
RTL_DOCUMENT_SHARE = 0.25
# Fonts whose private-use codes are signs (bullets, boxes, arrows), not letters.
SYMBOL_FONT = re.compile(r"wingdings|webdings|symbol|dingbats", re.I)
# Characters whose baseline angle has a sine above this are rotated text.
ROTATED_SIN = 0.1
# PDFium generally expands these into separate characters before handing them to us.
LATIN_LIGATURES = {chr(code): unicodedata.normalize("NFKD", chr(code)) for code in range(0xFB00, 0xFB07)}
# In a line it reads right to left, PDFium also spells out signs such as ½, № and ™. Each piece has the sign's own place, and
# in inverse bidi the figures of "1/2" would join the number beside them. The sign is put back. Not "...", nor a circled number.
SPELLED_OUT = {unicodedata.normalize("NFKD", ch).replace("\u2044", "/"): ch for ch in "¼½¾⅐⅑⅒⅓⅔⅕⅖⅗⅘⅙⅚⅛⅜⅝⅞↉№™℠℡℃℉"}
_SPELLED_STARTS = {text[0] for text in SPELLED_OUT}
_SPELLED_SIZES = sorted({len(text) for text in SPELLED_OUT}, reverse=True)
OCR_LAYER_NUMBER = re.compile(r"\d+(?:[-\u2013\u05be.,:/]\d+)*%?")  # with ranges and telephone numbers: "1946-1958" is one
OCR_LAYER_LEAN = 0.15  # the slope of a scan's lines, at most, at which its mirrored numbers are known
# OCR costs reliable figures on a mostly sound page. Require a substantial loss
# relative to its surviving letters before giving up the whole layer.
SPACE_LETTER_SHARE = 0.10
COLLAPSED_MAPPING_MIN_GLYPHS = 6
COLLAPSED_MAPPING_WIDTH_SPREAD = 0.15  # width in text-size units; larger than box rounding


def _spelled_out(raw, textpage, index: int, count: int, obj) -> tuple[str, int]:
    """The sign PDFium spelled out from this character on, and how many characters it made of it ("", 1 for none)."""
    codes = [raw.FPDFText_GetUnicode(textpage, i) for i in range(index, min(index + _SPELLED_SIZES[0], count))]
    text = "".join(chr(c) if 0 < c < 0xD800 else "\0" for c in codes).replace("\u2044", "/")
    place = None
    for size in _SPELLED_SIZES:
        sign = SPELLED_OUT.get(text[:size]) if len(text) >= size else None
        if sign is None:
            continue
        place = place or textpage.get_charbox(index, loose=True)
        if all(_same_object(raw.FPDFText_GetTextObject(textpage, i), obj) and textpage.get_charbox(i, loose=True) == place
               for i in range(index + 1, index + size)):
            return sign, size
    return "", 1


def _upright_scale(raw, textpage, index: int) -> float:
    """How much the text matrix enlarges a character's font size, measured across its line; 0 when it isn't known."""
    m = raw.FS_MATRIX()
    along = math.hypot(m.a, m.b) if raw.FPDFText_GetMatrix(textpage, index, ctypes.byref(m)) else 0.0
    return abs(m.a * m.d - m.b * m.c) / along if along else 0.0


def _same_object(a, b) -> bool:
    return bool(a) and ctypes.cast(a, ctypes.c_void_p).value == ctypes.cast(b, ctypes.c_void_p).value


@dataclass
class PageText:
    """What the text layer of one page holds."""

    atoms: list[Atom] = field(default_factory=list)
    chars_total: int = 0  # non-space characters drawn by the page's own text objects
    outside: int = 0  # non-space characters drawn outside the page's visible box (not read)
    clipped: int = 0  # non-space characters hidden by the page's clipping paths (not read)
    controls: int = 0
    unmapped: int = 0
    collapsed_mapping: int = 0
    space_letters: int = 0  # embedded glyphs whose text map calls them spaces
    misdrawn_digits: int = 0  # digits drawn by a font whose text map contradicts the font's own cmap (fontdigits)
    invisible: int = 0
    lone_surrogates: int = 0
    rotated: int = 0  # characters drawn at an angle (vertical or rotated text) and not built into lines
    rotated_atoms: list = field(default_factory=list)  # (Atom, angle in degrees in the page frame), for _rotated_blocks
    # Private-use codes drawn only by symbol fonts (Wingdings, Symbol ...): signs, not broken letters.
    symbol_pua: set[str] = field(default_factory=set)
    unmapped_symbols: set[int] = field(default_factory=set)  # indices to check only if the layer is kept
    other_pua: set[str] = field(default_factory=set)
    # Loose boxes of every character in the layer (rotated and invisible ones included), top-left
    # origin, points: masked out of image regions before region OCR, so the layer's text is not read twice.
    drawn_boxes: list[tuple[float, float, float, float]] = field(default_factory=list)
    fonts: dict[str, int] = field(default_factory=dict)


def _font_name(raw, textpage, index: int) -> str:
    buffer = ctypes.create_string_buffer(256)
    flags = ctypes.c_int(0)
    length = raw.FPDFText_GetFontInfo(textpage, index, buffer, 256, ctypes.byref(flags))
    if length <= 0:
        return ""
    return buffer.value.decode("utf-8", "replace")


def _mark_reflected_ocr_numbers(raw, objects) -> None:
    """Mark the numbers that a mirrored GlyphLessFont object draws from right to left.

    Tesseract and the programs that write its results into a PDF draw a word of a right-to-left line mirrored: its codes
    run in logical order and its boxes from the right. That is right for the letters and turns a number round. The word can
    hold more than the number ("ב-1300", a bracket, a space), and on a leaning scan the object leans with its line.
    Beside letters the PDF library lists the digits from the left, so the order of the codes does not tell; the mirrored
    object does."""
    for obj, atoms in objects:
        text = "".join(atom.text for atom in atoms)
        if len(text) != len(atoms):
            continue
        numbers = [match.span() for match in OCR_LAYER_NUMBER.finditer(text) if match.end() - match.start() > 1]
        if not numbers:
            continue
        matrix = raw.FS_MATRIX()
        if not raw.FPDFPageObj_GetMatrix(obj, ctypes.byref(matrix)):
            continue
        if not (matrix.a < 0 < matrix.d and abs(matrix.b) <= OCR_LAYER_LEAN * -matrix.a and abs(matrix.c) <= OCR_LAYER_LEAN * matrix.d):
            continue
        for start, end in numbers:
            number = atoms[start:end]
            steps = {(b.index - a.index, a.cx > b.cx) for a, b in pairwise(number)}
            if len(steps) == 1 and steps <= {(1, True), (1, False)}:
                for atom in number:
                    atom.reflected_number = (number[0].index, len(number))


def _mark_collapsed_mapping(textpage, objects) -> int:
    """Identify distinct visible glyphs that a text object's Unicode map collapses to '?'."""
    count = 0
    for atoms in objects:
        # Individual punctuation or replacement marks are not evidence. The same
        # question mark drawn repeatedly within one text object has the same tight box.
        if len(atoms) < COLLAPSED_MAPPING_MIN_GLYPHS:
            continue
        widths = []
        for atom in atoms:
            left, bottom, right, top = textpage.get_charbox(atom.index)
            if right > left and top > bottom:
                widths.append((right - left) / atom.size)
        if (len(widths) < COLLAPSED_MAPPING_MIN_GLYPHS
                or max(widths) - min(widths) < COLLAPSED_MAPPING_WIDTH_SPREAD):
            continue
        for atom in atoms:
            atom.text = "\ufffd"
        count += len(atoms)
    return count


def page_text(page, eth_fonts: frozenset[str] = frozenset(), font_maps: dict | None = None, all_fonts: bool = False, shifted: dict | None = None,
              digit_fonts: DigitFonts | None = None, repair: bool = True) -> PageText:
    """Characters with loose boxes, in page coordinates with the origin at the top left.

    ``eth_fonts`` names the fonts whose ð is a broken נ (``latin1_eth_nun``, decided per font
    by ``eth_fonts_of``); in those fonts the character is restored and marked as repaired.
    ``font_maps`` (font -> {code: letter}) are the maps ``font_private_use_by_ocr`` learned for this
    document. Atoms carry their font name for private-use codes, or for every character with
    ``all_fonts``. With ``digit_fonts`` (the document's, ``heocr.pdf.fontdigits``), a digit drawn by a font
    whose text map contradicts it is counted, and with ``repair`` takes the digit its glyph is when the
    glyph's box tells, and is otherwise marked unsure for ``_settle_unsure_digits``.
    """
    import pypdfium2.raw as raw

    out = PageText()
    marks: list[Atom] = []
    glyphless_objects = {}
    question_marks = {}
    spaces: dict[int, list[int]] = defaultdict(list)
    # Reuse the tight-box buffers. The loose advance box above the baseline
    # can be a full em high even when the page draws no ink at all.
    space_box = tuple(ctypes.c_double() for _ in range(4))
    space_args = tuple(ctypes.byref(v) for v in space_box)
    textpage = page.get_textpage()
    frame = frame_of(page)
    try:
        count = raw.FPDFText_CountChars(textpage)
        digit_fonts_here = _contradicted_fonts(raw, textpage, count, digit_fonts) if digit_fonts is not None else {}
        skip_next = False
        skip = 0
        after_space = False
        scaled, scale = None, 1.0
        clipped_off: dict[int, bool] = {}  # text object -> whether its clipping paths hide all of it
        for index in range(count):
            if skip_next:
                skip_next = False
                continue
            if skip:
                skip -= 1
                continue
            obj = raw.FPDFText_GetTextObject(textpage, index)
            if not obj:
                # Inserted by pdfium (spaces, line ends), not drawn by the page.
                after_space = raw.FPDFText_GetUnicode(textpage, index) == 0x20
                if after_space and out.atoms and out.atoms[-1].index == index - 1:
                    out.atoms[-1].before_space = True
                continue
            follows_space, after_space = after_space, False
            code = raw.FPDFText_GetUnicode(textpage, index)
            unmapped = code in (0, 0xFFFE) or raw.FPDFText_HasUnicodeMapError(textpage, index) == 1
            if not unmapped and 0xD800 <= code <= 0xDFFF and index + 1 < count:
                # pdfium returns UTF-16 code units per index: join a surrogate pair into one character.
                # In a line it has reordered as RTL, the low unit can come first.
                other = raw.FPDFText_GetUnicode(textpage, index + 1)
                high, low = (code, other) if code <= 0xDBFF else (other, code)
                if (0xD800 <= high <= 0xDBFF and 0xDC00 <= low <= 0xDFFF
                        and raw.FPDFText_HasUnicodeMapError(textpage, index + 1) != 1):
                    code = 0x10000 + ((high - 0xD800) << 10) + (low - 0xDC00)
                    skip_next = True
            if 0xD800 <= code <= 0xDFFF:
                out.lone_surrogates += 1
                code = 0xFFFD
            ch = chr(code) if 0 <= code <= 0x10FFFF else "\ufffd"
            if ch in _SPELLED_STARTS and not unmapped:
                sign, size = _spelled_out(raw, textpage, index, count, obj)
                if sign:
                    ch, skip = sign, size - 1
            digit = None
            if digit_fonts_here and not unmapped and "0" <= ch <= "9":
                digit = digit_fonts_here.get(ctypes.cast(raw.FPDFTextObj_GetFont(obj), ctypes.c_void_p).value)
            if digit is not None:
                digit = _glyph_digit(raw, textpage, index, ch, *digit, repair)
                out.misdrawn_digits += 1
            if not unmapped and unicodedata.category(ch) == "Cc" and ch != "\t":
                if code == 0x02 and raw.FPDFText_IsHyphen(textpage, index) == 1:
                    # pdfium reports a drawn hyphen that ends a line before a continuing line as U+0002.
                    ch = "-"
                else:
                    # A drawn glyph read as a control has no known text (pdfium can return a glyph's own code
                    # for one with no Unicode, without a map error): reported as an unmapped glyph.
                    out.controls += 1
                    unmapped = True
            mode = raw.FPDFTextObj_GetTextRenderMode(obj)
            if mode == 3:
                out.invisible += 1
            left, bottom, right, top = textpage.get_charbox(index, loose=True)
            if skip_next:
                l2, b2, r2, t2 = textpage.get_charbox(index + 1, loose=True)
                left, bottom, right, top = min(left, l2), min(bottom, b2), max(right, r2), max(top, t2)
            size = raw.FPDFText_GetFontSize(textpage, index)
            box = frame.box(left, bottom, right, top)
            if frame.outside(box):
                # Drawn outside the visible box: a viewer never shows it (a facing page left in the
                # layer, a slug). Counted and recorded as unread, never read into the page.
                if unmapped or not ch.isspace():
                    out.outside += 1
                continue
            place = ctypes.cast(obj, ctypes.c_void_p).value
            if place not in clipped_off:
                clipped_off[place] = hidden(raw, obj)
            if clipped_off[place]:
                if unmapped or not ch.isspace():
                    out.clipped += 1
                continue
            font = ""
            repaired = None
            if shifted and (0xE0 <= code <= 0xFA or 0xF0E0 <= code <= 0xF0FA):
                name = _font_name(raw, textpage, index)
                if shifted.get(name) == ("pua" if code >= 0xF000 else "latin1"):
                    # cp1255_shifted_font: the font carries Hebrew as its cp1255 byte (decided per font).
                    ch, repaired, font = repairs.cp1255_letter(code), repairs.CP1255_SHIFTED_FONT.rule_id, name
            if repaired:
                pass
            elif is_private_use(ch):
                font = _font_name(raw, textpage, index)
                symbolic = SYMBOL_FONT.search(font) is not None
                if not unmapped:
                    (out.symbol_pua if symbolic else out.other_pua).add(ch)
                if symbolic:
                    font = ""
                elif font_maps and ch in font_maps.get(font, {}):
                    ch, repaired = font_maps[font][ch], repairs.FONT_PRIVATE_USE_BY_OCR.rule_id
            elif all_fonts and not ch.isspace():
                font = _font_name(raw, textpage, index)
            if digit is not None and digit.shown:
                ch, repaired = digit.shown, repairs.FONT_DIGIT_GLYPHS.rule_id
            if ch == "ð" and eth_fonts and _font_name(raw, textpage, index) in eth_fonts:
                ch, repaired = "נ", repairs.LATIN1_ETH_NUN.rule_id
            if unmapped and repaired is None:
                # PDFium can return an arbitrary character-code fallback, including a space or control.
                ch = "\ufffd"
                out.unmapped += 1
                if repair and mode == 0 and SYMBOL_FONT.search(_font_name(raw, textpage, index)):
                    out.unmapped_symbols.add(index)
            characters = LATIN_LIGATURES.get(ch, ch)
            name = ""
            if not ch.isspace() and not unicodedata.combining(ch):
                out.chars_total += len(characters)
                name = _font_name(raw, textpage, index)
                out.fonts[name] = out.fonts.get(name, 0) + len(characters)
            if not ch.isspace():
                # Invisible text is masked too: it sits over the image that holds the same words.
                out.drawn_boxes.append(box)
            angle, slant = char_angle(raw, textpage, index)
            if slant is not None:
                # The lean would close the gaps between words.
                box = frame.box(*slant.upright_box(left, bottom, right, top))
            rotated = angle >= 0 and abs(math.sin(frame.angle(angle))) > ROTATED_SIN and not ch.isspace()
            if place != scaled:
                scaled, scale = place, _upright_scale(raw, textpage, index)
                run = (place, ctypes.cast(raw.FPDFTextObj_GetFont(obj), ctypes.c_void_p).value or 0)
            em = size * scale
            if ch == " " and mode in (0, 1, 2) and run[1] and not unmapped:
                # An upright glyph has the same vertical scale throughout the text object.
                # Reject only clear blanks here. Leave borderline boxes to char_shape.
                if (raw.FPDFText_GetCharBox(textpage, index, *space_args)
                        and space_box[3].value - space_box[2].value >= .9 * MIN_SPACE_HEIGHT_EM * em):
                    spaces[run[1]].append(index)
            tall = not rotated and TALL_BOX_EM * em < box[3] - box[1] <= WRONG_SIZE_EM * em
            tight = not rotated and 0 < box[3] - box[1] < TIGHT_BOX_EM * em
            # Keep the ligature letters at the same position, as PDFium does for mapped ligatures.
            for char in characters:
                atom = Atom(char, *box, size or 1.0, index, repaired, font, after_space=follows_space,
                            type_size=em if tall else 0.0, run=run, column_em=em if tight else 0.0)
                if digit is not None:
                    atom.unsure_digit, atom.digit_glyph, atom.digit_options = digit.unsure, digit.glyph, digit.options
                    if digit.shown:
                        atom.layer_text = digit.layer
                if rotated:
                    out.rotated += 1
                    out.rotated_atoms.append((atom, round(math.degrees(frame.angle(angle))) % 360))
                    continue
                (marks if unicodedata.combining(char) else out.atoms).append(atom)
                if mode != 3 and char == "?":
                    question_marks.setdefault(run, []).append(atom)
                if mode == 3 and name.rsplit("+", 1)[-1] == "GlyphLessFont":
                    key = ctypes.cast(obj, ctypes.c_void_p).value
                    if key not in glyphless_objects:
                        glyphless_objects[key] = (obj, [])
                    glyphless_objects[key][1].append(atom)
        out.space_letters = sum(letters_mapped_to_spaces(raw, textpage, group) for group in spaces.values())
        _mark_reflected_ocr_numbers(raw, glyphless_objects.values())
        out.collapsed_mapping = _mark_collapsed_mapping(textpage, question_marks.values())
        out.unmapped += out.collapsed_mapping
    finally:
        textpage.close()
    _attach_marks(out.atoms, marks)
    return out


@dataclass
class _GlyphDigit:
    """What a digit drawn by a contradicted font is: settled by its glyph, or unsure."""

    layer: str  # the digit the text layer gives
    shown: str = ""  # the digit (or other character) its glyph is, where that differs from the layer's (font_digit_glyphs)
    unsure: bool = False  # the glyph did not tell: left to _settle_unsure_digits
    glyph: tuple | None = None  # when unsure: (font key, glyph shape), the shape None where it is not known
    options: str = ""  # the digits whose glyphs have that shape


def _contradicted_fonts(raw, textpage, count: int, digit_fonts: DigitFonts) -> dict[int, tuple]:
    """The fonts (by handle) drawing digits on the page whose text map the font contradicts, with their
    document key and ``DigitFont``."""
    drawn: dict[int, tuple[object, set[int]]] = {}
    for index in range(count):
        code = raw.FPDFText_GetUnicode(textpage, index)
        if not 0x30 <= code <= 0x39:
            continue
        obj = raw.FPDFText_GetTextObject(textpage, index)
        font = raw.FPDFTextObj_GetFont(obj) if obj else None
        if font:
            drawn.setdefault(ctypes.cast(font, ctypes.c_void_p).value, (font, set()))[1].add(code)
    out = {}
    for handle, (font, codes) in drawn.items():
        found = digit_fonts.font(raw, font, codes)
        if found is not None:
            out[handle] = found
    return out


def _glyph_digit(raw, textpage, index: int, layer: str, key, font: DigitFont, repair: bool) -> _GlyphDigit:
    """The digit a contradicted font draws at ``index``: its glyph's box names one digit of the font, or,
    fitting none, one other character of it; otherwise it is unsure. With repairs off the layer's digit
    stands, as extracted."""
    if not repair:
        return _GlyphDigit(layer)
    shape = char_shape(raw, textpage, index)
    options = font.digits_for(shape)
    shown = options if len(options) == 1 else font.char_for(shape) if not options else ""
    if shown:
        font.by_glyph[(layer, shown)] += 1
        return _GlyphDigit(layer, shown=shown if shown != layer else "")
    # glyphs of one box are one glyph to learn; pdfium gives boxes in thousandths of an em
    glyph = (key, tuple(round(v, 3) for v in shape) if shape is not None else None)
    return _GlyphDigit(layer, unsure=True, glyph=glyph, options=options)


UNSURE_DIGIT_SEPARATORS = frozenset(".,/:-")
UNSURE_DIGIT_PAD_PT = 2.0
UNSURE_DIGIT_MIN_CONFIDENCE = 70.0  # the reading's mean word confidence; as LAYER_DIGIT_MIN_CONFIDENCE
# Number tokens read on their own crop per page, at most; past it the page's other unsure digits stay
# unmapped. So many reads cost no more than reading the page whole with OCR: on five Word 2007/2010 pages
# (16-42 tokens each, on a loaded 16-core Mac), one token's reading took 0.09-0.11 s and the page's whole OCR
# 3.2-5.3 s, i.e. 30-58 tokens' worth. 30 is the least of them.
UNSURE_RUNS_PAGE_MAX = 30


def _digit_runs(atoms: list[Atom], *, unsure_only: bool = True) -> list[list[Atom]]:
    """Consecutive digits and separators of one line, by default only runs with an unsure digit."""
    runs, run = [], []
    def close():
        if run and (not unsure_only or any(a.unsure_digit for a in run)):
            while run and not run[-1].text.isdigit():
                run.pop()
            runs.append(list(run))
    for atom in atoms:
        numeric = atom.text.isdigit() or (atom.text in UNSURE_DIGIT_SEPARATORS and run)
        same_line = run and min(atom.y1, run[-1].y1) - max(atom.y0, run[-1].y0) > 0.5 * min(atom.y1 - atom.y0, run[-1].y1 - run[-1].y0)
        if numeric and (not run or (same_line and not atom.after_space)):
            run.append(atom)
            continue
        close()
        run = [atom] if atom.text.isdigit() else []
    close()
    return [r for r in runs if r]


def _read_digits(engine, image, scale: float, run: list[Atom], pad: float, psm: int) -> tuple[str | None, float | None]:
    x0, y0 = min(a.x0 for a in run), min(a.y0 for a in run)
    x1, y1 = max(a.x1 for a in run), max(a.y1 for a in run)
    crop = (max(0, int((x0 - pad) * scale)), max(0, int((y0 - pad) * scale)),
            min(image.size[0], int((x1 + pad) * scale) + 1), min(image.size[1], int((y1 + pad) * scale) + 1))
    if crop[2] <= crop[0] or crop[3] <= crop[1]:
        return None, None
    try:
        result = engine.recognize(image.crop(crop), dpi=round(scale * 72), psm=psm)
    except OcrUnavailable:
        return None, None
    return "".join(ch for line in result.lines for ch in line.text if ch.isdigit()), result.mean_confidence


def _read_run(engine, image, scale: float, digits: list[Atom]) -> str | None:
    """OCR of a number token's own crop, in ``eng``: its digits left to right, or None. A reading counts
    when it has exactly the token's number of digits, keeps its sure digits and gives each unsure one a
    digit its glyph allows; it is taken when it is confident, or when a second reading (another crop and
    page segmentation) gives the same digits."""
    readings = []
    for pad, psm in ((UNSURE_DIGIT_PAD_PT, 7), (2 * UNSURE_DIGIT_PAD_PT, 8)):
        read, confidence = _read_digits(engine, image, scale, digits, pad, psm)
        if read is None or len(read) != len(digits) or not all(
            (d in a.digit_options if a.digit_options else True) if a.unsure_digit else a.text == d for a, d in zip(digits, read)
        ):
            continue
        if confidence is not None and confidence >= UNSURE_DIGIT_MIN_CONFIDENCE:
            return read
        if read in readings:
            return read
        readings.append(read)
    return None


def _settle_unsure_digits(doc: Document, page, text: PageText, digit_fonts: DigitFonts) -> dict[str, int]:
    """The surer path for digits their glyph did not settle (``heocr.pdf.fontdigits``).

    A glyph the document has learned (``DigitFonts.learned``) takes its digit with no further reading.
    Otherwise each number token holding an unsure digit is read again from the page's image, on its own
    crop (``_read_run``), and a reading that is taken also counts towards learning each of its glyphs.
    At most UNSURE_RUNS_PAGE_MAX tokens a page are read, and none once the document's time is up. Digits
    no reading settles are left unmapped (U+FFFD), as a glyph without recoverable Unicode is; they do not
    send the page to whole-page OCR, which would read its words worse than the layer."""
    engine = asked = None
    image = scale = None
    by_ocr = unresolved = crops = capped = 0
    fonts = {key: font for key, font in digit_fonts.fonts.items() if font is not None}

    def settle(atom: Atom, digit: str) -> None:
        nonlocal by_ocr
        fonts[atom.digit_glyph[0]].by_ocr[(atom.text, digit)] += 1
        atom.unsure_digit = False
        if digit != atom.text:
            by_ocr += 1
            atom.layer_text, atom.text = atom.text, digit
            atom.repaired = repairs.FONT_DIGITS_BY_OCR.rule_id

    for run in _digit_runs(text.atoms):
        digits = sorted((a for a in run if a.text.isdigit()), key=lambda a: a.x0)
        for atom in digits:
            learned = digit_fonts.learned(atom.digit_glyph) if atom.unsure_digit else None
            if learned:
                settle(atom, learned)
        if not any(a.unsure_digit for a in digits):
            continue
        reading = None
        if crops >= UNSURE_RUNS_PAGE_MAX:
            capped += 1
        elif not time_up(doc):
            if not asked:
                engine, asked = number_engine_for(doc), True
            if engine is not None:
                if image is None:
                    image, scale = _render(page, frame_of(page))
                crops += 1
                reading = _read_run(engine, image, scale, digits)
        for atom, digit in zip(digits, reading or ""):
            if atom.unsure_digit:
                digit_fonts.vote(atom.digit_glyph, digit)
                settle(atom, digit)
        for atom in digits:
            if atom.unsure_digit:
                fonts[atom.digit_glyph[0]].unresolved[atom.text] += 1
                atom.text = "\ufffd"
                atom.unsure_digit = False
                text.unmapped += 1
                unresolved += 1
    out = {"misdrawn_digits_by_ocr": by_ocr, "misdrawn_digit_crops": crops}
    if unresolved:
        out["misdrawn_digits_unresolved"] = unresolved
    if capped:
        out["misdrawn_digit_tokens_capped"] = capped
    return out


def _attach_marks(atoms: list[Atom], marks: list[Atom]) -> None:
    """Niqqud and other combining marks join the letter they sit on, in stream order.

    Marks are placed by position, not by stream order, because a visual-order stream draws
    a mark before its base letter.
    """
    letters = [a for a in atoms if not a.is_space]
    slots = _GlyphSlots(letters, marks)
    for mark in marks:
        if MARK_SPLIT_STREAM_ORDER and not any(_on_letter(mark, letter) for letter in letters):
            # A layer that gives each mark its own slot beside the letters (Internet Archive's OCR layers
            # do: every character of a word gets an equal share of the word's box) places no mark on a
            # letter. Its stream is in logical order, a mark right after its base: the mark joins the
            # nearest letter before it in the stream, on its line, and that letter's box takes in the
            # mark's slot, so the slot does not read as a gap between words.
            before = [a for a in letters if a.index < mark.index and abs(a.cy - mark.cy) <= 0.5 * max(a.y1 - a.y0, 1.0)]
            base = max(before, key=lambda a: a.index, default=None)
            # One glyph for a letter and its marks (Chrome and LibreOffice print pointed text so) comes as equal slots
            # side by side, and in a right-to-left line the PDF library can put another letter between them in the
            # stream: "וֹל" as vav, lamed, holam. The mark belongs to the letter its slot touches, not to the one before it.
            beside = slots.letters_beside(mark)
            if beside and not any(a is base for a in beside):
                base = min(beside, key=lambda a: abs(a.index - mark.index))
            if base is not None:
                base.text += mark.text
                base.x0, base.x1 = min(base.x0, mark.x0), max(base.x1, mark.x1)
                continue
        best, best_key = None, None
        for letter in letters:
            inside = letter.x0 - 0.01 <= mark.cx <= letter.x1 + 0.01
            key = (not inside, abs(letter.cy - mark.cy), abs(letter.cx - mark.cx), abs(letter.index - mark.index))
            if best_key is None or key < best_key:
                best, best_key = letter, key
        if best is None:
            atoms.append(mark)
        else:
            best.text += mark.text


class _GlyphSlots:
    """The boxes of a page's letters and marks as the PDF library gave them, to find the parts of one glyph: it cuts the
    box of a glyph that stands for several characters into equal slots, one after another."""

    TOUCH = 0.05  # points: slots this near touch, and widths this near are equal

    def __init__(self, letters: list[Atom], marks: list[Atom]) -> None:
        self.edges: dict[tuple[bool, int], list] = {}  # (left edge?, tenth of a point) -> (box, atom, is a letter)
        for atoms, is_letter in ((letters, True), (marks, False)):
            for atom in atoms:
                slot = ((atom.x0, atom.x1, atom.cy), atom, is_letter)
                self.edges.setdefault((True, round(10 * atom.x0)), []).append(slot)
                self.edges.setdefault((False, round(10 * atom.x1)), []).append(slot)

    def letters_beside(self, mark: Atom) -> list[Atom]:
        """The letters, at most one on each side, whose slot touches the mark's, or that of a mark between them."""
        found = []
        width, near = mark.x1 - mark.x0, 0.5 * max(mark.y1 - mark.y0, 1.0)
        if width <= self.TOUCH:
            return found
        for right in (True, False):
            edge = mark.x1 if right else mark.x0
            for _ in range(4):  # a letter holds a few marks at most
                touching = [(box, atom, is_letter) for tenth in (-1, 0, 1)
                            for box, atom, is_letter in self.edges.get((right, round(10 * edge) + tenth), ())
                            if abs((box[0] if right else box[1]) - edge) <= self.TOUCH
                            and abs(box[1] - box[0] - width) <= self.TOUCH and abs(box[2] - mark.cy) <= near]
                letter = next((atom for _, atom, is_letter in touching if is_letter), None)
                if letter is not None:
                    found.append(letter)
                if letter is not None or not touching:
                    break
                edge = touching[0][0][1 if right else 0]
        return found


MARK_SPLIT_STREAM_ORDER = True  # a mark on no letter joins the letter before it in the stream (see _attach_marks)


def _on_letter(mark: Atom, letter: Atom) -> bool:
    """Whether a mark sits on a letter: its centre inside the letter's box, on the same line."""
    return letter.x0 - 0.01 <= mark.cx <= letter.x1 + 0.01 and abs(letter.cy - mark.cy) <= 0.5 * max(letter.y1 - letter.y0, 1.0)


def _text_of(pdf, index: int):
    """A page and its text page, or None for a page pdfium can't load: it is reported when its turn to be read comes."""
    from pypdfium2 import PdfiumError

    try:
        page = pdf[index]
    except PdfiumError:
        return None
    try:
        return page, page.get_textpage()
    except PdfiumError:
        page.close()
        return None


def document_is_rtl(pdf, limit: int | None = None, confirm_hebrew=None) -> bool | None:
    """The document's direction, from its script: RTL when Hebrew is at least ``RTL_DOCUMENT_SHARE`` of its letters.

    Tables take the document's direction, not their own (the volunteer's ``clean.py`` rule 8:
    an English table in a Hebrew document is still RTL). None when the text layer has no
    letters at all (a scan): the caller then goes by the OCR language.

    A suspect Latin layer counts as Hebrew only when an independent reading of the picture
    confirms Hebrew print. Without that evidence, keep the layer's own script.
    """
    import pypdfium2.raw as raw

    hebrew = latin = 0
    for index in range(len(pdf) if limit is None else min(len(pdf), limit)):
        if (opened := _text_of(pdf, index)) is None:
            continue
        page, textpage = opened
        try:
            here = {True: 0, False: 0}
            for i in range(raw.FPDFText_CountChars(textpage)):
                code = raw.FPDFText_GetUnicode(textpage, i)
                if 0x05D0 <= code <= 0x05EA:
                    here[True] += 1
                elif 0x41 <= code <= 0x5A or 0x61 <= code <= 0x7A:
                    here[False] += 1
            if (confirm_hebrew is not None and here[True] < RTL_DOCUMENT_SHARE * here[False]
                    and _suspect_latin_layer(page, textpage) and confirm_hebrew(page)):
                here = {True: sum(here.values()), False: 0}
            hebrew += here[True]
            latin += here[False]
        finally:
            textpage.close()
            page.close()
    if hebrew + latin == 0:
        return None
    return hebrew > 0 and hebrew >= RTL_DOCUMENT_SHARE * (hebrew + latin)


# Common words can spare a scan a second look. Their absence says little about tables or lists.
COMMON_LATIN_WORDS = frozenset("""
    the and that for with was this from are which not have his but had they were been their you all
    der die und das den von ist mit nicht dem auf ein eine sich auch als des les une est que dans pour qui par sur pas
    los las del por con para una como che per non sono alla della nel het van een niet dat zijn met voor och att det som
    est quod qui sunt cum nie jest dla przez jako egy hogy nem volt csak mint meg vagy azt din pentru sunt bir ile
""".split())
COMMON_WORDS_SHARE, COMMON_WORDS_LEAST = 0.02, 20
MIXED_CASE_SHARE = 0.20  # distinct words with a capital after lowercase, relative to all words
PRINTED_HEBREW_MIN, PRINTED_HEBREW_SHARE = 4, 0.75  # distinct confident words, and share of all alphabetic words
_LATIN_WORD = re.compile(r"[A-Za-z]{3,}")


def _scan_with_hidden_text(page, textpage) -> bool:
    """Whether the page is a picture as large as the page with text behind it that does not show."""
    import pypdfium2.raw as raw

    first = next((obj for i in range(raw.FPDFText_CountChars(textpage))
                  if chr(raw.FPDFText_GetUnicode(textpage, i)).isalpha() and (obj := raw.FPDFText_GetTextObject(textpage, i))), None)
    if first is None or raw.FPDFTextObj_GetTextRenderMode(first) != raw.FPDF_TEXTRENDERMODE_INVISIBLE:
        return False
    width, height = page.get_size()
    boxes = (obj.get_bounds() for obj in page.get_objects(filter=[raw.FPDF_PAGEOBJ_IMAGE], max_depth=8))
    return any((x1 - x0) * (y1 - y0) >= PAGE_IMAGE * width * height for x0, y0, x1, y1 in boxes)


def _suspect_latin_layer(page, textpage) -> bool:
    """Look at the picture only for sustained noise, such as capitals embedded in many different words."""
    words = _LATIN_WORD.findall(textpage.get_text_range())
    if len(words) < COMMON_WORDS_LEAST or sum(word.lower() in COMMON_LATIN_WORDS for word in words) >= COMMON_WORDS_SHARE * len(words):
        return False
    irregular = {word for word in words if re.search(r"[a-z][A-Z]", word)}
    return len(irregular) >= MIXED_CASE_SHARE * len(words) and _scan_with_hidden_text(page, textpage)


def _printed_hebrew(doc: Document, page) -> bool:
    """A Latin layer can be codes or names. Require several distinct, confidently read Hebrew
    words to account for most of the words in the picture before changing the document direction.
    """
    from pypdfium2 import PdfiumError

    if time_up(doc) or (engine := engine_for(doc)) is None:
        return False
    try:
        scale = _render_scale(page, 180 / 72)
        image = page.render(scale=scale).to_pil()
        reading = engine.recognize(image, dpi=round(scale * 72), psm=3)
    except (OcrUnavailable, PdfiumError, MemoryError):
        return False
    # Punctuation and vowel marks do not change a word's script.
    words = [("".join(c for c in w.text if c.isalpha()), w.confidence) for line in reading.lines for w in line.words]
    clear = [word for word, confidence in words if confidence >= LAYER_STRONG_MIN_CONFIDENCE and _HEBREW_WORD.fullmatch(word)]
    return len(set(clear)) >= PRINTED_HEBREW_MIN and len(clear) >= PRINTED_HEBREW_SHARE * sum(bool(word) for word, _ in words)


RTL_LANGUAGES = frozenset({"heb", "yid", "ara", "fas", "urd", "syr"})


def _language_is_rtl(doc: Document) -> bool:
    """A scanned document's direction, from the OCR language it is read in (``heb`` by default)."""
    lang = (doc._ocr_settings or {}).get("lang") or "heb"
    return any(part in RTL_LANGUAGES for part in lang.split("+")[:1])


def eth_fonts_of(pdf, limit: int | None = None) -> frozenset[str]:
    """Fonts whose ð is a broken נ: ð next to a Hebrew letter, and no נ anywhere in that font.

    Decided per font over the whole document, since one file can mix a broken font and a
    healthy one (the lead's review of D2c).
    """
    import pypdfium2.raw as raw

    eth: dict[str, int] = {}
    nun: dict[str, int] = {}
    for index in range(len(pdf) if limit is None else min(len(pdf), limit)):
        if (opened := _text_of(pdf, index)) is None:
            continue
        page, textpage = opened
        try:
            count = raw.FPDFText_CountChars(textpage)
            codes = [raw.FPDFText_GetUnicode(textpage, i) for i in range(count)]
            for i, code in enumerate(codes):
                if code == 0x05E0:
                    name = _font_name(raw, textpage, i)
                    nun[name] = nun.get(name, 0) + 1
                elif code == 0x00F0:
                    near = codes[max(i - 1, 0) : i] + codes[i + 1 : i + 2]
                    if any(0x05D0 <= c <= 0x05EA for c in near):
                        name = _font_name(raw, textpage, i)
                        eth[name] = eth.get(name, 0) + 1
        finally:
            textpage.close()
            page.close()
    return frozenset(name for name in eth if not nun.get(name))


SHIFTED_MIN_WORDS = 10
SHIFTED_WORD_SHARE = 0.8
SHIFTED_FINAL_EDGE = 0.9
_FINAL_BYTES = (0xEA, 0xED, 0xEF, 0xF3, 0xF5)  # ך ם ן ף ץ


def shifted_fonts_of(pdf, limit: int | None = None) -> dict[str, str]:
    """Private-use cp1255 fonts. Western alphabets need independent checks on each page."""
    import pypdfium2.raw as raw

    words: dict[tuple[str, str], list[list[int]]] = {}  # (font, kind) -> words of shifted codes
    other_words: dict[str, int] = {}
    hebrew: set[str] = set()
    for index in range(len(pdf) if limit is None else min(len(pdf), limit)):
        if (opened := _text_of(pdf, index)) is None:
            continue
        page, textpage = opened
        try:
            count = raw.FPDFText_CountChars(textpage)
            current: list[int] = []
            current_font = ""
            for i in range(count + 1):
                code = raw.FPDFText_GetUnicode(textpage, i) if i < count else 0x20
                letter_like = 0xE0 <= code <= 0xFA or 0xF0E0 <= code <= 0xF0FA or (0x41 <= code <= 0x5A) or (0x61 <= code <= 0x7A) or (0x05D0 <= code <= 0x05EA)
                if letter_like:
                    name = _font_name(raw, textpage, i)
                    if 0x05D0 <= code <= 0x05EA:
                        hebrew.add(name)
                    if current and name != current_font:
                        _close_word(current, current_font, words, other_words)
                        current = []
                    current_font = name
                    current.append(code)
                elif current:
                    _close_word(current, current_font, words, other_words)
                    current = []
        finally:
            textpage.close()
            page.close()
    out: dict[str, str] = {}
    for (font, kind), found in words.items():
        if kind != "pua" or font in hebrew or len(found) < SHIFTED_MIN_WORDS:
            continue
        if len(found) < SHIFTED_WORD_SHARE * (len(found) + other_words.get(font, 0)):
            continue
        base = 0xF000 if kind == "pua" else 0
        finals = [(n, len(w)) for w in found if len(w) > 1 for n, code in enumerate(w) if code - base in _FINAL_BYTES]
        if len(finals) < 3:
            continue
        at_end = sum(1 for n, size in finals if n == size - 1) / len(finals)
        at_start = sum(1 for n, size in finals if n == 0) / len(finals)
        if max(at_end, at_start) >= SHIFTED_FINAL_EDGE:  # logical order, or visual order: one edge, consistently
            out[font] = kind
    return out


def _close_word(word: list[int], font: str, words: dict, other_words: dict) -> None:
    for kind, low, high in (("latin1", 0xE0, 0xFA), ("pua", 0xF0E0, 0xF0FA)):
        if all(low <= code <= high for code in word):
            words.setdefault((font, kind), []).append(list(word))
            return
    other_words[font] = other_words.get(font, 0) + 1


SAUVOLA_THRESHOLDING = 2  # Tesseract's thresholding_method for the retry of an empty page
# A photo option's reading is kept only if its words' confidence averages this much: on pictures with no text,
# both options can otherwise return words. Set on made-up pages; not measured on real photos.
PHOTO_MIN_CONFIDENCE = 50.0
DESKEW_TEXT_MIN_DEG = 1.0  # a page with no ruled table is turned straight only from this skew (degrees)
RULE_PAD_PT = 2.0  # around a ruling found in a scan
# A kept OCR layer whose scan has this share of its ink (and SHORT_INK_MIN_PX), in dense areas,
# outside every layer line and ruling is partial. A correct layer leaves little or none, even over a
# scan skewed under an unskewed layer; a missing paragraph of a few lines on a full page leaves more.
# A line or two left out of the layer is below this and not detected.
LAYER_SCAN_SHORT_SHARE = 0.10
LAYER_SCAN_TILE_PT = 30.0  # uncovered ink counts only where it is dense, as text is (dense_ink_outside)
LAYER_SCAN_DENSITY = 0.07
try:  # Pillow >= 9.1
    from PIL.Image import Resampling as _Resampling

    _BICUBIC = _Resampling.BICUBIC
except ImportError:  # pragma: no cover
    from PIL.Image import BICUBIC as _BICUBIC

LAYER_SCAN_PAD = 0.5  # of the median layer line height: a scan's glyphs sit near, not on, their layer boxes


LAYER_CHECK_LINES = 6  # lines of a page's OCR layer read again, spread over the page
LAYER_CHECK_MIN_LETTERS = 8  # a line with fewer letters says too little
LAYER_CHECK_AGREEMENT = 0.5  # the median letter agreement under which the two readings differ
LAYER_MISSPELT_MIN = 0.15  # the layer's share of misspelt words above which it looks wrong on its own
LAYER_MISSPELT_MARGIN = 0.10  # ... and by how much it must exceed our reading's share
# When the two readings share barely a third of their letters, far below what a right layer shares with
# our reading, the layer's own misspelling needs less weight: a table page's layer is mostly short cells,
# numbers and dates, which a scrambled layer misspells less. The margin over our reading still holds.
LAYER_STRONG_DISAGREEMENT = 0.35
LAYER_MISSPELT_MIN_STRONG = 0.10
# ... and only when our reading is clearly credible: this confident, and with enough words of its own to be
# spell-checked. On real Internet Archive layers (Tesseract's, over pointed and two-column pages) the line
# pairing can fail outright (agreement 0.0) at our confidence 57-74, with the layer no worse than ours.
LAYER_STRONG_MIN_CONFIDENCE = 80.0
MISSPELT_MIN_WORDS = 5  # fewer words say nothing about spelling

_FINALS = frozenset("ךםןףץ")
_HAS_FINAL = frozenset("כמנפצ")
_HEBREW_WORD = re.compile(r"^[א-ת]{2,}$")


def misspelt_share(text: str) -> float | None:
    """The share of Hebrew words spelt in a way Hebrew never is: a final form (ך ם ן ף ץ) inside a
    word, or a word ending in the plain form of a letter that has a final one (כ מ נ פ צ). Words with
    a geresh, gershayim or quote (abbreviations, foreign words) are left out. A layer that is a
    scramble of the page's letters breaks this rule in a large share of its words; real text, and
    Tesseract's reading of it, almost never do. None for fewer than ``MISSPELT_MIN_WORDS`` words."""
    words = []
    for token in text.split():
        token = token.strip(".,;:!?()[]{}-–—")
        if _HEBREW_WORD.match(token):
            words.append(token)
    if len(words) < MISSPELT_MIN_WORDS:
        return None
    odd = sum(1 for w in words if any(ch in _FINALS for ch in w[:-1]) or w[-1] in _HAS_FINAL)
    return odd / len(words)


@dataclass
class LayerCheck:
    """A second reading of a few lines of an invisible OCR layer (``_check_ocr_layer``)."""

    agreement: float  # the median letter agreement between the layer and our line OCR
    confidence: float | None  # our line OCR's mean word confidence
    layer_misspelt: float | None  # the layer's share of misspelt words (``misspelt_share``)
    ocr_misspelt: float | None  # the same, in our reading of the sampled lines
    pooled: bool = False  # short lines were pooled, as no line had LAYER_CHECK_MIN_LETTERS letters
    digit_agreement: float | None = None  # the digits' agreement over the sampled lines (``_digit_agreement``)
    digits: int = 0  # the layer's digits in the sampled lines
    digit_confidence: float | None = None  # our reading's mean confidence on its words with digits

    @property
    def disagrees(self) -> bool:
        return self.agreement < LAYER_CHECK_AGREEMENT

    @property
    def layer_is_wrong(self) -> bool:
        """Our reading is the credible one: it disagrees, it is confident, and the layer is misspelt
        on its own evidence, well beyond our reading. Disagreement alone says nothing of which side is
        wrong: on a hard scan a good foreign layer can beat our OCR."""
        if not self.disagrees or self.confidence is None or self.confidence < REGION_MIN_CONFIDENCE:
            return False
        if (LAYER_POOLED_REPLACE and self.pooled and self.layer_misspelt is None and self.ocr_misspelt is None
                and self.agreement < LAYER_STRONG_DISAGREEMENT and self.confidence >= LAYER_POOLED_MIN_CONFIDENCE):
            # A page of short cells (codes, numbers, one-word cells) gives neither side words enough to
            # spell-check. There, a very confident reading that shares under a third of the layer's letters
            # replaces it: a right layer shares nearly all of them.
            return True
        strong = (self.agreement < LAYER_STRONG_DISAGREEMENT and self.confidence >= LAYER_STRONG_MIN_CONFIDENCE
                  and self.ocr_misspelt is not None)
        floor = LAYER_MISSPELT_MIN_STRONG if strong else LAYER_MISSPELT_MIN
        if self.layer_misspelt is None or self.layer_misspelt < floor:
            return False
        return self.layer_misspelt >= (self.ocr_misspelt or 0.0) + LAYER_MISSPELT_MARGIN

    @property
    def digits_agree(self) -> bool:
        """Our confident reading shares the layer's digits: on a layer of amounts, dates and codes, with
        no words to spell-check and next to no letters, that is the evidence the layer is right."""
        return _digits_agree(self.digit_agreement, self.digits, self.digit_confidence)

    def signals(self) -> dict[str, float]:
        out = {"ocr_layer_agreement": round(self.agreement, 3)}
        if self.digit_agreement is not None:
            out["ocr_layer_digit_agreement"] = round(self.digit_agreement, 3)
            out["ocr_layer_digits"] = self.digits
        if self.digit_confidence is not None:
            out["ocr_layer_digit_confidence"] = round(self.digit_confidence, 1)
        if self.confidence is not None:
            out["ocr_layer_check_confidence"] = round(self.confidence, 1)
        if self.layer_misspelt is not None:
            out["ocr_layer_misspelt_share"] = round(self.layer_misspelt, 3)
        if self.ocr_misspelt is not None:
            out["ocr_check_misspelt_share"] = round(self.ocr_misspelt, 3)
        if self.pooled:
            out["ocr_layer_check_pooled"] = 1
        return out


DAMAGED_WORDS_MIN = 2  # a hidden OCR layer with this many words that hold a stray sign ("עול%מות") is read again by OCR
DAMAGED_AGREES = 0.9  # a layer whose sampled lines agree with our reading this well is right but for a few words: ...
# ... our reading must have this share of its letters (a worse layer is padded with junk), every number of two digits or more, and
# all but this many of its digits: our reading of a table can miss or change numbers that the layer has right.
DAMAGED_LETTERS_KEPT, DAMAGED_LETTERS_KEPT_BAD, DAMAGED_DIGITS_LOST = 0.95, 0.5, 5
_NUMBER = re.compile(r"\d[\d,.]*\d")


def _page_reading(blocks):
    return "\n".join(block.text if block.kind != "table" else "\n".join(cell.text for row in block.cells for cell in row)
                     for block in blocks)


def _read_space_damage(doc: Document, index: int, page, width, height, signals, text: PageText, flags, built: PageLines) -> bool:
    """Keep the layer unless a substantial loss is confirmed by a fuller reading of the picture."""
    if (text.space_letters < SPACE_LETTER_SHARE * (signals["hebrew_letters"] + signals["latin_letters"])
            or time_up(doc) or engine_for(doc) is None):
        return False
    lists = doc.blocks, doc.unread, doc.pages, doc.form_fields
    starts = [len(items) for items in lists]
    _ocr_over_layer(doc, index, page, width, height, "T3", dict(signals, painted_whitespace=True), text,
                    flags + ["broken_font_mapping", "text_layer_whitespace_draws_ink"])
    read = _page_reading(doc.blocks[starts[0]:])
    if (len(doc.pages) != starts[2] + 1 or doc.pages[-1].route != "ocr"
            or sum("א" <= ch <= "ת" for ch in read) < signals["hebrew_letters"] + text.space_letters):
        for items, start in zip(lists, starts):
            del items[start:]
        return False
    blocks = doc.blocks[starts[0]:]
    if doc.options.get("repairs", True) and not (text.invisible or text.misdrawn_digits):
        from heocr.pdf.layerfigures import retain

        count, delta = retain(blocks, _digit_runs(text.atoms, unsure_only=False))
        if count:
            record = doc.pages[-1]
            record.signals["ocr_layer_figures"] = count
            if "chars_ocr" in record.coverage:
                record.coverage["chars_ocr"] += delta
            read = _page_reading(blocks)
        if not _number_flags_enabled(doc):
            for block in blocks:
                for line in block.lines or ():
                    line.number_boxes = None
    # Compare the retained text, including repeated figures, without quoting either reading.
    layer = "\n".join(line.text for line in built.lines)
    if Counter(_NUMBER.findall(layer)) != Counter(_NUMBER.findall(read)):
        doc.unread.append(Unread(scope="page", reason="ocr_number_disagreement", page=index,
                                 detail="OCR and the damaged text layer disagree on numbers. Check the printed figures."))
    return True


def _replace_damaged_layer(doc: Document, index: int, page, width, height, signals, text: PageText, flags, built: PageLines,
                           damaged: int, check: LayerCheck) -> bool:
    """Read by OCR a page whose hidden OCR layer has damaged words. That reading replaces the layer when it has at most half as
    many of them, enough letters read surely, and the numbers of a layer that is mostly right; otherwise nothing of it stays,
    and the layer is read as ever."""
    if time_up(doc):
        return False
    lists = doc.blocks, doc.unread, doc.pages, doc.form_fields
    first = [len(items) for items in lists]
    # A mostly readable layer is independent evidence about the words and numbers on the page.
    # Keep the ordinary OCR route against which its replacement was checked. Only an unreliable
    # layer gets the same line recognition as a scan whose hidden text was discarded outright.
    agrees = check.agreement >= DAMAGED_AGREES
    recognize = _ocr_page if agrees else _ocr_over_layer
    recognize(doc, index, page, width, height, "T4", dict(signals), text, flags + ["foreign_ocr_layer", "ocr_layer_damaged"])
    blocks = doc.blocks[first[0]:]
    read = "\n".join(block.text if block.kind != "table" else "\n".join(cell.text for row in block.cells for cell in row) for block in blocks)
    share = DAMAGED_LETTERS_KEPT if agrees else DAMAGED_LETTERS_KEPT_BAD
    layer = "\n".join(line.text for line in built.lines)
    digits_lost = sum(ch.isdigit() for ch in layer) - sum(ch.isdigit() for ch in read)
    figures_kept = not Counter(_NUMBER.findall(layer)) - Counter(_NUMBER.findall(read)) and digits_lost <= DAMAGED_DIGITS_LOST
    if (len(doc.pages) == first[2] + 1 and doc.pages[-1].route == "ocr" and 2 * damaged_words(read) <= damaged
            and _sure_letters(blocks) >= share * _letters_digits(layer) and (figures_kept or not agrees)):
        return True
    for items, count in zip(lists, first):
        del items[count:]
    return False


def _layer_crop(box, scale):
    return (max(0, int((box[0] - 2) * scale)), max(0, int((box[1] - 2) * scale)),
            int((box[2] + 2) * scale), int((box[3] + 2) * scale))


def _layer_readings(engine, image, scale, lines):
    """One independent PSM 7 reading per crop, in sample order, on the same engine.

    Keep batches bounded even for a page of pooled short lines. An incomplete
    or failed batch provides no evidence. Retry that group one line at a time
    so a failed individual check still takes the normal unavailable route.
    """
    dpi = round(scale * 72)
    for start in range(0, len(lines), AHEAD_BATCH):
        crops = [image.crop(_layer_crop(line.bbox, scale)) for line in lines[start:start + AHEAD_BATCH]]
        if len(crops) > 1 and isinstance(engine, Tesseract):
            try:
                results = engine.recognize_line_batch(crops, dpi)
            except (OcrUnavailable, OSError, ValueError):
                results = []
            if len(results) == len(crops):
                yield from results
                continue
        for crop in crops:
            yield engine.recognize(crop, dpi=dpi, psm=7)


def _check_ocr_layer(doc: Document, page, built: PageLines) -> LayerCheck | None:
    """A second reading of an invisible OCR layer.

    Up to ``LAYER_CHECK_LINES`` lines with at least ``LAYER_CHECK_MIN_LETTERS`` letters, spread over the
    page, are OCR'd as separate lines (``--psm 7``) and compared with the layer, letters only. The result
    also holds our reading's confidence and both sides' misspelt-word shares, from which
    ``LayerCheck.layer_is_wrong`` decides. When no line has that many letters, short lines are pooled
    (``_pooled_lines``). None when there is no OCR engine, or nothing to check.
    """
    import difflib

    engine = engine_for(doc)
    if engine is None:
        return None
    letters = lambda text: sum(ch.isalpha() for ch in text)
    groups = [[line] for line in built.lines if letters(line.text) >= LAYER_CHECK_MIN_LETTERS]
    pooled = False
    if not groups and LAYER_CHECK_POOLED:
        groups, pooled = _pooled_lines(built.lines, letters), True
    if not groups:
        return None
    step = max(1, len(groups) // LAYER_CHECK_LINES)
    sample = groups[::step][:LAYER_CHECK_LINES]
    image, scale = _render(page, frame_of(page))
    ratios, confidences, readings = [], [], []
    readings_by_line = _layer_readings(engine, image, scale, [line for group in sample for line in group])

    for group in sample:
        texts = []
        for line in group:
            try:
                result = next(readings_by_line)
            except OcrUnavailable:
                return None
            texts.append(" ".join(item.text for item in result.lines))
            confidences.extend(w.confidence for item in result.lines for w in item.words)
        text = " ".join(texts)
        readings.append(text)
        read = "".join(ch for ch in text if ch.isalpha())
        layer = "".join(ch for line in group for ch in line.text if ch.isalpha())
        ratios.append(difflib.SequenceMatcher(None, layer, read, autojunk=False).ratio())
    ratios.sort()
    try:
        digit_agreement, digits, digit_confidence = _digit_agreement(doc, built, image, scale)
    except OcrUnavailable:
        digit_agreement, digits, digit_confidence = None, 0, None
    return LayerCheck(
        agreement=ratios[len(ratios) // 2],
        confidence=sum(confidences) / len(confidences) if confidences else None,
        layer_misspelt=misspelt_share(" ".join(line.text for line in built.lines)),
        ocr_misspelt=misspelt_share(" ".join(readings)),
        pooled=pooled,
        digit_agreement=digit_agreement,
        digits=digits,
        digit_confidence=digit_confidence,
    )


def _digits_agree(agreement: float | None, digits: int, confidence: float | None) -> bool:
    return (agreement is not None and digits >= LAYER_DIGIT_MIN and agreement >= LAYER_DIGIT_KEEP
            and confidence is not None and confidence >= LAYER_DIGIT_MIN_CONFIDENCE)


def _layer_digits(doc: Document, page, built: PageLines) -> tuple[float | None, int, float | None]:
    """``_digit_agreement`` on its own, for a layer with no letters to check (a page of bare numbers)."""
    if number_engine_for(doc) is None:
        return None, 0, None
    image, scale = _render(page, frame_of(page))
    try:
        return _digit_agreement(doc, built, image, scale)
    except OcrUnavailable:
        return None, 0, None


def _digit_agreement(doc: Document, built: PageLines, image, scale: float) -> tuple[float | None, int, float | None]:
    """The digits of up to ``LAYER_CHECK_LINES`` layer lines with at least ``LAYER_DIGIT_MIN_LINE`` digits,
    spread over the page, against a reading of the same lines in ``eng`` (``number_engine_for``: stock
    ``heb`` misreads isolated digits, "860" as "00"): the median per-line agreement of the lines' numbers,
    the layer's digit count, and that reading's mean confidence on its words with digits."""
    engine = number_engine_for(doc)
    digit_lines = [line for line in built.lines if sum(ch.isdigit() for ch in line.text) >= LAYER_DIGIT_MIN_LINE]
    if engine is None or not digit_lines:
        return None, 0, None
    step = max(1, len(digit_lines) // LAYER_CHECK_LINES)
    ratios, digits, confidences = [], 0, []
    sample = digit_lines[::step][:LAYER_CHECK_LINES]
    for line, result in zip(sample, _layer_readings(engine, image, scale, sample), strict=True):
        text = " ".join(line_.text for line_ in result.lines)
        # Numbers as a bag, not a string: the two readings may order a row's cells differently.
        layer, ours = Counter(re.findall(r"\d+", line.text)), Counter(re.findall(r"\d+", text))
        digits += sum(len(n) * c for n, c in layer.items())
        both = sum(len(n) * c for n, c in (layer & ours).items())
        total = sum(len(n) * c for n, c in (layer + ours).items())
        ratios.append(2 * both / total if total else 0.0)
        confidences.extend(w.confidence for line_ in result.lines for w in line_.words if any(ch.isdigit() for ch in w.text))
    ratios.sort()
    return ratios[len(ratios) // 2], digits, (sum(confidences) / len(confidences) if confidences else None)


# A page whose layer has no line of LAYER_CHECK_MIN_LETTERS letters (a table of one-word cells) was not
# checked at all, so a wrong layer there was kept by default. Its short lines are
# pooled instead: consecutive lines of at least LAYER_POOL_MIN_LETTERS letters, in reading order, until a
# group reaches LAYER_CHECK_MIN_LETTERS. Each line is still read on its own crop.
LAYER_CHECK_POOLED = True
LAYER_POOL_MIN_LETTERS = 2
# Off: evaluation's held-out check (a fresh seed base) found no page for it to act on, so its gain is unshown.
# Kept, switchable, for a held-out set with all-table pages to test it.
LAYER_POOLED_REPLACE = False  # a pooled page with no spelling evidence on either side may be replaced (LayerCheck.layer_is_wrong)
LAYER_POOLED_MIN_CONFIDENCE = 85.0
# Digits: a layer of amounts, dates and codes has no words to spell-check, and its letters can be few (Latin
# codes, which a Hebrew model reads poorly). Its digits are compared with our reading of the same lines.
# A layer with neither Hebrew nor Latin text (``classify``) is kept only when they agree; otherwise it is
# read again by OCR, as a foreign layer is.
LAYER_DIGIT_MIN_LINE = 3  # a line with fewer digits says too little
LAYER_DIGIT_MIN = 30  # digits over the sampled lines
LAYER_DIGIT_KEEP = 0.8
LAYER_DIGIT_MIN_CONFIDENCE = 70.0


def _pooled_lines(lines, letters) -> list[list]:
    groups, group = [], []
    for line in lines:
        if letters(line.text) < LAYER_POOL_MIN_LETTERS:
            continue
        group.append(line)
        if sum(letters(item.text) for item in group) >= LAYER_CHECK_MIN_LETTERS:
            groups.append(group)
            group = []
    return groups


def read_t1(doc: Document, page_index: int, built: PageLines) -> int:
    """Read a T1 page's built lines into blocks. Returns the characters read."""
    read = 0
    for group in paragraphs(built):
        lines: list[Line] = []
        bullets: Counter = Counter()
        inline_brackets: Counter = Counter()
        eths = 0
        shifted, by_ocr, digits, symbols = Counter(), Counter(), Counter(), Counter()
        for line in group:
            # Collect all font repairs in one traversal, preserving the record order below.
            for atom in line.atoms:
                rule = atom.repaired
                if not rule:
                    continue
                if rule == repairs.LATIN1_ETH_NUN.rule_id:
                    eths += 1
                elif rule == repairs.CP1255_SHIFTED_FONT.rule_id:
                    shifted[_shifted_code(doc, atom), atom.text] += 1
                elif rule == repairs.FONT_PRIVATE_USE_BY_OCR.rule_id:
                    # _attach_marks appended any points after learning the base letter.
                    code = doc._font_codes[(atom.font, atom.text[0])]
                    by_ocr[f"U+{ord(code):04X}", atom.text[0]] += 1
                elif rule == repairs.PDF_SYMBOL_SHAPE.rule_id:
                    symbols["U+FFFD", atom.text] += 1
                elif rule in (repairs.FONT_DIGIT_GLYPHS.rule_id, repairs.FONT_DIGITS_BY_OCR.rule_id, repairs.LEGACY_HEBREW.rule_id):
                    digits[rule, atom.layer_text, atom.text] += 1
            text = line.text
            if doc.options.get("repairs", True):
                text, changes = repairs.symbol_font_bullet(text)
                if changes:
                    bullets.update(changes)
                    line.flags.append("bullet_symbol_mapped")
            punctuation: dict[int, str] = {}
            brackets: dict[int, str] = {}
            if text == line.text and any(a.pdf_punctuation or a.settled for a in line.atoms):
                rtl = line.direction == "rtl"
                lead = rtl and bool(lines) and repairs.continues_latin(lines[-1].text)
                rebuilt, _, _ = logical_text(line.atoms, rtl, lead, punctuation=punctuation, brackets=brackets, ltr=not rtl)
                if rebuilt != text and not rtl:  # a right-to-left list of Latin references
                    punctuation.clear()
                    brackets.clear()
                    rebuilt, _, _ = logical_text(line.atoms, True, punctuation=punctuation, brackets=brackets)
                if rebuilt != text:
                    punctuation.clear()
                    brackets.clear()
                elif rtl and doc._pdf_inline_brackets:
                    revised_punctuation: dict[int, str] = {}
                    revised_brackets: dict[int, str] = {}
                    revised, _, revised_flags = logical_text(
                        line.atoms, rtl, lead, punctuation=revised_punctuation,
                        brackets=revised_brackets, inline_brackets=True,
                    )
                    if "pdf_inline_brackets_witnessed" in revised_flags and revised != text:
                        old_marks = "".join(ch for ch in text if ch in "()[]")
                        new_marks = "".join(ch for ch in revised if ch in "()[]")
                        inline_brackets[(old_marks, new_marks)] += 1
                        text, punctuation, brackets = revised, revised_punctuation, revised_brackets
            lines.append(Line(text, line.bbox, line.direction, punctuation, brackets,
                              _brackets_settled=line.settled_seen))
        flags = sorted({flag for line in group for flag in line.flags})
        block_repairs = _logged(bullets, eths, by_ocr, shifted, digits)
        if symbols:
            block_repairs += repairs.record(repairs.PDF_SYMBOL_SHAPE, symbols)
        block_repairs += repairs.record(repairs.PDF_INLINE_BRACKETS, inline_brackets)
        bbox = [
            min(line.bbox[0] for line in group),
            min(line.bbox[1] for line in group),
            max(line.bbox[2] for line in group),
            max(line.bbox[3] for line in group),
        ]
        block_text = "\n".join(line.text for line in lines)
        read += sum(1 for ch in block_text if not ch.isspace() and not unicodedata.combining(ch))
        doc.blocks.append(
            Block(
                kind="text",
                text=block_text,
                page=page_index,
                bbox=bbox,
                source="text_layer",
                tool=TOOL,
                direction=group[0].direction,
                lines=lines,
                repairs=block_repairs,
                flags=flags + text_flags(block_text),
            )
        )
    return read


def _logged(bullets: Counter, eths: int, by_ocr: Counter, shifted: Counter | None = None, digits: Counter | None = None) -> list[dict]:
    """The repair log of a block read from the layer: bullets, ð per font, codes learned by OCR,
    cp1255-shifted fonts, and substitutions evidenced by the glyph or print
    (``digits``: counts by rule, original cluster and restored cluster)."""
    out = repairs.record(repairs.SYMBOL_FONT_BULLET, bullets)
    if eths:
        out += repairs.record(repairs.LATIN1_ETH_NUN, Counter({("U+00F0", "נ"): eths}))
    if by_ocr:
        out += repairs.record(repairs.FONT_PRIVATE_USE_BY_OCR, by_ocr)
    if shifted:
        out += repairs.record(repairs.CP1255_SHIFTED_FONT, shifted)
    for rule in (repairs.FONT_DIGIT_GLYPHS, repairs.FONT_DIGITS_BY_OCR, repairs.LEGACY_HEBREW):
        changes = Counter({(layer, shown): n for (rule_id, layer, shown), n in (digits or {}).items() if rule_id == rule.rule_id})
        if changes:
            out += repairs.record(rule, changes)
    return out


def _shifted_code(doc: Document, atom) -> str:
    """The code a cp1255-shifted font drew for a restored letter."""
    return _shifted_code_of(doc, atom.font, atom.text)


def _shifted_code_of(doc: Document, font: str, letter: str) -> str:
    byte = letter.encode("cp1255")[0]
    return f"U+{(0xF000 + byte) if doc._shifted_fonts.get(font) == 'pua' else byte:04X}"


def _log_cell_repairs(doc: Document, table: Block) -> None:
    """A table logs the repairs made in its cells, as a paragraph logs its own."""
    ledger = table._cell_repairs
    if ledger is None:
        return
    table.repairs += repairs.record(repairs.PDF_CELL_DATE_ORDER, ledger.date_order)
    table.repairs += repairs.record(repairs.PDF_SYMBOL_SHAPE, ledger.symbols)
    by_ocr = Counter({(f"U+{ord(doc._font_codes[(font, letter)]):04X}", letter): n for (font, letter), n in ledger.pua.items()})
    shifted = Counter({(_shifted_code_of(doc, font, letter), letter): n for (font, letter), n in ledger.shifted.items()})
    table.repairs += _logged(ledger.bullets, ledger.eth, by_ocr, shifted, ledger.digits) + repairs.record(repairs.PDF_BIDI_PUNCTUATION, ledger.punctuation)
    table.repairs += repairs.record(repairs.PDF_CELL_SIGN_ORDER, ledger.sign_order)
    table.repairs += repairs.record(repairs.PDF_CELL_AMOUNT_ORDER, ledger.amount_order)
    table._cell_repairs = None


def read_pdf(body: bytes, doc: Document) -> None:
    """Fill ``doc`` with a PDF's pages. PDFs are read one at a time in a process; the wait is not part of the time limit."""
    asked = _now()
    with PDFIUM:
        if doc._deadline is not None:
            doc._deadline += _now() - asked
        _read_pdf(body, doc)


def _read_pdf(body: bytes, doc: Document) -> None:
    import pypdfium2 as pdfium
    import pypdfium2.version as pdfium_version

    from heocr.pdf import resume
    from heocr.pdf.acroform import AcroForm

    doc.components["pypdfium2"] = str(pdfium_version.PYPDFIUM_INFO)
    doc.components["pdfium"] = str(pdfium_version.PDFIUM_INFO)
    try:
        pdf = pdfium.PdfDocument(body)
    except pdfium.PdfiumError as exc:
        reason = "pdf_encrypted" if "password" in str(exc).lower() else "pdf_unreadable"
        doc.unread.append(Unread(scope="document", reason=reason, detail=str(exc)[:200]))
        doc.flags.append("not_read")
        return
    forms = None
    try:
        forms = AcroForm(pdf, doc)
        doc.page_count = len(pdf)
        if doc._table_proposer is not None:
            doc._pdf_body = body
        pages = min(len(pdf), doc._max_pages)
        page_limit(doc, len(pdf))
        corrected = correct_sizes(pdf, pages)
        suggest_pointed = (doc._ocr_settings or {}).pop("detect_pointed", False)
        reads_rtl = _language_is_rtl(doc)
        verdict = document_is_rtl(pdf, pages, (lambda page: _printed_hebrew(doc, page)) if reads_rtl else None)
        doc._rtl = reads_rtl if verdict is None else verdict
        eth_fonts = eth_fonts_of(pdf, pages) if doc.options.get("repairs", True) else frozenset()
        doc._shifted_fonts = shifted_fonts_of(pdf, pages) if doc.options.get("repairs", True) else {}
        if doc._shifted_fonts:
            doc._rtl = True  # its letters are Hebrew, though the layer shows none
            doc.flags.append("font_cp1255_shifted")
        font_maps = _learn_font_maps(doc, pdf) if doc.options.get("repairs", True) else {}
        digit_fonts = DigitFonts()
        if suggest_pointed:  # before the pages are read: pointed print is read with the pointed model
            from contextlib import closing

            from heocr.ocr import pointed_hint

            def preview(index):
                try:
                    with closing(pdf[index]) as page:
                        if not doc.options.get("force_ocr"):
                            with closing(page.get_textpage()) as text:
                                # Keep the page model that found the margins, rows and cells. The pointed
                                # line reader can still find vowel marks on the individual scan.
                                if text.count_chars():
                                    return None
                        return pointed_hint.preview_pdf(page, pointed_hint.EDGE)
                except (pdfium.PdfiumError, MemoryError) as exc:
                    raise OSError("PDF page could not be sampled") from exc

            routes.detect_pointed(doc, pages, preview)
        # Rebuild document-wide evidence above. Replay only raw page results,
        # before any of the final passes can change earlier pages.
        checkpoints = resume.restore(doc, pages, forms, digit_fonts)
        for index in range(checkpoints.done if checkpoints else 0, pages):
            if time_up(doc):
                pages_left_unread(doc, index, pages)
                break
            progress.page(doc, index, pages)
            failed = call_failures(doc)
            first_block, first_unread, first_page = len(doc.blocks), len(doc.unread), len(doc.pages)
            first_field = len(doc.form_fields)
            try:
                page = pdf[index]
                try:
                    _read_page(doc, index, page, eth_fonts, font_maps, doc._shifted_fonts, digit_fonts)
                    try:
                        forms.collect(doc, page, doc.pages[-1], first_field)
                    except (pdfium.PdfiumError, MemoryError):
                        doc.pages[-1].flags.append("pdf_acroform_unread")
                finally:
                    page.close()
            except (pdfium.PdfiumError, MemoryError) as exc:  # one page that cannot be loaded or rendered does not lose the others
                del doc.blocks[first_block:], doc.unread[first_unread:], doc.pages[first_page:]
                del doc.form_fields[first_field:]
                _page_unreadable(doc, pdf, index, exc)
                if checkpoints:
                    checkpoints.save(doc, index)
                continue
            failed = call_failures(doc) - failed
            record = doc.pages[-1]
            if index in corrected:
                record.flags.append("page_size_corrected")
                record.signals["page_size_corrected"] = corrected[index]
            if failed:
                # A Tesseract call on this page failed or timed out (a second reading, a check, a cell):
                # whatever it would have read is missing, and the page says so.
                record.flags.append("ocr_call_failed")
                record.signals["ocr_calls_failed"] = failed
            _report_page_text_losses(doc, record, first_unread)
            if checkpoints:
                checkpoints.save(doc, index)
        forms.finish(doc)
        doc.font_maps += digit_fonts.records()
        if doc.options.get("check_numbers"):
            _check_numbers(doc, pdf, doc.options["check_numbers"])
    finally:
        if forms is not None:
            forms.close()
        pdf.close()
    if doc.pages and all("heocr_search_layer" in p.flags for p in doc.pages):
        # The layer already preserves physical OCR blocks and their roles.
        # Keep the same paragraph joining rules in the plain view.
        doc._plain_blocks = tuple(replace(b, source="ocr") for b in doc.blocks)
        return
    if doc.options.get("repairs", True):
        _repair_rtl_brackets(doc)
        _repair_latin_wraps(doc)
        _repair_witnessed_punctuation(doc)
        _repair_turned_pairs(doc)
    from heocr.pdf.furniture import mark_furniture, mark_ocr_running_headers
    from heocr.pdf.webprint import mark_site_footer, mark_site_menu

    mark_furniture(doc)
    mark_ocr_running_headers(doc)
    mark_site_menu(doc)
    mark_site_footer(doc)


def _page_unreadable(doc: Document, pdf, index: int, exc: Exception) -> None:
    """A page pdfium can't load or render: it is in the record, unread, with the reason."""
    import pypdfium2 as pdfium

    try:
        width, height = pdf.get_page_size(index)
    except pdfium.PdfiumError:
        width = height = 0.0
    doc.pages.append(Page(index, width, height, "empty", "none", {}, {"chars_total": 0, "chars_read": 0, "status": "unread"},
                          ["pdf_page_unreadable", "pdf_page_no_text"]))
    if "pdf_pages_without_text" not in doc.flags:
        doc.flags.append("pdf_pages_without_text")
    doc.unread.append(Unread(scope="page", reason="pdf_page_unreadable", page=index, detail=f"{type(exc).__name__}: {exc}"[:200]))


def _report_page_text_losses(doc: Document, page: Page, first_unread: int) -> None:
    unmapped = page.signals.get("text_layer_unmapped_glyphs", 0)
    if unmapped and page.coverage.get("status") != "ocr":
        doc.unread.append(Unread(scope="page", reason="text_layer_unmapped_glyphs", page=page.index,
                                 detail=f"glyphs without recoverable Unicode: {unmapped}"))
    ocr_chars = page.coverage.get("chars_ocr", 0)
    layer_chars = page.coverage.get("chars_read", 0)
    if ocr_chars or layer_chars > unmapped:
        return
    page.flags.append("pdf_page_no_text")
    if "pdf_pages_without_text" not in doc.flags:
        doc.flags.append("pdf_pages_without_text")
    if not any(item.scope == "page" and item.page == page.index for item in doc.unread[first_unread:]):
        doc.unread.append(Unread(scope="page", reason="pdf_page_no_text", page=page.index))


def _learn_font_maps(doc: Document, pdf) -> dict[str, dict[str, str]]:
    """``font_private_use_by_ocr`` for one document; {} when there is nothing to learn or no OCR."""
    import pypdfium2.raw as raw
    from pypdfium2 import PdfiumError

    candidates = []
    for index in range(min(len(pdf), doc._max_pages)):
        if (opened := _text_of(pdf, index)) is None:
            continue
        page, textpage = opened
        try:
            count = raw.FPDFText_CountChars(textpage)
            codes = [raw.FPDFText_GetUnicode(textpage, i) for i in range(count)]
            if any(
                0xE000 <= c <= 0xF8FF and any(0x05D0 <= n <= 0x05EA for n in codes[max(i - 1, 0) : i] + codes[i + 1 : i + 2])
                for i, c in enumerate(codes)
            ):
                candidates.append(index)
        finally:
            textpage.close()
            page.close()
    if not candidates:
        return {}
    engine = engine_for(doc)
    if engine is None:
        return {}
    from heocr.pdf.fontmap import WORD_PSM, learn

    font_letters: dict[str, Counter] = {}
    pages = []
    for index in range(min(len(pdf), doc._max_pages)):
        try:
            page = pdf[index]
            try:
                text = page_text(page, all_fonts=True)
            finally:
                page.close()
        except PdfiumError:
            continue
        for atom in text.atoms:
            if atom.font and "\u05d0" <= atom.text[:1] <= "\u05ea":
                font_letters.setdefault(atom.font, Counter())[atom.text[:1]] += 1
        if index in candidates:
            pages.append((index, text.atoms))

    def render(index: int):
        page = pdf[index]
        try:
            return _render(page, frame_of(page))
        finally:
            page.close()

    def recognize(image):
        try:
            return engine.recognize(image, dpi=RENDER_DPI, psm=WORD_PSM).lines
        except OcrUnavailable:
            return []

    try:
        maps = learn(pages, render, recognize, font_letters)
    except PdfiumError:  # a page that cannot be rendered
        return {}
    doc.font_maps = [fmap.record() for fmap in maps]
    for fmap in maps:
        for code, letter in fmap.letters.items():
            doc._font_codes[(fmap.font, letter)] = code
    return {fmap.font: fmap.letters for fmap in maps if fmap.letters}


def _check_numbers(doc: Document, pdf, scope: str = "suspect") -> None:
    """Numbers in text-layer lines and table cells against OCR of each line's own image (``heocr.pdf.numbers``).

    The second reading is in ``eng`` (``number_engine_for``): stock ``heb`` misreads digits too
    often to be a check. A table logs its cells' checks and repairs, as a paragraph logs its own.
    """
    from pypdfium2 import PdfiumError

    from heocr.pdf.numbers import LINE_PSM, PAD_PT, compare, wanted

    # A target is (block, cell or None, line): a Line of a paragraph, or a cell's [text, bbox].
    candidates: dict[int, list[tuple]] = {}
    for block in doc.blocks:
        if block.source != "text_layer" or block.page is None:
            continue
        if block.lines:
            for line in block.lines:
                if wanted(line.text, "suspect" if scope == "tables" else scope):
                    candidates.setdefault(block.page, []).append((block, None, line))
        for row in block.cells or []:
            for cell in row:
                for line in cell._lines or []:
                    if wanted(line[0], "all" if scope == "tables" else scope):
                        candidates.setdefault(block.page, []).append((block, cell, line))
    if not candidates:
        return
    engine = number_engine_for(doc)
    if engine is None:
        doc.flags.append("numbers_not_checked")
        return
    repairs_on = doc.options.get("repairs", True)
    totals: dict[int, list[int]] = {}
    touched: dict[int, Block] = {}
    for index, items in sorted(candidates.items()):
        if time_up(doc):
            # The text is read, so nothing is unread: its numbers on this page and after are not checked.
            doc.flags += [f for f in ("numbers_not_checked", "time_limit_reached") if f not in doc.flags]
            break
        try:
            page = pdf[index]
            try:
                image, scale = _render(page, frame_of(page))
            finally:
                page.close()
        except PdfiumError:
            doc.flags += [f for f in ("numbers_not_checked",) if f not in doc.flags]
            continue
        for block, cell, line in items:
            text, box = (line[0], line[1]) if cell is not None else (line.text, line.bbox)
            crop = (
                max(0, int((box[0] - PAD_PT) * scale)),
                max(0, int((box[1] - PAD_PT) * scale)),
                min(image.size[0], int((box[2] + PAD_PT) * scale) + 1),
                min(image.size[1], int((box[3] + PAD_PT) * scale) + 1),
            )
            if crop[2] <= crop[0] or crop[3] <= crop[1]:
                continue  # a degenerate line box: nothing to read a second time
            try:
                result = engine.recognize(image.crop(crop), dpi=round(scale * 72), psm=LINE_PSM)
            except OcrUnavailable:
                continue
            checked, agreed, disagreed, confirmed = compare(text, " ".join(l.text for l in result.lines), result.mean_confidence)
            if not checked:
                continue
            if not repairs_on:
                # Not repaired, the reversed token stays wrong in the output: a disagreement.
                disagreed += len(confirmed)
                confirmed = []
            page_totals = totals.setdefault(index, [0, 0, 0])
            page_totals[0] += checked
            page_totals[1] += agreed
            page_totals[2] += disagreed
            checks = block.checks or {"numbers": 0, "agreed": 0, "disagreed": 0}
            checks["numbers"] += checked
            checks["agreed"] += agreed
            checks["disagreed"] += disagreed
            block.checks = checks
            touched[id(block)] = block
            if disagreed and cell is not None and "number_disagreement" not in cell.flags:
                cell.flags.append("number_disagreement")
            for token, reading in confirmed:
                text = text.replace(token, reading, 1)
                block.repairs.append({"rule": repairs.REVERSED_DIGIT_GROUPS.rule_id, "from": token, "to": reading, "count": 1})
                block.flags = [f for f in block.flags if f != "digit_groups_suspect"] + ["digit_groups_confirmed"]
                checks["agreed"] += 1
            if confirmed:
                if cell is not None:
                    line[0] = text
                    cell.text = "\n".join(l[0] for l in cell._lines)
                else:
                    line.text = text
    for block in touched.values():
        if block.lines:
            block.text = "\n".join(line.text for line in block.lines)
        if block.checks["disagreed"]:
            block.flags.append("number_disagreement")
        elif block.checks["agreed"] < block.checks["numbers"]:
            block.flags.append("numbers_unconfirmed")
    for page in doc.pages:
        if page.index in totals:
            checked, agreed, disagreed = totals[page.index]
            page.coverage.update({"numbers_checked": checked, "numbers_agreed": agreed, "numbers_disagreed": disagreed})


def _repair_rtl_brackets(doc: Document) -> None:
    """Repair RTL text-layer brackets once, using complete local spans or document evidence."""
    done = ("brackets_mirrored", "brackets_kept_valid_as_read")
    blocks = [b for b in doc.blocks if b.source == "text_layer" and b.direction == "rtl" and b.lines]
    # A pair that its line put right and its glyphs confirm does not tell how the layer names the other brackets.
    lines = [line.text for b in blocks for line in b.lines if line.direction == "rtl" and not line._brackets_settled]
    document_mirrored = repairs.brackets_mirrored_in(lines)
    # Table cells keep their document-level decision (D3).
    for table in (b for b in doc.blocks if document_mirrored and b.kind == "table" and b.source == "text_layer"
                  and b.direction == "rtl" and "brackets_mirrored" not in b.flags):
        changes: Counter = Counter()
        for row in table.cells or []:
            for cell in row:
                flat = cell.text.replace("\n", " ")
                if not any(ch in flat for ch in "()[]{}"):
                    continue
                if repairs.bracket_order_valid(flat) and not repairs.bracket_order_valid(repairs.mirror_brackets(flat)):
                    continue  # the cell's own evidence wins, as for a paragraph
                parts = []
                for part in cell.text.split("\n"):
                    if line_is_rtl(part, True):
                        lead = bool(parts) and repairs.continues_latin(parts[-1])
                        part, changed = repairs.rtl_bracket_order(part, lead)
                        changes.update(changed)
                    parts.append(part)
                cell.text = "\n".join(parts)
        if changes:
            table.repairs += repairs.record(repairs.RTL_BRACKET_ORDER, changes)
            table.flags.append("brackets_mirrored")
    for block in blocks:
        if any(flag in block.flags for flag in done):
            continue
        flat = block.text.replace("\n", " ")
        flat_valid = repairs.bracket_order_valid(flat)
        if not document_mirrored and flat_valid is not False:
            continue
        mirrored = repairs.mirror_brackets(flat)
        labels_say_mirror = repairs.bracket_labels(mirrored) > repairs.bracket_labels(flat)
        if document_mirrored and flat_valid and not repairs.bracket_order_valid(mirrored) and not labels_say_mirror:
            # The paragraph's own evidence wins: balanced as read, broken when mirrored (another
            # source inside the document, such as photo credits). Left as read. Unless its section
            # labels read right only mirrored ("(ג)" read as ")ג("): then the balance as read is a
            # false pair, a parenthesis closed from the paragraph before with one opened into the next.
            block.flags.append("brackets_kept_valid_as_read")
            continue
        changes: Counter = Counter()
        previous = ""
        for line in block.lines:
            lead = repairs.continues_latin(previous)
            if line.direction == "rtl" and (
                document_mirrored or repairs.inline_brackets_mirrored(line.text, lead)
            ):
                line.text, changed = repairs.rtl_bracket_order(line.text, lead, witnessed=line._pdf_punctuation)
                changes.update(changed)
            previous = line.text
        if changes:
            block.text = "\n".join(line.text for line in block.lines)
            block.repairs += repairs.record(repairs.RTL_BRACKET_ORDER, changes)
            block.flags = [f for f in block.flags if f != "rtl_brackets_unverified"] + ["brackets_mirrored"]


def _repair_witnessed_punctuation(doc: Document) -> None:
    """Apply exact glyph observations after the legacy text-layer passes."""
    for block in doc.blocks:
        changes: Counter = Counter()
        for line in block.lines or ():
            if line._pdf_punctuation:
                line.text, changed = repairs.pdf_bidi_punctuation(line.text, line._pdf_punctuation)
                changes.update(changed)
            if line._pdf_brackets:
                line.text, changed = repairs.pdf_bidi_brackets(line.text, line._pdf_brackets)
                changes.update(changed)
        if changes:
            block.text = "\n".join(line.text for line in block.lines)
            block.repairs += repairs.record(repairs.PDF_BIDI_PUNCTUATION, changes)


def _repair_latin_wraps(doc: Document) -> None:
    """``latin_wrap_brackets`` in the RTL text-layer paragraphs and table cells, after the document's
    bracket order is decided."""
    for block in doc.blocks:
        if block.source != "text_layer" or block.direction != "rtl":
            continue
        changes: Counter = Counter()
        if block.kind == "table":
            for row in block.cells or []:
                for cell in row:
                    if "\n" in cell.text:
                        cell.text, changed = repairs.latin_wrap_brackets(cell.text)
                        changes.update(changed)
        elif block.lines and len(block.lines) > 1:
            text, changed = repairs.latin_wrap_brackets("\n".join(line.text for line in block.lines))
            if changed:
                for line, part in zip(block.lines, text.split("\n")):
                    line.text = part
                block.text = text
                changes.update(changed)
        if changes:
            block.repairs += repairs.record(repairs.LATIN_WRAP_BRACKETS, changes)
    for first, second in zip(doc.blocks, doc.blocks[1:]):
        if (first.page != second.page or first.half != second.half
                or not all(block.source == "text_layer" and block.kind == "text" and block.role == "body"
                           and block.lines and len(block.lines) == 1 and block.lines[0].direction == "rtl"
                           for block in (first, second))):
            continue
        a, b = first.lines[0].bbox, second.lines[0].bbox
        h = min(a[3] - a[1], b[3] - b[1])
        # Adjacent baselines aligned like a continuation in the same column.
        if not (h > 0 and -h / 4 <= b[1] - a[3] <= h / 3
                and abs(a[2] - b[2]) <= h / 4 and abs(a[0] - b[0]) <= h / 2):
            continue
        readings = repairs.latin_slash_wrap(first.lines[0].text, second.lines[0].text)
        for block, (text, changed) in zip((first, second), readings):
            if changed:
                block.text = block.lines[0].text = text
                block.repairs += repairs.record(repairs.LATIN_WRAP_BRACKETS, changed)


def _repair_turned_pairs(doc: Document) -> None:
    """``turned_bracket_pair`` in the text layer's paragraphs and table cells, last: what the document's bracket order left
    turned. A bracket of a paragraph that was matched to its glyph stays as the page shows it."""
    for block in doc.blocks:
        if block.source != "text_layer":
            continue
        changes: Counter = Counter()
        for row in block.cells or ():
            for cell in row:
                cell.text, changed = repairs.turned_bracket_pair(cell.text)
                changes.update(changed)
        if block.lines:
            seen, start = set(), 0
            for line in block.lines:
                seen.update(start + i for i in line._pdf_punctuation)
                start += len(line.text) + 1
            text, changed = repairs.turned_bracket_pair("\n".join(line.text for line in block.lines), seen)
            if changed:
                for line, part in zip(block.lines, text.split("\n"), strict=True):
                    line.text = part
                block.text = text
                changes.update(changed)
        if changes:
            block.repairs += repairs.record(repairs.TURNED_BRACKET_PAIR, changes)


ROTATED_SNAP_DEG = 10  # rotated characters within this of 90 or 270 degrees are read as vertical lines


def _turn(box, angle: int):
    """A page box (top-left origin) in the upright frame of text drawn at ``angle`` (pdfium's,
    clockwise: 90 or 270), and back with ``-angle``. A PDF advances glyphs along text space x, the
    upright line's left to right: at 90 degrees that runs down the page and the next line lies to
    the left; at 270 it runs up the page and the next line lies to the right."""
    x0, y0, x1, y1 = box
    if angle == 90:
        return (y0, -x1, y1, -x0)
    if angle == -90:
        return (-y1, x0, -y0, x1)
    if angle == 270:
        return (-y1, x0, -y0, x1)
    return (y0, -x1, y1, -x0)  # -270: back from the 270 frame


def _rotated_blocks(doc: Document, index: int, rotated) -> tuple[list[Block], int]:
    """Rotated layer text read as its own lines. Characters drawn at about 90 or 270 degrees (a
    vertical margin note, a stamp's caption) are turned upright, built into lines as any other
    text, and given back as blocks with their boxes on the page, flagged ``rotated_text``. Other
    angles are left to ``rotated_text_not_read``. Returns the blocks and the characters placed."""
    blocks: list[Block] = []
    placed = 0
    for target in (90, 270):
        atoms = []
        for atom, angle in rotated:
            if min(abs(angle - target), 360 - abs(angle - target)) <= ROTATED_SNAP_DEG:
                x0, y0, x1, y1 = _turn((atom.x0, atom.y0, atom.x1, atom.y1), target)
                atoms.append(Atom(atom.text, x0, y0, x1, y1, atom.size, atom.index, run=atom.run,
                                  repaired=atom.repaired, layer_text=atom.layer_text))
        if not atoms:
            continue
        built = build_lines(atoms, rtl=doc._rtl)
        for group in paragraphs(built):
            lines = [Line(line.text, list(_turn(line.bbox, -target)), line.direction) for line in group]
            bbox = [min(l.bbox[0] for l in lines), min(l.bbox[1] for l in lines), max(l.bbox[2] for l in lines), max(l.bbox[3] for l in lines)]
            text = "\n".join(line.text for line in lines)
            placed += sum(1 for line in group for a in line.atoms if not a.is_space)
            legacy = Counter((a.layer_text, a.text) for line in group for a in line.atoms if a.repaired == repairs.LEGACY_HEBREW.rule_id)
            blocks.append(Block(kind="text", text=text, page=index, bbox=bbox, source="text_layer", tool=TOOL,
                                direction=group[0].direction, lines=lines, repairs=repairs.record(repairs.LEGACY_HEBREW, legacy),
                                flags=["rotated_text", f"rotated_{target}", "reading_order_rotated_appended"] + text_flags(text)))
    return blocks, placed


def _report_side_losses(doc: Document, index: int, text: PageText, flags: list[str]) -> None:
    """Characters the page has but the route does not read are reported, never dropped quietly."""
    if text.rotated:
        flags.append("rotated_text_not_read")
        doc.unread.append(
            Unread(scope="page", reason="rotated_text_not_read", page=index, detail=f"{text.rotated} characters drawn at an angle")
        )
    if text.lone_surrogates:
        flags.append("lone_surrogates_replaced")
    if text.outside:
        flags.append("text_outside_page")
        doc.unread.append(
            Unread(scope="page", reason="text_outside_page", page=index, detail=f"{text.outside} characters drawn outside the page's visible box")
        )
    if text.clipped:
        flags.append("text_clipped_off")
        doc.unread.append(
            Unread(scope="page", reason="text_clipped_off", page=index, detail=f"{text.clipped} characters the page's clipping paths hide")
        )


def _legacy_layer(doc, page, text):
    from pypdfium2 import PdfiumError

    from heocr.pdf.legacy import check

    rendered = None

    def read_word(word):
        nonlocal rendered
        if time_up(doc) or (engine := engine_for(doc)) is None:
            return None
        try:
            if rendered is None:
                rendered = _render(page, frame_of(page))
            image, scale = rendered
            pad = round(1.5 * scale)
            crop = (max(0, round(min(a.x0 for a in word) * scale) - pad),
                    max(0, round(min(a.y0 for a in word) * scale) - pad),
                    min(image.width, round(max(a.x1 for a in word) * scale) + pad),
                    min(image.height, round(max(a.y1 for a in word) * scale) + pad))
            if crop[0] >= crop[2] or crop[1] >= crop[3]:
                return ""
            result = engine.recognize(image.crop(crop), dpi=round(scale * 72), psm=8)
            return " ".join(line.text for line in result.lines)
        except (OcrUnavailable, PdfiumError):
            return None

    sideways = (a for a, angle in text.rotated_atoms if min(abs(angle - 90), abs(angle - 270)) <= ROTATED_SNAP_DEG)
    return check(text.atoms, read_word, visible=not text.invisible, rotated=sideways)


def _read_page(doc: Document, index: int, page, eth_fonts: frozenset[str] = frozenset(), font_maps: dict | None = None, shifted: dict | None = None,
               digit_fonts: DigitFonts | None = None) -> None:
    digit_fonts = digit_fonts if digit_fonts is not None else DigitFonts()
    text = page_text(page, eth_fonts, font_maps, shifted=shifted, digit_fonts=digit_fonts, repair=doc.options.get("repairs", True))
    if "HeOCRBlank" in text.fonts and not doc.options.get("force_ocr"):
        from heocr.pdf.search_read import read_layer

        if read_layer(doc, index, page):
            return
    legacy = {}
    if doc.options.get("repairs", True) and not doc.options.get("force_ocr"):
        legacy = _legacy_layer(doc, page, text)
    settled = _settle_unsure_digits(doc, page, text, digit_fonts) if text.misdrawn_digits else {}
    width, height = page.get_size()  # after the frame: a page whose CropBox shows nothing has its MediaBox by now
    stats = object_stats(page)
    built = build_lines(text.atoms, ltr_document=not (doc._rtl or legacy.get("legacy_chars")))
    chars = "".join(a.text for a in text.atoms)
    signals = text_signals(chars, built.lines, text.invisible, text.chars_total, text.symbol_pua - text.other_pua)
    signals.update(stream_signals(stats.stream_text))
    if text.space_letters:
        signals["letters_mapped_to_spaces"] = text.space_letters
    if stats.painted_whitespace:
        signals["painted_whitespace"] = True
    signals.update(
        {
            "images": stats.images,
            "image_coverage": round(stats.image_coverage, 4),
            "paths": stats.paths,
            "outlines": stats.outlines,
            "text_objects": stats.text_objects,
            "control_chars": text.controls,
            "width": round(width, 2),
            "height": round(height, 2),
            "fonts": [name for name, _ in sorted(text.fonts.items(), key=lambda kv: -kv[1])[:5]],
        }
    )
    if settled.get("misdrawn_digits_unresolved"):
        # Digits no reading settled stay unmapped in the layer, which keeps its letters: they do not send the page to OCR.
        signals["replacement_chars"] -= settled["misdrawn_digits_unresolved"]
    shifted_chars = sum(1 for a in text.atoms if a.repaired == repairs.CP1255_SHIFTED_FONT.rule_id)
    if shifted_chars:
        signals["cp1255_shifted_chars"] = shifted_chars
    opaque, code_lines = unreadable_codes(chars, built.lines, signals, text.symbol_pua - text.other_pua, stats.image_boxes)
    if opaque:
        signals["unreadable_font_codes"] = True
    page_class, flags = classify(signals)
    if legacy:
        if boxes := legacy.pop("legacy_unread_boxes", ()):
            flags.append("legacy_hebrew_font_unverified")
            # Overprinted runs can describe one label. Compare at JSON box precision.
            seen = set()
            for box in boxes:
                key = tuple(round(v, 2) for v in box)
                if key in seen:
                    continue
                seen.add(key)
                doc.unread.append(Unread(scope="block", page=index, bbox=box, reason="legacy_hebrew_font_unverified",
                                         detail="Skipped possible Hebrew in an unverified font. Check this region against the page."))
        signals.update(legacy)
        if legacy.get("legacy_layer_unusable"):
            page_class = "T3"
            flags.append("legacy_hebrew_layer_unusable")
            doc.unread.append(Unread(scope="page", page=index, reason="legacy_hebrew_layer_unusable",
                                     detail="Possible Hebrew in a Western character map. The layer could not be verified. "
                                            "Reading the page image requires OCR."))
    if text.collapsed_mapping:
        signals["text_layer_collapsed_glyphs"] = text.collapsed_mapping
    if text.misdrawn_digits:
        signals["text_layer_misdrawn_digits"] = text.misdrawn_digits
        signals["misdrawn_digits_by_glyph"] = sum(1 for a in text.atoms if a.repaired == repairs.FONT_DIGIT_GLYPHS.rule_id)
        signals.update(settled)
        flags.append("font_digits_contradict_text_map")
    if text.unmapped:
        signals["text_layer_unmapped_glyphs"] = text.unmapped
        flags.append("text_layer_unmapped_glyphs")
    if page_class in ("T1", "T2", "T3", "T6") and stats.text_objects and not text.invisible and stats.image_coverage < PAGE_IMAGE:
        routes.born_digital(doc)
    if shifted_chars:
        # The layer was a cp1255-shifted font (a T3 layer by its state), fully restored: read as T1.
        flags.append("font_cp1255_shifted")
    forced = bool(doc.options.get("force_ocr")) and page_class != "empty"
    if forced and "ocr_layer_numbers_and_codes" in flags:
        # The layer is not checked, so the page keeps the class it had before its digits could decide.
        page_class, flags = "T4", [f for f in flags if f not in ("text_layer_is_ocr", "ocr_layer_numbers_and_codes")] + ["foreign_ocr_layer"]
    if forced:
        flags = flags + ["ocr_forced"]  # the user asked for OCR: the layer is neither checked nor read
    check = None
    if "text_layer_is_ocr" in flags and page_class in ("T1", "T2") and not forced:
        # An invisible layer over a full-page image is someone's OCR. A second reading of a few of
        # its lines tells whether the two agree; when they do not, the layer is replaced only when
        # our reading is the credible one (``LayerCheck.layer_is_wrong``). Otherwise it is kept.
        check = _check_ocr_layer(doc, page, built)
        # A layer with neither Hebrew nor Latin text, such as a table of amounts, dates and codes, used to be
        # read again as foreign. It is kept only when its digits agree with our reading; otherwise it is
        # foreign, with the same class and flags as before.
        if check is not None:
            signals.update(check.signals())
        if "ocr_layer_numbers_and_codes" in flags:
            if check is not None:
                agree = check.digits_agree
            else:
                digit_agreement, digits, digit_confidence = _layer_digits(doc, page, built)
                agree = _digits_agree(digit_agreement, digits, digit_confidence)
                if digit_agreement is not None:
                    signals.update({"ocr_layer_digit_agreement": round(digit_agreement, 3), "ocr_layer_digits": digits})
                if digit_confidence is not None:
                    signals["ocr_layer_digit_confidence"] = round(digit_confidence, 1)
            if agree:
                flags.append("ocr_layer_kept_by_digits")
            else:
                dropped = ("text_layer_is_ocr", "ocr_layer_numbers_and_codes")
                page_class, flags = "T4", [f for f in flags if f not in dropped] + ["foreign_ocr_layer"]
        elif check is None:
            flags.append("ocr_layer_unchecked")
        else:
            if check.layer_is_wrong:
                page_class, flags = "T4", flags + ["foreign_ocr_layer", "ocr_layer_disagrees"]
            elif check.disagrees:
                flags.append("ocr_layer_disagrees_kept")
    if page.get_rotation():
        flags.append("page_rotated")
    rotated_blocks: list[Block] = []
    rotated_read = 0
    layer_read = not forced and page_class not in OCR_CLASSES and page_class not in ("T3", "empty") and not (page_class == "T2" and "reversed_after_line_building" in flags)
    if layer_read and text.rotated_atoms:
        rotated_blocks, placed = _rotated_blocks(doc, index, text.rotated_atoms)
        text.rotated -= placed
        rotated_read = sum(1 for b in rotated_blocks for ch in b.text if not ch.isspace() and not unicodedata.combining(ch))
    _report_side_losses(doc, index, text, flags)
    if text.space_letters and (layer_read or page_class == "empty"):
        if _read_space_damage(doc, index, page, width, height, signals, text, flags, built):
            return
        flags.append("text_layer_whitespace_draws_ink")
        doc.unread.append(Unread(scope="page", reason="text_layer_whitespace_draws_ink", page=index,
                                 detail="The PDF maps some printed Hebrew letters to spaces. Check the page image."))
    if "text_layer_is_ocr" in flags and page_class in ("T1", "T2") and not forced:
        damaged = damaged_words("\n".join(line.text for line in built.lines))
        if damaged >= DAMAGED_WORDS_MIN:
            signals["ocr_layer_damaged_words"] = damaged
            if check is not None and _replace_damaged_layer(doc, index, page, width, height, signals, text, flags, built, damaged, check):
                return
            flags.append("ocr_layer_damaged_kept")
            doc.unread.append(Unread(scope="page", reason="ocr_layer_damaged", page=index,
                                     detail=f"words of the hidden OCR layer with signs no Hebrew word has: {damaged}"))
    if page_class == "empty":
        doc.pages.append(
            Page(index, width, height, "empty", "none", signals, {"chars_total": 0, "chars_read": 0, "status": "nothing_to_read"}, flags)
        )
        return
    # T3 reaches here only with codes no rule recovered: whole-page OCR, as the plan says.
    needs_ocr = forced or page_class in OCR_CLASSES or page_class == "T3" or (page_class == "T2" and "reversed_after_line_building" in flags)
    if needs_ocr:
        _ocr_over_layer(doc, index, page, width, height, page_class, signals, text, flags)
        return
    # From here the page is read from its text layer, in the frame its positions are in (the page
    # as displayed, or the user frame when the layer is sideways on screen): the page's size is
    # that frame's, so its blocks' boxes and its size agree.
    layer = frame_of(page)
    width, height = layer.width, layer.height
    if layer.sideways:
        flags = flags + ["text_sideways_on_screen"]
    if page_class not in READ_CLASSES:
        doc.pages.append(
            Page(
                index,
                width,
                height,
                page_class,
                "none",
                signals,
                {"chars_total": text.chars_total, "chars_read": 0, "status": "unread"},
                flags + ["route_unavailable"],
            )
        )
        doc.unread.append(Unread(scope="page", reason=f"class_{page_class}_no_route", page=index, detail=_NO_ROUTE[page_class]))
        return
    if legacy.get("legacy_chars"):
        flags.append("legacy_hebrew_by_ocr")
    # Keep the original evidence for routing. A recovered symbol must never
    # cause a damaged layer to be kept instead of reading the printed page.
    if text.unmapped_symbols and not text.invisible and not time_up(doc):
        from heocr.pdf.symbols import restore

        resolved = restore(page, layer, text.atoms, text.unmapped_symbols)
        if resolved:
            text.unmapped -= resolved
            if text.unmapped:
                signals["text_layer_unmapped_glyphs"] = text.unmapped
            else:
                signals.pop("text_layer_unmapped_glyphs", None)
                flags = [flag for flag in flags if flag != "text_layer_unmapped_glyphs"]
            built = build_lines(text.atoms, ltr_document=not doc._rtl)
    if code_lines:
        # Keep the original boxes in drawn_boxes: region OCR must not duplicate these crops.
        ignored = {id(a) for line in code_lines for a in line.atoms}
        text.atoms = [a for a in text.atoms if id(a) not in ignored]
        built = build_lines(text.atoms, ltr_document=not doc._rtl)
        flags.append("text_layer_unreadable_lines")
        signals["unreadable_font_lines"] = len(code_lines)
    # Ruled tables first: their characters go to cells, the rest to lines (D3b).
    rules = rulings(page, text.atoms) if stats.paths else ([], [])
    field_boxes = [] if not text.invisible and "text_layer_is_ocr" not in flags else None
    tables = find_tables(*rules, boxes=field_boxes)
    if field_boxes:
        from heocr.pdf.form_fields import boxed_fields

        doc.form_fields.extend(boxed_fields(index, text.atoms, field_boxes))
    table_flags = sorted({f for t in tables if not t.rows for f in t.flags if f == "table_grid_unresolved"})
    if not tables and "text_layer_is_ocr" in flags and not layer.sideways and not page.get_rotation():
        # Someone's OCR over a scan: the rulings are in the image (an outside retest's light-ruled forms).
        from heocr.pdf.ocrlayertables import image_tables, mark_ink, text_grids
        from heocr.pdf.table_edges import faint_forms, recover

        image, scale = _render(page)
        tables, image_flags = image_tables(page, lambda _: (image, scale))
        if not tables and (extra := faint_forms(image, scale, doc, index, width, height)):
            tables, image_flags = mark_ink(image.convert("L"), scale, extra)
        light, left_out = text_grids(image.convert("L"), scale, tables, text.atoms)
        if light:
            light, image_flags = mark_ink(image.convert("L"), scale, light)
            tables = tables + light
        if left_out:
            table_flags = table_flags + ["table_grid_unresolved"]
        tables.extend(recover(image.convert("L"), scale, tables, built.lines, doc, index, width, height))
        table_flags = table_flags + image_flags
    if doc._table_proposer is not None:
        # Learned proposals (D3g) for tables without rulings: native grids keep first claim, before arrange.
        ink = [(a.x0, a.y0, a.x1, a.y1, a.text) for a in text.atoms if not a.is_space]
        tables, proposal_flags = _table_proposals(doc, index, tables, width, height, layer.sideways, ink)
        table_flags = table_flags + proposal_flags
    repairs_on = doc.options.get("repairs", True)
    if repairs_on and text.invisible == 0:
        # A comparison sign may stand in a right-to-left cell of a row that reads left to right as a whole.
        candidates = [atom for line in built.lines for atom in line.atoms if atom.text in repairs.PDF_PUNCTUATION_PAIRS
                      and (line.direction == "rtl" or (doc._rtl and atom.text not in "“”")
                           or (atom.text in repairs.PDF_SIGN_PAIRS and has_hebrew(line.atoms)))]
        if candidates and not time_up(doc):
            from heocr.pdf.punctuation import observe

            observe(page, candidates)
    # Two pages side by side are read as two, in the document's order (D4c).
    halves = _spread_halves(width, text.atoms, tables, doc._rtl) if "possible_spread" in flags else None
    if halves is not None:
        gutter, parts = halves
        flags = flags + ["spread_split"]
        signals = {**signals, "spread_gutter": [round(gutter[0], 2), round(gutter[1], 2)]}
    else:
        parts = [(None, text.atoms, tables)]

    def read_parts():
        """The page's parts read in order by the rules."""
        in_tables = in_lines = line_ink = 0
        body_flags: list[str] = []
        selection_safe = True
        unruled = False
        all_tables: list[Block] = []
        found_flags: list[str] = []
        pieces: list[tuple[str | None, Part, PageLines | None]] = []
        for half, atoms, region_tables in parts:
            # Running text in columns is cut at its gutters first, whatever the heights of its lines.
            usable, crossed = usable_tables(region_tables, atoms)
            cut = column_parts(atoms, usable, rules[0], doc._rtl)
            if cut and crossed and "table_rejected_crosses_text" not in found_flags:
                found_flags.append("table_rejected_crosses_text")
            pieces += [(half, part, None) for part in cut] if cut else [(half, Part(atoms, region_tables), built if half is None else None)]
        for half, part, lines_built in pieces:
            first = len(doc.blocks)
            region = _read_region(doc, index, part.atoms, part.tables, lines_built, repairs_on, height)
            if part.column:
                region["selection_safe"] = False
                if COLUMN_MAJOR not in body_flags:
                    body_flags.append(COLUMN_MAJOR)
            if half is not None:
                for block in doc.blocks[first:]:
                    block.half = half
            in_tables += region["in_tables"]
            in_lines += region["in_lines"]
            line_ink += region["line_ink"]
            body_flags += [f for f in region["flags"] if f not in body_flags]
            selection_safe = selection_safe and region["selection_safe"]
            unruled = unruled or region["unruled"]
            all_tables += region["tables"]
            if region["rejected"] and "table_rejected_crosses_text" not in found_flags:
                found_flags.append("table_rejected_crosses_text")
        return in_tables, in_lines, line_ink, body_flags, selection_safe, unruled, all_tables, found_flags

    in_tables, in_lines, line_ink, body_flags, selection_safe, unruled, all_tables, found_flags = read_parts()
    # A page with a text layer keeps the rules' order: the order network joined two columns line by line on such
    # pages. It orders pages read by OCR only.
    table_flags += [f for f in found_flags if f not in table_flags]
    t_blocks = all_tables
    short_tables = sum("table_short_number_rows" in block.flags for block in t_blocks)
    if short_tables:
        table_flags.append("table_short_number_rows")
        signals["table_short_number_rows"] = short_tables
    read = in_lines + in_tables
    if rotated_blocks:
        # Rotated text (a vertical margin note) follows the page's body, read in its own frame.
        doc.blocks.extend(rotated_blocks)
        read += rotated_read
        flags = flags + ["rotated_text_read"]
    # Silent loss check: every layer character ends up in a cell or in a line, never in neither.
    ink = sum(1 for a in text.atoms if not a.is_space)
    placed_ink = in_tables + line_ink
    if placed_ink != ink:
        flags = flags + ["coverage_mismatch"]
    # Image regions are accounted on every class read through the text layer (T1, T2, T6). When
    # images cover a T6 share of the page, whatever the class (a T2 page can too), they go to
    # region OCR; otherwise they are logos and icons, counted in coverage.
    ocr_wanted = stats.image_coverage >= FIGURE_IMAGE
    regions = _ocr_regions(doc, index, page, width, height, stats.image_boxes, text.drawn_boxes, ocr_wanted,
                           layer_is_ocr="text_layer_is_ocr" in flags, digests=stats.image_digests)
    if regions.pop("layer_scan_short_for_ink", 0):
        flags = flags + ["ocr_short_for_ink"]
    if regions.get("redaction_boxes"):
        flags = flags + ["redaction_box"]
    headings = outlined_headings(page, layer, built.lines) if stats.paths and not time_up(doc) else []
    if headings:
        flags.append("pdf_outlined_heading_unread")
        regions["outlined_headings_unread"] = len(headings)
        for box in headings:
            doc.unread.append(Unread(scope="line", reason="pdf_outlined_heading_unread", page=index, bbox=box,
                                     detail="Possible heading drawn as vector outlines"))
    for block in t_blocks:
        for r, row in enumerate(block.cells, 1):
            for c, cell in enumerate(row, 1):
                if "layer_empty_with_ink" in cell.flags:
                    doc.unread.append(Unread(scope="block", reason="table_cell_ink_unread", page=index, bbox=list(cell.bbox or block.bbox),
                                             detail=f"row {r}, cell {c}: ink the text layer has no text for"))
    if code_lines:
        restored = _read_code_lines(doc, index, page, code_lines, regions)
        read += restored
        selection_safe = False
    incomplete = (text.unmapped or headings or regions["image_regions_unread"]
                  or regions.get("image_regions_partial") or read < text.chars_total)
    status = "partial" if incomplete else "read"
    route = "text_layer+ocr_regions" if regions["image_regions_ocr"] or regions.get("font_lines_ocr") else "text_layer"
    doc.pages.append(
        Page(
            index,
            width,
            height,
            page_class,
            route,
            signals,
            {
                "chars_total": text.chars_total,
                "chars_read": read,
                "chars_in_tables": in_tables,
                "chars_in_lines": in_lines,
                **regions,
                "status": status,
                "selection_safe": bool(selection_safe and not incomplete and not (
                    regions["image_regions_ocr"] or regions.get("chars_repeated_image")
                )),
            },
            flags + body_flags + table_flags + (["ruled_tables"] if t_blocks else []) + (["unruled_tables"] if unruled else [])
            + (["image_region_tables"] if regions.get("image_region_tables") else []),
        )
    )


def _read_code_lines(doc: Document, index: int, page, lines, counts: dict) -> int:
    """Use the layer check's single-line crops. Keep failed lines located and out of the text."""
    engine = engine_for(doc)
    image = None
    restored = 0
    for line in lines:
        reason = "unreadable font codes"
        if engine is None:
            reason += ": " + unavailable_reason(doc)
        elif time_up(doc):
            reason += ": document time limit reached"
        else:
            if image is None:
                image, scale = _render(page, frame_of(page))
            try:
                result = next(_layer_readings(engine, image, scale, [line]))
            except OcrUnavailable as exc:
                reason += ": " + str(exc)
            else:
                if (len(result.lines) == 1 and (result.mean_confidence or 0) >= REGION_MIN_CONFIDENCE
                        and any(c.isalnum() for c in result.lines[0].text)):
                    mark = len(doc.blocks)
                    offset = tuple(v / scale for v in _layer_crop(line.bbox, scale)[:2])
                    counts["chars_ocr"] += _ocr_blocks(doc, index, engine, result, scale, offset=offset,
                                                       flags=("from_font_code_line", "reading_order_region_appended"))
                    doc.blocks[mark].ocr["psm"] = 7
                    _place_region(doc, index, mark, line.bbox)
                    counts["font_lines_ocr"] = counts.get("font_lines_ocr", 0) + 1
                    restored += sum(not a.is_space for a in line.atoms)
                    continue
                reason += ": no reliable OCR line"
        doc.unread.append(Unread(scope="line", reason="font_code_line_unread", page=index, bbox=line.bbox, detail=reason))
    return restored


def _table_proposals(doc: Document, index: int, tables, width: float, height: float, sideways: bool, ink=None):
    """Native ruled grids plus non-overlapping TableFormer proposals, and the page flags that say so."""
    if sideways:
        return tables, ["table_proposals_skipped_sideways"]
    try:
        proposals = doc._table_proposer.page_tables(doc._pdf_body, index, width, height)
    except Exception as exc:  # the optional proposer failing never stops the reading
        if "table_proposer_failed" not in doc.flags:
            doc.flags.append("table_proposer_failed")
        doc.unread.append(Unread(scope="page", reason="table_proposer_failed", page=index, detail=str(exc)[:200]))
        return tables, ["table_proposer_failed"]
    merged = merge_proposals(tables, proposals, ink)
    return merged, (["tableformer_tables"] if len(merged) > len(tables) else [])


def _ocr_table_proposals(doc: Document, index: int, image, scale: float, grids, camera_jpeg: bool):
    """Learned grids that do not overlap native grids, and the page flags.

    Docling sees the page image exactly as heocr reads it (after any straightening), wrapped in a one-page PDF of
    the same size in points, so the proposals' boxes meet the image. A camera photo is skipped: its warped rows do
    not fit an upright grid, and the phone geometry path reads it.
    """
    settings = doc._ocr_settings or {}
    if camera_jpeg or settings.get("phone_geometry"):
        return [], ["table_proposals_skipped_camera"]
    if time_up(doc):
        return [], []
    import io

    gray = image.convert("L")
    body = io.BytesIO()
    gray.save(body, "PDF", resolution=scale * 72)
    try:
        proposals = doc._table_proposer.page_tables(body.getvalue(), 0, image.width / scale, image.height / scale)
    except Exception as exc:  # the optional proposer failing never stops the reading
        if "table_proposer_failed" not in doc.flags:
            doc.flags.append("table_proposer_failed")
        doc.unread.append(Unread(scope="page", reason="table_proposer_failed", page=index, detail=str(exc)[:200]))
        return [], ["table_proposer_failed"]
    merged = merge_proposals(grids, proposals, spans=lambda box: image_spans(gray, scale, box, INK_LEVEL))
    learned = merged[len(grids):]
    return learned, (["tableformer_tables"] if learned else [])


def _read_region(doc: Document, index: int, atoms: list[Atom], tables, built: PageLines | None, repairs_on: bool,
                 page_height: float | None = None) -> dict:
    """Read one region of a text-layer page (the page, or one half of a spread): ruled tables,
    side-by-side rows, then lines. Blocks are appended in reading order, tables by their top edge."""
    t_blocks, body_atoms, in_tables, rejected, grids = table_blocks(index, atoms, tables, doc._rtl, repairs_on)
    if built is None or t_blocks:
        built = build_lines(body_atoms, default_rtl=doc._rtl)
    # Side-by-side rows: rows of a ruled table, unruled tables, column flows (D3c).
    if t_blocks or built.has_columns or compact_table_hint(built.lines):
        segments, t_blocks, moved = arrange(body_atoms, doc._rtl, index, list(zip(t_blocks, grids)), repairs_on,
                                            page_height=page_height)
        in_tables += moved
    else:
        segments = [Segment("lines", body_atoms)]
    first = len(doc.blocks)
    in_lines = 0
    line_ink = 0
    body_flags: list[str] = []
    selection_safe = True
    unruled = False
    for segment in segments:
        if segment.kind == "table":
            _log_cell_repairs(doc, segment.block)
            doc.blocks.append(segment.block)
            in_tables += segment.chars
            unruled = True
            # An unruled table is inferred from geometry alone: its cells' order is our reading,
            # not one the page shows, so the page cannot be called selection-safe.
            selection_safe = False
            continue
        parts = segment.bands if segment.kind in ("flow", "rows") else [segment.atoms]
        for part in parts:
            lines_built = built if len(segments) == 1 and segment.kind == "lines" and not t_blocks else build_lines(part, default_rtl=doc._rtl)
            if segment.kind == "rows":
                lines_built.flags = [f for f in lines_built.flags if f != UNRESOLVED] + ["reading_order_row_major_unverified"]
            in_lines += read_t1(doc, index, lines_built)
            line_ink += sum(1 for a in part if not a.is_space)
            body_flags += [f for f in lines_built.flags if f not in body_flags]
            selection_safe = selection_safe and lines_built.selection_safe and segment.kind == "lines"
        if segment.kind == "flow" and "reading_order_column_major_unverified" not in body_flags:
            body_flags.append("reading_order_column_major_unverified")
    for table in t_blocks:
        _log_cell_repairs(doc, table)
        tidy(table)  # D3g: learned proposals only, after arrange has extended them; ruled grids are never reshaped
        desnake(table)  # D3g: side-by-side blocks become one logical table, ruled or not
    _place_tables(doc, first, t_blocks)
    return {
        "in_tables": in_tables,
        "in_lines": in_lines,
        "line_ink": line_ink,
        "flags": body_flags,
        "selection_safe": selection_safe,
        "unruled": unruled,
        "tables": t_blocks,
        "rejected": rejected,
    }


SPREAD_MIDDLE = 0.05  # the gutter reaches within this share of the width from the page's middle (the fold)
SPREAD_GUTTER_PT = 12.0  # and it is at least this wide, with no character crossing it


def _spread_halves(width: float, atoms: list[Atom], tables, rtl: bool):
    """(gutter, [(half, atoms, tables)] in reading order) for a page that is two pages side by
    side, or None without the evidence: a clean vertical gutter near the middle, text on both
    sides, and no table across it."""
    ink = sorted((a.x0, a.x1) for a in atoms if not a.is_space)
    if not ink:
        return None
    gaps = []
    reach = ink[0][1]
    for x0, x1 in ink[1:]:
        if x0 - reach >= SPREAD_GUTTER_PT:
            gaps.append((reach, x0))
        reach = max(reach, x1)
    middle = width / 2
    tolerance = SPREAD_MIDDLE * width
    # The gutter holds the fold: it reaches within the tolerance of the page's middle.
    near = [g for g in gaps if g[0] <= middle + tolerance and g[1] >= middle - tolerance]
    if not near:
        return None
    gutter = min(near, key=lambda g: max(0.0, g[0] - middle, middle - g[1]))
    cut = min(max(middle, gutter[0]), gutter[1])
    if any(t.bbox[0] < cut < t.bbox[2] for t in tables):
        return None
    left = [a for a in atoms if a.cx < cut]
    right = [a for a in atoms if a.cx >= cut]
    if not any(not a.is_space for a in left) or not any(not a.is_space for a in right):
        return None
    halves = {
        "left": (left, [t for t in tables if (t.bbox[0] + t.bbox[2]) / 2 < cut]),
        "right": (right, [t for t in tables if (t.bbox[0] + t.bbox[2]) / 2 >= cut]),
    }
    order = ("right", "left") if rtl else ("left", "right")
    return gutter, [(half, *halves[half]) for half in order]


def _place_tables(doc: Document, first: int, tables: list[Block], columns=(), *, bounds=lambda b: b.bbox) -> None:
    """Insert a page's table blocks among its line blocks, by their top edge. ``columns`` has for each table the column of the
    page it stands in, or None: such a table goes among the blocks of that column."""
    within = {id(table): column for table, column in zip(tables, columns) if column}
    for table in sorted(tables, key=lambda t: bounds(t)[1]):
        table_box = bounds(table)
        if id(table) in within:
            x0, x1 = within[id(table)]
            local = [i for i, b in enumerate(doc.blocks[first:], first) if b.bbox and x0 <= (b.bbox[0] + b.bbox[2]) / 2 <= x1]
            if local:
                doc.blocks.insert(next((i for i in local if bounds(doc.blocks[i])[1] > table_box[1]), local[-1] + 1), table)
                continue
        if "table_open_sides_inferred" in table.flags:
            # Put a form table with its own column, even if the preceding column runs lower.
            local = [(i, bounds(b)) for i, b in enumerate(doc.blocks[first:], first)
                     if b.bbox and _same_ocr_column(b.bbox, table.bbox)]
            if local:
                at = next((i for i, box in local if box[1] >= table_box[3]), local[-1][0] + 1)
                doc.blocks.insert(at, table)
                continue
        at = len(doc.blocks)
        for i in range(first, len(doc.blocks)):
            block = doc.blocks[i]
            if block.bbox is not None and bounds(block)[1] > table_box[1]:
                at = i
                break
        doc.blocks.insert(at, table)


def _level_ocr_tables(tables, places):
    """Table bounds in levelled image pixels, for grouping and placement."""
    if not places.slope:
        return []
    return [places.envelope(word.bbox for row in table.rows for cell in row for piece in cell for word in piece.words)
            for table in tables]


def _keep_leading_form_blocks(blocks, first, table, words, records, bounds) -> None:
    """Keep the text from both tracks of a cut form run ahead of its table."""
    at = next(i for i in range(first, len(blocks)) if blocks[i] is table)
    top = bounds(table)[1]

    def part_of_form(block):
        if not block.lines or bounds(block)[3] > top:
            return False
        for line in block.lines:
            reading = records.by_line.get(id(line))
            if reading is None or not reading.words or any(id(word) not in words for word in reading.words):
                return False
        return True

    earlier = [i for i in range(first, at) if part_of_form(blocks[i])]
    if not earlier:
        return
    late = [block for block in blocks[at + 1:] if part_of_form(block)]
    if late:
        moved = {id(block) for block in late}
        blocks[at + 1:] = [block for block in blocks[at + 1:] if id(block) not in moved]
        blocks[earlier[-1] + 1:earlier[-1] + 1] = late


def _place_ocr_row_tables(doc, first, blocks, tables, scale, points, level_tables, records=None):
    columns = [table.column and tuple(v / scale for v in table.column) for table in tables]
    # The source envelope can start on either side of a tilted table. Level
    # the ink boxes before taking the envelope, so sparse edge rows keep their
    # place relative to nearby text. Leave the source boxes in the record.
    level = {}
    if points.slope:
        level = {id(block): points.envelope(line.bbox for line in block.lines) if block.lines else points.box(block.bbox)
                 for block in doc.blocks[first:] if block.bbox is not None}
        for block, box in zip(blocks, level_tables, strict=True):
            level[id(block)] = [v / scale for v in box]

    def bounds(block):
        return level.get(id(block), block.bbox)

    _place_tables(doc, first, blocks, columns, bounds=bounds)
    if records is not None:
        for table, block in zip(tables, blocks, strict=True):
            if table.leading_form_words:
                _keep_leading_form_blocks(doc.blocks, first, block, table.leading_form_words, records, bounds)


def _render(page, frame=None) -> tuple[object, float]:
    """The page as a PIL image at RENDER_DPI, or lower when that would pass MAX_RENDER_PIXELS.

    Returns the image and the scale used (pixels per point). A huge or hostile page size
    cannot allocate billions of pixels.

    The page is rendered as displayed (``/Rotate`` applied), the frame its layer is read in.
    With ``frame`` for a page whose layer is sideways on screen (``Frame.sideways``), it is
    rendered unrotated, in the user frame its layer is read in, so layer boxes still meet it.
    """
    scale = _render_scale(page, RENDER_DPI / 72)
    rotation = (360 - frame.page_rotate) % 360 if frame is not None and frame.sideways else 0
    if rotation:
        return page.render(scale=scale, rotation=rotation).to_pil(), scale
    return page.render(scale=scale).to_pil(), scale


NUMBER_WORD_PSM = 8  # one word
NUMBER_WORD_PAD = 4  # pixels around a word's box
NUMBER_WORD_REACH = 3.0  # word heights the crop may reach into the blank beside a word
NUMBER_WORD_MIN_CONFIDENCE = 30.0
_NUMBER_WORD = re.compile(r"^[\d.,:/%₪()\-–'\"]*\d[\d.,:/%₪()\-–'\"]*$")
_HEBREW_LETTER = re.compile(r"[\u05d0-\u05ea]")


_LABEL_ONE_LEVEL = re.compile(r"^\d{1,2}\.?$")
_LABEL_DEEPER = re.compile(r"^\d{1,2}(\.\d{1,2})+\.?$")
# A deeper label read below NUMBER_WORD_MIN_CONFIDENCE is used only when it fits its neighbours' numbering.
LABEL_SEQUENCE_GUARD = True


def _words_box(words) -> list[float]:
    return [min(w.bbox[0] for w in words), min(w.bbox[1] for w in words), max(w.bbox[2] for w in words), max(w.bbox[3] for w in words)]


def _number_crop(image, bbox) -> tuple[int, int, int, int] | None:
    x0, y0, x1, y1 = bbox
    crop = (max(0, int(x0) - NUMBER_WORD_PAD), max(0, int(y0) - NUMBER_WORD_PAD),
            min(image.size[0], int(x1) + NUMBER_WORD_PAD), min(image.size[1], int(y1) + NUMBER_WORD_PAD))
    return crop if crop[2] > crop[0] and crop[3] > crop[1] else None


def _number_reading(numbers, image, bbox, dpi: int, min_confidence: float = NUMBER_WORD_MIN_CONFIDENCE,
                    *, batch_results: dict | None = None) -> tuple[str, float] | None:
    """Return one number-shaped word above the specified confidence floor."""
    crop = _number_crop(image, bbox)
    if crop is None:
        return None
    second = batch_results.get(crop) if batch_results is not None else None
    if second is None:
        second = numbers.recognize(image.crop(crop), dpi=dpi, psm=NUMBER_WORD_PSM)
    words = [w for l in second.lines for w in l.words]
    if len(words) != 1 or words[0].confidence < min_confidence or not _NUMBER_WORD.match(words[0].text):
        return None
    return words[0].text, words[0].confidence


NUMBER_SEGMENT_MIN_CONFIDENCE = 50.0
_SEGMENT_WORD = re.compile(r"^[^\u05d0-\u05ea₪A-Za-z]+$")  # no Hebrew or Latin letter, no ₪: digits, punctuation, stray marks
_SEGMENT_DATE = re.compile(r"^\d{1,2}[./]\d{1,2}[./](?:\d{2}|\d{4})$")
SEGMENT_MAX_LETTERS = 2  # a word with a digit and at most this many Hebrew letters is a misread number piece ("0ך", "2ךד")


def _segment_piece(text: str) -> bool:
    """Whether an OCR word can be part of a number segment: digits, punctuation and marks; a ₪ alone
    (heb reads part of a date as one: "05.2024. ₪"); or a digit with at most SEGMENT_MAX_LETTERS Hebrew
    letters, one of them a final form, a misread number ("0ך", "2ךד"). "2ב" and "ו-3" are real and
    never are; nor are words of letters only ("של" in "בהיקף של 1,620")."""
    if re.search(r"[A-Za-z]", text):
        return False
    if _SEGMENT_WORD.match(text) or text.strip("()") == "₪":
        return True
    letters = _HEBREW_LETTER.findall(text)
    # A final form beside digits is no Hebrew: "2ב" (a sub-section) and "ו-3" are real, "0ך" is not.
    return (len(letters) <= SEGMENT_MAX_LETTERS and any(ch in "ךםןףץ" for ch in letters)
            and any(ch.isdigit() for ch in text) and "₪" not in text)
_SEGMENT_TOKEN = re.compile(r"^(?:\d{1,2}[./]\d{1,2}[./](?:\d{2}|\d{4})|\d{1,3}(?:,\d{3})+(?:\.\d{1,2})?%?|\d+(?:\.\d{1,2})?%?)$")


def _reread_number_segments(numbers, image, line, dpi: int) -> tuple[int, int, set]:
    """A line's number segments read again by the number model as one line (``--psm 7``). A segment
    is a stretch of consecutive number pieces (``_segment_piece``: digits, number punctuation, stray
    marks, a lone ₪, a digit misread with a final-form letter), holding a digit: the numeric cells at a table row's end, or an amount in a sentence. heb
    breaks dates there into word-sized pieces and marks ("01.12.2022" as "2022 >"), which neither a
    word nor a run read alone can restore. Each of heb's words goes to the number model's token over
    it; a token replaces the words it covers only when it is a whole number shape (a date, a grouped
    amount, a plain number, optionally with %), its confidence is at least
    ``NUMBER_SEGMENT_MIN_CONFIDENCE`` and it keeps their digits. Other words stay as heb read them.
    Tokens stay separate words, so numbers in neighbouring columns are never joined.
    Returns (segments read, segments replaced, ids of the words replaced)."""
    segments, current = [], []
    for word in line.words:
        if _segment_piece(word.text) and not mark_shapes.is_sign(word):
            current.append(word)
        else:
            if current:
                segments.append(current)
            current = []
    if current:
        segments.append(current)
    # One word is left to its own second reading (labels, amounts).
    segments = [(segment, crop) for segment in segments
                if len(segment) >= 2 and any(ch.isdigit() for w in segment for ch in w.text)
                and (crop := _number_crop(image, _words_box(segment))) is not None]
    if isinstance(numbers, Asking):
        numbers.all_of([image.crop(crop) for _, crop in segments], dpi, 7)
    read = replaced = 0
    done: set = set()
    for segment, crop in segments:
        result = numbers.recognize(image.crop(crop), dpi=dpi, psm=7)
        read += 1
        tokens = [w for l in result.lines for w in l.words if w.text.strip("|")]
        for t in tokens:  # into the line image's coordinates
            t.bbox = [t.bbox[0] + crop[0], t.bbox[1] + crop[1], t.bbox[2] + crop[0], t.bbox[3] + crop[1]]
        # Each of heb's words goes to the token over it (most overlap across); a token that is a whole
        # number shape, confident, and keeps the digits of the words it covers replaces them. A token
        # that is not (a mark, a misread digit at low confidence) leaves its words as heb read them.
        cover: dict[int, list] = {}
        for w in segment:
            best = max(tokens, key=lambda t: min(w.bbox[2], t.bbox[2]) - max(w.bbox[0], t.bbox[0]), default=None)
            if best is not None and min(w.bbox[2], best.bbox[2]) - max(w.bbox[0], best.bbox[0]) > 0:
                cover.setdefault(id(best), []).append(w)
        changes = []
        for t in tokens:
            covered = cover.get(id(t), [])
            if not covered or not _SEGMENT_TOKEN.match(t.text) or t.confidence < NUMBER_SEGMENT_MIN_CONFIDENCE:
                continue
            if sum(ch.isdigit() for ch in t.text) < sum(ch.isdigit() for w in covered for ch in w.text):
                continue
            if any("₪" in w.text for w in covered) and not _SEGMENT_DATE.match(t.text):
                continue  # only a date may take a ₪'s place: an amount keeps its currency
            if [w.text for w in covered] == [t.text]:
                done.update(id(w) for w in covered)
                continue
            t.text = mark_shapes.keep(covered, t.text)
            if [w.text for w in covered] != [t.text]:
                changes.append((t, covered))
        if not changes:
            continue
        first = " ".join(w.text for w in segment)
        for t, covered in changes:
            at = next((i for i, w in enumerate(line.words) if w is covered[0]), None)
            if at is None:
                continue
            new_word = type(covered[0])(t.text, t.bbox, t.confidence, marks_shown=any(w.marks_shown for w in covered))
            line.words[:] = [w for w in line.words if not any(w is c for c in covered)]
            line.words.insert(at, new_word)
            done.add(id(new_word))
        line.number_readings.append({"first": first, "second": " ".join(t.text for t, _ in changes),
                                     "first_confidence": min(w.confidence for w in segment),
                                     "second_confidence": round(sum(t.confidence for t, _ in changes) / len(changes), 2),
                                     "model": numbers.lang, "wider": False, "segment": len(segment),
                                     "replaced": [[" ".join(w.text for w in covered), t.text] for t, covered in changes]})
        line.numbers_replaced += 1
        replaced += 1
    if replaced:
        line.text = " ".join(w.text for w in line.words)
    return read, replaced, done


def _rtl_order(words) -> bool:
    """Whether a line's words run right to left (heb's reading order): each starts left of the one before."""
    xs = [w.bbox[0] for w in words]
    return len(xs) > 1 and sum(b < a for a, b in zip(xs, xs[1:])) >= sum(b > a for a, b in zip(xs, xs[1:]))


NUMBER_RUN_GAP = 0.6  # line heights: two pieces of one number are closer than this, and than the line's median word gap
# What a joined run must read as: a whole date, or a grouped amount (optional decimals or %).
_RUN_READING = re.compile(r"^(?:\d{1,2}[./]\d{1,2}[./](?:\d{2}|\d{4})|\d{1,3}(?:,\d{3})+(?:\.\d{1,2})?%?)$")
_RUN_PIECE = re.compile(r"^[\d.,:/%()\-–'\"*!?<>|]+$")  # digits, number punctuation, or OCR's stray marks: no letter, no ₪


def _reread_number_runs(numbers, image, line, dpi: int, skip: set = frozenset()) -> tuple[int, int, set]:
    """Runs of adjacent number-like words in one OCR line, read again as one crop. heb splits a date
    or an amount into pieces ("25.10.2022" as "2022 25.", "385,000" as "385 ,000"), and each piece read
    alone by the number model cannot restore it. A run of two or more words of digits and number
    punctuation only (stray marks between them included; no letter, no ₪, which heb reads and the
    number model cannot), starting and ending with a digit, each less than
    ``NUMBER_RUN_GAP`` line heights from the next, is read by the number model over their joined box,
    and replaced by that reading when it is one number-shaped word that keeps every digit of the run.
    Returns (runs read, runs replaced, ids of the words read)."""
    words = line.words

    def gap_between(a, b) -> float:
        return max(b.bbox[0] - a.bbox[2], a.bbox[0] - b.bbox[2])

    gaps = sorted(gap_between(a, b) for a, b in zip(words, words[1:]))
    median_gap = gaps[len(gaps) // 2] if gaps else 0.0
    runs, current = [], []
    for word in words:
        fits = bool(_RUN_PIECE.match(word.text)) and id(word) not in skip and not mark_shapes.is_sign(word)
        if fits and current:
            prev = current[-1]
            height = max(word.bbox[3] - word.bbox[1], prev.bbox[3] - prev.bbox[1], 1.0)
            # Closer than a normal word space: two numbers in neighbouring columns of an unruled table
            # stand a column gap apart, and are never joined.
            if gap_between(prev, word) > min(NUMBER_RUN_GAP * height, median_gap):
                runs.append(current)
                current = []
        if fits:
            current.append(word)
        else:
            if current:
                runs.append(current)
            current = []
    if current:
        runs.append(current)
    for i, run in enumerate(runs):
        # A run starts and ends with a piece that holds a digit: stray marks are taken in only between pieces.
        while run and not any(ch.isdigit() for ch in run[0].text):
            run = run[1:]
        while run and not any(ch.isdigit() for ch in run[-1].text):
            run = run[:-1]
        runs[i] = run
    runs = [run for run in runs if len(run) >= 2]
    if isinstance(numbers, Asking):
        crops = [_number_crop(image, _words_box(run)) for run in runs]
        numbers.all_of([image.crop(crop) for crop in crops if crop is not None], dpi, NUMBER_WORD_PSM)
    read = replaced = 0
    done: set = set()
    for run in runs:
        box = _words_box(run)
        found = _number_reading(numbers, image, box, dpi)
        read += 1
        if found is None:
            continue  # the run's words are read one by one instead
        reading, confidence = found
        if not _RUN_READING.match(reading):
            continue  # only a whole date or a grouped amount replaces pieces
        if sum(ch.isdigit() for ch in reading) < sum(ch.isdigit() for w in run for ch in w.text):
            continue  # a reading that drops digits is no repair
        done.update(id(w) for w in run)
        first = " ".join(w.text for w in run)
        line.number_readings.append({"first": first, "second": reading, "first_confidence": min(w.confidence for w in run),
                                     "second_confidence": confidence, "model": numbers.lang, "wider": False, "run": len(run)})
        keep = run[0]
        keep.text, keep.bbox, keep.confidence = reading, box, confidence
        line.words[:] = [w for w in line.words if w is keep or not any(w is r for r in run)]
        line.numbers_replaced += 1
        replaced += 1
    if replaced:
        line.text = " ".join(w.text for w in line.words)
    return read, replaced, done


def _is_number_word_candidate(word) -> bool:
    return any(ch.isdigit() for ch in word.text) and not _HEBREW_LETTER.search(word.text)


def _batch_number_words(numbers, image, result, dpi: int) -> dict[tuple[int, int, int, int], OcrResult]:
    # Corrections can change word boxes. Only reuse readings for identical padded crops.
    crops = dict.fromkeys(
        crop
        for line in result.lines
        for word in line.words
        if _is_number_word_candidate(word) and (crop := _number_crop(image, word.bbox)) is not None
    )
    pending = list(crops)
    readings = {}
    for offset in range(0, len(pending), 64):
        group = pending[offset:offset + 64]
        if len(group) < 2:
            break
        try:
            batch = numbers.recognize_batch((image.crop(crop) for crop in group), dpi, psm=NUMBER_WORD_PSM)
            if len(batch) != len(group):
                break
        except (OcrUnavailable, OSError, ValueError):
            # Preserve serial retries and their normal failure accounting.
            break
        readings.update(zip(group, batch, strict=True))
    return readings


# A timed page can share OCR processes for small groups of crops. Keep the
# serial path near the deadline, where optional probes must be interruptible.
BATCH_RESERVE_SECONDS = 30
MIN_NUMBER_CANDIDATES = 4  # on prose, avoid a trial copy for a stray page number or date
MAX_TRIAL_WORDS = 512  # the trial copies all words, even those without digits


def _small_grid_batch(grids) -> bool:
    """Count the actual cells, including spans and irregular rows, across all grids."""
    return bool(grids) and sum(len(row) for g in grids for row in g.rows) <= AHEAD_BATCH


def _timed_number_batch(doc, grids, result) -> bool:
    """Keep the existing small-form path and bound the extra work for prose."""
    words = sum(len(line.words) for line in result.lines)
    if words <= AHEAD_BATCH and _small_grid_batch(grids):
        return time_left(doc) >= BATCH_RESERVE_SECONDS
    if not MIN_NUMBER_CANDIDATES <= words <= MAX_TRIAL_WORDS:
        return False
    candidates = sum(_is_number_word_candidate(w) for line in result.lines for w in line.words)
    return MIN_NUMBER_CANDIDATES <= candidates <= AHEAD_BATCH and time_left(doc) >= BATCH_RESERVE_SECONDS


def _number_words_ahead(numbers, image, result, dpi: int) -> None:
    """Read ahead the crops ``_reread_number_words`` will ask for, so that a page's crops share a few processes. It is
    found by running it on copies of the lines, so its rules are written once, there."""
    read_wanted(numbers, lambda asking: _reread_number_words(asking, image, copy.deepcopy(result), dpi))


def _reread_number_words(numbers, image, result, dpi: int, *, batch: bool = False, protect_short: bool = False) -> tuple[int, int]:
    """A second reading of the words of an OCR result that hold digits and no Hebrew letter, each on
    its own crop, by the number model (``eng``): stock ``heb`` misreads digits, drops the levels of a
    label ("1.1." as "1.") and splits amounts. A word is replaced when the second reading is itself
    number-shaped (digits and number punctuation only) with confidence at least
    ``NUMBER_WORD_MIN_CONFIDENCE``. Words with Hebrew letters ("2ב", "ו-3") keep their first reading.
    ``result``'s lines are updated in place. Returns (words read again, words replaced)."""
    reread = replaced = 0
    pending: dict[int, tuple[str, float]] = {}
    batch_results = _batch_number_words(numbers, image, result, dpi) if batch else None
    for line in result.lines:
        changed = False
        try:
            segs_read, segs_replaced, seg_done = _reread_number_segments(numbers, image, line, dpi)
            runs_read, runs_replaced, done = _reread_number_runs(numbers, image, line, dpi, skip=seg_done)
            done |= seg_done
            runs_read += segs_read
            runs_replaced += segs_replaced
        except OcrUnavailable:
            return reread, replaced
        except ReadLater:
            continue
        reread += runs_read
        replaced += runs_replaced
        changed = runs_replaced > 0
        for word in line.words:
            if id(word) in done or not _is_number_word_candidate(word):
                continue
            wider = levels = False
            at_start = word is max(line.words, key=lambda w: w.bbox[2])
            # "4." or "1.2." (a label with its stop, not a bare "4"): heb may keep only the last levels.
            label = at_start and bool(_LABEL_ONE_LEVEL.match(word.text) or _LABEL_DEEPER.match(word.text)) and word.text.endswith(".")
            try:
                found = _number_reading(numbers, image, word.bbox, dpi,
                                        min_confidence=0.0 if label else NUMBER_WORD_MIN_CONFIDENCE,
                                        batch_results=batch_results)
                reread += 1
                reading, confidence = found if found is not None else (None, None)
                if reading is not None and confidence < NUMBER_WORD_MIN_CONFIDENCE:
                    # heb cuts a deeper label at a line's (RTL) start to its last levels ("2.2.4." as "4.",
                    # "11.1.2." as "1.2."); the number model reads it whole, often with a low confidence on such
                    # short crops. Below the floor its reading is kept only when it is a deeper label ending
                    # with all of heb's levels.
                    levels = bool(_LABEL_DEEPER.match(reading)) and reading.rstrip(".").endswith("." + word.text.rstrip("."))
                    if not levels:
                        reading = confidence = None
                    elif LABEL_SEQUENCE_GUARD:
                        pending[id(word)] = (reading, confidence)
                        continue  # decided with its neighbours, once the page's lines are read
                if reading is not None and _LABEL_ONE_LEVEL.match(reading) and at_start:
                    # A one-level label at a line's (RTL) start: heb's box often covers only the part of a
                    # deeper label it read ("1." of "1.1.1."). One more reading reaches into the blank
                    # beside it, up to the next word, and is used only when it is a deeper label.
                    reach = NUMBER_WORD_REACH * (word.bbox[3] - word.bbox[1])
                    left = max((w.bbox[2] for w in line.words if w is not word and w.bbox[2] <= word.bbox[0]), default=word.bbox[0] - reach)
                    wide = [max(word.bbox[0] - reach, left + NUMBER_WORD_PAD), word.bbox[1], word.bbox[2] + reach, word.bbox[3]]
                    deeper = _number_reading(numbers, image, wide, dpi)
                    # heb keeps a label's last level ("1." of "3.2.1."): the deeper reading must end with it.
                    if deeper is not None and _LABEL_DEEPER.match(deeper[0]) and deeper[0].rstrip(".").endswith(reading.rstrip(".")):
                        reading, confidence = deeper
                        wider = True
                if label and LABEL_CROPS and _LABEL_ONE_LEVEL.match(word.text) and (reading is None or not _LABEL_DEEPER.match(reading)) and id(word) not in pending:
                    # heb's box over a cut label often reads as noise to the number model too ("iWeeg" for
                    # ".1.1.1"). A few more crops (contrast stretched, and reaching left into the label's
                    # dropped levels) usually hold it: the deeper label most of them read, ending with heb's
                    # level, is decided by its neighbours like any low-confidence one.
                    found = _label_from_crops(numbers, image, word, dpi)
                    if found is not None:
                        pending[id(word)] = (found[0], found[1], False, True)
                        continue
            except OcrUnavailable:
                return reread, replaced
            except ReadLater:
                continue
            if reading is None:
                continue
            if word.text[-1] in ".:" and reading[-1].isdigit():
                reading += word.text[-1]  # eng drops a label's closing stop more often than heb invents one
            reading = mark_shapes.keep([word], reading)
            if (protect_short and word.confidence >= 55 and ocrretryfigures.SHORT.fullmatch(word.text)
                    and ocrretryfigures.SHORT.fullmatch(reading) and len(reading) < len(word.text)
                    and (word.text.startswith(reading) or word.text.endswith(reading))):
                continue  # a tighter crop can lose the first or last digit
            if reading != word.text:
                # Every replacement is logged with both readings (decision 0002), as a cell's are: a
                # reviewer can audit it, a consumer can revert it.
                line.number_readings.append({"first": word.text, "second": reading, "first_confidence": word.confidence,
                                             "second_confidence": confidence, "model": numbers.lang, "wider": wider,
                                             **({"label_levels": True} if levels else {})})
                word.text = reading
                line.numbers_replaced += 1
                replaced += 1
                changed = True
        if changed:
            line.text = " ".join(w.text for w in line.words)
    if pending:
        replaced += _label_sequence(result.lines, pending, numbers.lang)
    return reread, replaced


LABEL_CROPS = True  # a cut label heb's box reads as noise is read again on a few more crops
# A crop candidate vouched for only by another candidate (LABEL_CHAIN) needs most crops to agree on it:
# a reading that only one or two crops give is too often wrong.
LABEL_CROPS_CHAIN_MIN_SHARE = 60.0
_LABEL_IN_READING = re.compile(r"\d{1,2}(?:\.\d{1,2})+")


def _label_from_crops(numbers, image, word, dpi: int) -> tuple[str, float] | None:
    """The deeper label most of a few crops of a cut label read, as (reading, share of crops that read
    it x 100); None when no crop reads a deeper label ending with heb's level. The crops: heb's box
    with its contrast stretched, and boxes reaching one and two line heights left (where an RTL label's
    dropped levels sit), plain and stretched. A reading may carry noise around the label ("Yo.1.1.1"):
    the label is searched in it."""
    from PIL import ImageOps

    x0, y0, x1, y1 = word.bbox
    h = y1 - y0
    level = "." + word.text.rstrip(".")
    found = []
    boxes = [((x0 - NUMBER_WORD_PAD, y0 - NUMBER_WORD_PAD, x1 + NUMBER_WORD_PAD, y1 + NUMBER_WORD_PAD), True)]
    boxes += [((x0 - k * h, y0 - 8, x1 + 8, y1 + 8), stretch) for k in (1, 2) for stretch in (False, True)]
    crops = []
    for (bx0, by0, bx1, by1), stretch in boxes:
        box = (max(0, int(bx0)), max(0, int(by0)), min(image.size[0], int(bx1)), min(image.size[1], int(by1)))
        if box[2] <= box[0] or box[3] <= box[1]:
            continue
        crop = image.crop(box).convert("L")
        crops.append(ImageOps.autocontrast(crop, cutoff=1) if stretch else crop)
    if isinstance(numbers, Asking):
        numbers.all_of(crops, dpi, 7)
    for crop in crops:
        result = numbers.recognize(crop, dpi=dpi, psm=7)
        text = "".join(w.text for line in result.lines for w in line.words if w.text.strip("|"))
        match = _LABEL_IN_READING.search(text)
        if match and ("." + match.group()).endswith(level):
            found.append(match.group() + ".")
    if not found:
        return None
    best, count = Counter(found).most_common(1)[0]
    return best, round(100.0 * count / len(boxes), 1)


def _label_levels(text: str) -> tuple[int, ...]:
    return tuple(int(x) for x in text.rstrip(".").split("."))


def _label_follows(prev: tuple[int, ...], nxt: tuple[int, ...]) -> bool:
    """Whether label ``nxt`` can follow ``prev`` in a numbered list: a deeper level of it ("2.2" then
    "2.2.4"), or the next number at one of its levels ("2.1.3" then "2.2", "2.3.5" then "3.1")."""
    k = next((i for i, (a, b) in enumerate(zip(prev, nxt)) if a != b), min(len(prev), len(nxt)))
    if k == len(prev):
        return len(nxt) > len(prev)
    return k < len(nxt) and nxt[k] == prev[k] + 1


def _label_starts_numbering(prev: tuple[int, ...], nxt: tuple[int, ...]) -> bool:
    """The strict form of ``_label_follows``, for two candidates that vouch for each other: a deeper
    label starts its numbering at 1 ("2.2" then "2.2.1"), and the next number at a level restarts the
    levels below it ("2.1.3" then "2.2" or "2.2.1", not "2.2.4")."""
    k = next((i for i, (a, b) in enumerate(zip(prev, nxt)) if a != b), min(len(prev), len(nxt)))
    if k == len(prev):
        return len(nxt) > len(prev) and all(x == 1 for x in nxt[k:])
    return k < len(nxt) and nxt[k] == prev[k] + 1 and all(x == 1 for x in nxt[k + 1 :])


LABEL_CHAIN = True  # two neighbouring candidates in strict sequence vouch for each other
LABEL_CARRY = True  # ... also through the cut labels between them, by the last levels heb kept
LABEL_CARRY_MAX = 16  # labels the numbering may allow at once on the way; more, and nothing is vouched for


def _cut_label_level(text: str) -> int | None:
    """The last level of a label at a line's start ("4." of a cut "2.2.4.", or of "2.2.4." itself), else None."""
    if not text.endswith(".") or not (_LABEL_ONE_LEVEL.match(text) or _LABEL_DEEPER.match(text)):
        return None
    return _label_levels(text)[-1]


def _label_steps(prev: tuple[int, ...], last: int) -> set[tuple[int, ...]]:
    """The labels that can follow ``prev`` in strict sequence (``_label_starts_numbering``) and end with
    level ``last``: one level deeper ("2.2" then "2.2.1"), or the next number at one of its levels
    ("1.3.2" then "1.4", "2" or "1.3.3"), possibly opening deeper levels at 1 ("2.1.3" then "2.2.1")."""
    out: set[tuple[int, ...]] = set()
    if last == 1:
        out.add(prev + (1,))
    for k, value in enumerate(prev):
        if value + 1 == last:
            out.add(prev[:k] + (last,))
        if last == 1:
            out.update(prev[:k] + (value + 1,) + (1,) * m for m in range(1, len(prev) - k))
    return out


def _label_reaches(first: tuple[int, ...], second: tuple[int, ...], lasts: list[int | None]) -> bool:
    """Whether label ``second`` follows ``first`` in strict sequence through the label lines between,
    whose last levels are ``lasts`` (lines without a label, None, are passed over). There must be at
    least one: with none, this is ``_label_starts_numbering`` between neighbours, and adds nothing."""
    if all(last is None for last in lasts):
        return False
    possible = {first}
    for last in lasts:
        if last is None:
            continue
        possible = {nxt for prev in possible for nxt in _label_steps(prev, last)}
        if not possible or len(possible) > LABEL_CARRY_MAX:
            return False
    return any(second in _label_steps(prev, second[-1]) for prev in possible)


def _label_sequence(lines, pending: dict[int, tuple[str, float]], model: str) -> int:
    """Decide the low-confidence deeper labels (``pending``: word id -> (reading, confidence)) by their
    neighbours. Lines are taken in reading order; a line's first (rightmost) word is a known label when
    it is already a deeper label. A candidate is used when it can follow the last label before it (known
    or used), or when the next known label can follow it ("23.2" between "3.1" and "3.3" cannot).
    On a page whose labels are all cut there is no known label: with ``LABEL_CHAIN``, a candidate is
    also used when the nearest label line before or after it is another candidate in strict sequence
    with it (``_label_starts_numbering``: "1.1.1" then "1.1.2", not "3.1.8" then "3.2.9"); such a use
    is logged with ``chained: true``. With ``LABEL_CARRY``, the two may also stand apart, with cut labels
    between them: stepping strictly from one through the last levels heb kept on those lines must reach
    the other ("1.4." then a cut "1." then "1.4.2."). That evidence is more than two neighbours', so it
    holds for crop candidates few crops agree on too; such a use is logged ``through_cut_labels: true``.
    Otherwise heb's reading stays, and the rejected reading is logged with ``used: false``.
    Returns the number of words replaced."""
    starts = [(line, max(line.words, key=lambda w: w.bbox[2])) for line in lines if line.words]
    known = [_label_levels(w.text) if id(w) not in pending and _LABEL_DEEPER.match(w.text) else None for _, w in starts]
    candidate = [_label_levels(pending[id(w)][0]) if id(w) in pending else None for _, w in starts]
    labelled = [i for i in range(len(starts)) if known[i] or candidate[i]]
    replaced, previous = 0, None
    for i, (line, word) in enumerate(starts):
        if id(word) not in pending:
            previous = known[i] or previous
            continue
        reading, confidence, *extra = pending[id(word)]
        from_crops = len(extra) > 1 and extra[1]
        levels = _label_levels(reading)
        following = next((k for k in known[i + 1 :] if k), None)
        used = (previous is not None and _label_follows(previous, levels)) or (following is not None and _label_follows(levels, following))
        chained = carried = False
        if not used and LABEL_CHAIN:
            at = labelled.index(i)
            before = candidate[labelled[at - 1]] if at > 0 else None
            after = candidate[labelled[at + 1]] if at + 1 < len(labelled) else None
            if not from_crops or confidence >= LABEL_CROPS_CHAIN_MIN_SHARE:
                chained = (before is not None and _label_starts_numbering(before, levels)) or (after is not None and _label_starts_numbering(levels, after))
            if not chained and LABEL_CARRY:
                # The cut labels between two candidates kept their last levels, which heb reads right:
                # stepping through them, strictly, from one candidate must reach the other.
                lasts = lambda a, b: [_cut_label_level(w.text) for _, w in starts[a + 1 : b]]
                chained = (before is not None and _label_reaches(before, levels, lasts(labelled[at - 1], i))) or (
                    after is not None and _label_reaches(levels, after, lasts(i, labelled[at + 1])))
                carried = chained
            used = chained
        if word.text[-1] in ".:" and reading[-1].isdigit():
            reading += word.text[-1]
        entry = {"first": word.text, "second": reading, "first_confidence": word.confidence, "second_confidence": confidence,
                 "model": model, "wider": False, "label_levels": True, **({"crops": True} if from_crops else {})}
        if not used:
            line.number_readings.append({**entry, "used": False})
            continue
        line.number_readings.append({**entry, **({"chained": True} if chained else {}), **({"through_cut_labels": True} if carried else {})})
        word.text = reading
        line.numbers_replaced += 1
        line.text = " ".join(w.text for w in line.words)
        replaced += 1
        previous = levels
    return replaced


PAGE_NUMBER_PASS = True  # one more reading of each OCR page by the number model, for the numbers heb cut or misread
PAGE_NUMBER_DPI = 150  # the page pass reads at this resolution: eng's page segmentation finds more numbers there than at 300
PAGE_NUMBER_MIN_OVERLAP = 0.5  # a token covers a word when it overlaps this share of the lower one's height
PAGE_NUMBER_PART_GAP = 0.5  # in text heights: parts of one number have at most a comma's place between them


# A cut label's deeper reading that the sequence guard turned down on the word's crop, and that the page
# pass reads the same, is used: two readings of different images (the word's crop at the page's dpi, the
# whole page at PAGE_NUMBER_DPI) that agree on every level are evidence of their own, where the
# neighbours cannot vouch because their labels are cut too. Agreement stands in for a neighbour that is
# missing, never for one that contradicts: a known label before it that it cannot follow, or one after
# it that cannot follow it, keeps the reading out (both readings can see the same stray ink: "2." beside
# a mark read "9.2.", after "1.2.").
LABEL_AGREEMENT = True


def _labels_agreed(lines, pending: dict, model: str) -> int:
    """Use the pending page-pass labels (word id -> (reading, confidence)) that a rejected crop reading
    of the same word agrees with; they leave ``pending``. Each use is logged with ``agreed: true``."""
    replaced = 0
    starts = [(line, max(line.words, key=lambda w: w.bbox[2])) for line in lines if line.words]
    known = [_label_levels(w.text) if id(w) not in pending and _LABEL_DEEPER.match(w.text) else None for _, w in starts]
    for i, (line, word) in enumerate(starts):
        if id(word) not in pending:
            continue
        reading, confidence = pending[id(word)][:2]
        levels = _label_levels(reading)
        previous = next((k for k in reversed(known[:i]) if k), None)
        following = next((k for k in known[i + 1 :] if k), None)
        if (previous is not None and not _label_follows(previous, levels)) or (following is not None and not _label_follows(levels, following)):
            continue  # a known neighbour contradicts it: agreement does not override the sequence
        crop = next((e for e in line.number_readings if e.get("used") is False and not e.get("page_pass")
                     and e.get("first") == word.text and e.get("second", "").rstrip(".") == reading.rstrip(".")), None)
        if crop is None:
            continue
        del pending[id(word)]
        if word.text[-1] in ".:" and reading[-1].isdigit():
            reading += word.text[-1]
        line.number_readings.append({"first": word.text, "second": reading, "first_confidence": word.confidence,
                                     "second_confidence": confidence, "model": model, "wider": False,
                                     "label_levels": True, "page_pass": True, "agreed": True})
        word.text = reading
        line.numbers_replaced += 1
        line.text = " ".join(w.text for w in line.words)
        replaced += 1
    return replaced


def _one_line_each(covers, tokens, overlap) -> dict[int, tuple[OcrLine, list[OcrWord]]]:
    """For each number of the page pass that lies over pieces of more than one line: the one line that may take it, and the
    pieces it stands for. Pieces side by side that hold no more digits than the number are its parts, and the line with the
    most other words takes them all; otherwise the line it covers best takes it for its own pieces alone. Pieces side by side
    with more than ``PAGE_NUMBER_PART_GAP`` between them are not taken for one number: each line keeps to its own."""
    def digits(words) -> int:
        return sum(ch.isdigit() for w in words for ch in w.text)

    parts = {}
    for key, token in tokens.items():
        held = [(line, cover[key]) for line, cover in covers if key in cover]
        if len(held) < 2:
            continue
        pieces = sorted((w for _, words in held for w in words), key=lambda w: w.bbox[0])
        apart = all((a.bbox[0] + a.bbox[2]) / 2 < b.bbox[0] and a.bbox[2] < (b.bbox[0] + b.bbox[2]) / 2 for a, b in zip(pieces, pieces[1:]))
        if apart and any(b.bbox[0] - a.bbox[2] > PAGE_NUMBER_PART_GAP * min(a.bbox[3] - a.bbox[1], b.bbox[3] - b.bbox[1])
                         for a, b in zip(pieces, pieces[1:])):
            continue  # numbers of neighbouring columns, or of a list
        if apart and digits(pieces) <= digits([token]):
            parts[key] = (max(held, key=lambda h: (len(h[0].words) - len(h[1]), digits(h[1])))[0], pieces)
        else:
            parts[key] = max(held, key=lambda h: sum(overlap(w, token) for w in h[1]))
    return parts


def _page_number_pass(numbers, image, result, dpi: int) -> tuple[tuple[int, int], tuple[OcrResult, tuple[int, int]]]:
    """The whole page read once more by the number model (``--psm 3`` at ``PAGE_NUMBER_DPI``), for the
    numbers no crop restored: heb cuts a label at a line's start to its last level ("1." of "2.3.1.")
    and reads a short line's digits apart, where a crop of heb's box holds only what heb saw. Its
    tokens never add text (eng finds numbers in stamps, rulings and Hebrew letters): each of heb's
    number pieces (``_segment_piece``, with a digit) goes to the token over it, and a token replaces
    the pieces it covers only on the rules of ``_reread_number_segments`` (a whole number shape,
    confidence at least ``NUMBER_SEGMENT_MIN_CONFIDENCE``, every digit kept, a ₪ only by a date), and
    two more: it adds digits only as a date or grouped amount (``_RUN_READING``), and it changes heb's
    digits only when it is surer than heb's words. A
    deeper label at a line's start replaces heb's label when it ends with heb's levels, at any
    confidence, and only through the sequence guard (``_label_sequence``). Each replacement is logged
    with ``page_pass: true``. A number heb cut into two lines side by side is put back together in one of them
    (``_one_line_each``). Returns the number counts, plus the English reading and its raster size."""
    from PIL import Image

    factor = PAGE_NUMBER_DPI / dpi
    small = image if factor >= 1 else image.resize((max(1, round(image.size[0] * factor)), max(1, round(image.size[1] * factor))), Image.LANCZOS)
    factor = small.size[0] / image.size[0]
    english = numbers.recognize(small, dpi=round(dpi * factor), psm=3)
    tokens = [OcrWord(w.text, [v / factor for v in w.bbox], w.confidence)
              for line in english.lines for w in line.words if any(ch.isdigit() for ch in w.text)]

    def overlap(w, t) -> float:
        across = min(w.bbox[2], t.bbox[2]) - max(w.bbox[0], t.bbox[0])
        down = min(w.bbox[3], t.bbox[3]) - max(w.bbox[1], t.bbox[1])
        if across <= 0 or down < PAGE_NUMBER_MIN_OVERLAP * min(w.bbox[3] - w.bbox[1], t.bbox[3] - t.bbox[1]):
            return 0.0
        return across * down

    found = replaced = 0
    pending: dict[int, tuple[str, float]] = {}
    covers = []
    by_id = {}
    for line in result.lines:
        cover: dict[int, list] = {}
        for w in line.words:
            if not (_segment_piece(w.text) and any(ch.isdigit() for ch in w.text)):
                continue
            best = max(tokens, key=lambda t: overlap(w, t), default=None)
            if best is not None and overlap(w, best) > 0:
                cover.setdefault(id(best), []).append(w)
                by_id[id(best)] = best
        covers.append((line, cover))
    parts = _one_line_each(covers, by_id, overlap)
    for line, cover in covers:
        if not line.words:
            continue
        start = max(line.words, key=lambda w: w.bbox[2])
        changes = []
        for key, covered in cover.items():
            t = by_id[key]
            found += 1
            text = t.text.strip("|")
            if [w.text for w in covered] == [text]:
                continue
            label = (covered == [start] and start.text.endswith(".") and bool(_LABEL_ONE_LEVEL.match(start.text) or _LABEL_DEEPER.match(start.text)))
            if label:
                reading = text if text.endswith(".") else text + "."
                if _LABEL_DEEPER.match(reading) and reading.rstrip(".").endswith("." + start.text.rstrip(".")):
                    if LABEL_SEQUENCE_GUARD:
                        pending[id(start)] = (reading, t.confidence)
                    else:
                        changes.append((t, reading, covered))
                continue
            if key in parts:
                if parts[key][0] is not line:
                    continue  # one number is given to one line
                covered = parts[key][1]
            if not _SEGMENT_TOKEN.match(text) or t.confidence < NUMBER_SEGMENT_MIN_CONFIDENCE:
                continue
            digits = "".join(ch for ch in text if ch.isdigit())
            first = "".join(ch for w in covered for ch in w.text if ch.isdigit())
            if len(digits) < len(first):
                continue
            if len(digits) > len(first) and not _RUN_READING.match(text):
                continue  # eng adds digits from nearby ink to a plain number ("60" as "6019"); a date or amount heb broke is restored
            if digits != first and len(digits) == len(first) and t.confidence <= min(w.confidence for w in covered):
                continue  # at 150 dpi eng confuses 3 and 5: a digit heb read surer than eng stays
            if any("₪" in w.text for w in covered) and not _SEGMENT_DATE.match(text):
                continue  # only a date may take a ₪'s place: an amount keeps its currency
            text = mark_shapes.keep(covered, text)
            if [w.text for w in covered] != [text]:
                changes.append((t, text, covered))
        for t, text, covered in changes:
            at = next((i for i, w in enumerate(line.words) if any(w is c for c in covered)), None)
            if at is None:
                continue
            line.number_readings.append({"first": " ".join(w.text for w in covered), "second": text,
                                         "first_confidence": min(w.confidence for w in covered), "second_confidence": t.confidence,
                                         "model": numbers.lang, "wider": False, "page_pass": True})
            for other, _ in covers:
                if other is not line and any(w is c for w in other.words for c in covered):
                    other.words[:] = [w for w in other.words if not any(w is c for c in covered)]
                    other.text = " ".join(w.text for w in other.words)
                    line.bbox = [*map(min, line.bbox[:2], t.bbox[:2]), *map(max, line.bbox[2:], t.bbox[2:])]
            line.words[:] = [w for w in line.words if not any(w is c for c in covered)]
            line.words.insert(at, type(covered[0])(text, list(t.bbox), t.confidence, marks_shown=any(w.marks_shown for w in covered)))
            line.numbers_replaced += 1
            replaced += 1
        if changes:
            line.text = " ".join(w.text for w in line.words)
    emptied = {id(line) for line, cover in covers if cover and not line.words}
    result.lines[:] = [line for line in result.lines if id(line) not in emptied]
    if pending and LABEL_AGREEMENT:
        replaced += _labels_agreed(result.lines, pending, numbers.lang)
    if pending:
        first = {id(line): len(line.number_readings) for line in result.lines}
        replaced += _label_sequence(result.lines, pending, numbers.lang)
        for line in result.lines:
            for entry in line.number_readings[first[id(line)]:]:
                entry["page_pass"] = True
    return (found, replaced), (english, small.size)


def _split_ocr_table_paragraphs(lines, tables, places, level_tables):
    """Start a paragraph where a full table lies between two lines in the same column."""
    bounds = [level_tables[i] if level_tables else table.bbox
              for i, table in enumerate(tables) if not table.horizontal_rules]
    if not bounds:
        return lines
    result = list(lines)
    paragraph = None
    for index, (before, line) in enumerate(pairwise(lines), 1):
        if before.paragraph != line.paragraph:
            paragraph = None
        else:
            above, below = places.box(before.bbox), places.box(line.bbox)
            if any(above[3] <= box[1] and box[3] <= below[1]
                   and _same_ocr_column(above, box) and _same_ocr_column(below, box) for box in bounds):
                paragraph = ("after-ocr-table", str(index))
        if paragraph is not None:
            result[index] = replace(line, paragraph=paragraph)
    return result


def _same_ocr_column(box, table) -> bool:
    """A paragraph and a form table share most of their narrower horizontal span."""
    overlap = min(box[2], table[2]) - max(box[0], table[0])
    return overlap >= 0.65 * min(box[2] - box[0], table[2] - table[0])


@dataclass
class _OcrLineRecords:
    by_line: dict[int, OcrLine] = field(default_factory=dict)
    attached: set[int] = field(default_factory=set)


_LateScanRows = tuple[list[tuple[Line, Line, bool]], dict[int, OcrLine]]


def _ocr_block(index, engine, lines, group, dpi, flags, attached) -> Block:
    """Project the line readings and their aggregate checks onto one output block."""
    text = "\n".join(line.text for line in lines)
    replaced = sum(line.numbers_replaced for line in group)
    latin = sum(line.latin_runs_reread for line in group)
    return Block(
        kind="text",
        text=text,
        page=index,
        bbox=[min(l.bbox[0] for l in lines), min(l.bbox[1] for l in lines), max(l.bbox[2] for l in lines), max(l.bbox[3] for l in lines)],
        source="ocr",
        tool=engine.version,
        direction="rtl",
        lines=lines,
        ocr={**block_ocr(engine, group), "dpi": dpi, **({"number_words_replaced": replaced} if replaced else {}),
             **({"latin_runs_reread": latin} if latin else {})},
        checks={"number_readings": [r for line in group for r in line.number_readings]} if replaced or any(line.number_readings for line in group) else None,
        flags=["ocr_unverified", *flags] + (["render_dpi_reduced"] if dpi < RENDER_DPI else [])
        + (["numbers_from_second_reading"] if replaced else [])
        + _readers_differ(group)
        + (["latin_from_second_reading"] if latin else [])
        + (["reading_order_ocr_margin_numbers_unverified"] if any(id(line) in attached for line in group) else [])
        + _unsure_marks(group) + text_flags(text),
        repairs=_turned_marks(group),
    )


def _readers_differ(lines) -> list[str]:
    """The flag of lines whose figures Tesseract and the line model read differently."""
    from heocr.ocr.crnn import NUMBER_FLAG

    return [NUMBER_FLAG] if any(entry.get("second_model") == "crnn" for line in lines for entry in line.number_readings) else []


def _turned_marks(lines) -> list[dict]:
    return repairs.record(repairs.OCR_MARK_SHAPE, sum((line.marks_turned for line in lines), Counter()))


def _unsure_marks(lines) -> list[str]:
    return ["ocr_sign_unsure"] if any(line.marks_unsure for line in lines) else []


def _detached_folios(lines) -> set[int]:
    """A short word across a wide gap in a running head or foot may be a Hebrew page number.

    The page reader can also mistake digits for letters. Check the width of the ink as well
    as the text length, since a wide title can come back as a few letters.
    """
    if len(lines) < 2:
        return set()
    found = set()
    for line in (min(lines, key=lambda t: t.bbox[1]), max(lines, key=lambda t: t.bbox[3])):
        # Require text on both sides of the gap. A speck can look like punctuation.
        if sum(any(ch.isalnum() for ch in word.text) for word in line.words) < 2:
            continue
        words = sorted(line.words, key=lambda word: word.bbox[0])
        height = line.bbox[3] - line.bbox[1]
        for word, space in ((words[0], words[1].bbox[0] - words[0].bbox[2]),
                            (words[-1], words[-1].bbox[0] - words[-2].bbox[2])):
            width = word.bbox[2] - word.bbox[0]
            if space >= 2 * height and 0 < width <= 3 * height and 1 <= len(_HEBREW_LETTER.findall(word.text)) <= 4:
                found.add(id(line))
    return found


def _ocr_blocks(
    doc: Document, index: int, engine, result, render_scale: float, *, offset=(0.0, 0.0), flags=(),
    min_confidence: float | None = None, form_tables=(), margin_page: tuple[int, int] | None = None,
    line_records: _OcrLineRecords | None = None, places=None,
) -> int:
    """OCR lines into blocks, one per Tesseract paragraph, with boxes in page points. Returns characters.

    With ``min_confidence``, paragraphs below it are left out; the caller records them as unread.
    """
    scale = 1 / render_scale
    dpi = round(render_scale * 72, 1)
    groups: list[list] = []
    for line in result.lines:
        # Masked form grids can interrupt a single OCR paragraph.
        if (groups and groups[-1][-1].paragraph == line.paragraph
                and not any(groups[-1][-1].bbox[1] * scale < table[3] <= line.bbox[1] * scale
                            and _same_ocr_column([v * scale for v in line.bbox], table) for table in form_tables)):
            groups[-1].append(line)
        else:
            groups.append([line])
    read = 0
    if min_confidence is not None:
        groups = [g for g in groups if (block_ocr(engine, g)["mean_confidence"] or 0) >= min_confidence]
    attached = set()
    if margin_page is not None:
        if places is None:
            groups, attached = attach_margin_numbers(groups, margin_page)
        else:
            with places.lines(result.lines):
                groups, attached = attach_margin_numbers(groups, margin_page)
    def placed(box):
        return [offset[i % 2] + value * scale for i, value in enumerate(box)]

    locate_numbers = _number_flags_enabled(doc)
    folios = _detached_folios(result.lines) if doc._keep_points else set()
    remember_figures = doc._crnn is not None and not doc._photo and dpi < ocrretryfigures.RETRY_DPI
    for group in groups:
        lines = [Line(line.text, placed(line.bbox),
                      number_boxes=numberflags.number_locations(line.text, line.words, placed) if locate_numbers else None,
                      _words=tuple((word.text, word.confidence) for word in line.words) if doc._crnn is not None else (),
                      _scan_folio=id(line) in folios,
                      _scan_digits=ocrretryfigures.located(line.words, placed) if remember_figures else (),
                      _inserted=any(word.inserted for word in line.words), _raised=line.raised)
                 for line in group]
        block = _ocr_block(index, engine, lines, group, dpi, flags, attached)
        read += sum(not ch.isspace() for ch in block.text)
        doc.blocks.append(block)
        if line_records is not None:
            line_records.by_line.update((id(line), reading) for line, reading in zip(lines, group))
    if line_records is not None:
        line_records.attached = attached
    return read


def _order_ocr_gaps(blocks, first, index, engine, scale, records, *, places=None) -> bool:
    # The margin pass deliberately puts detached clause numbers beside their targets.
    if records.attached:
        return False
    body = blocks[first:]
    if places is None:
        ordered = order_across_disjoint_gaps(body)
    else:
        with places.boxes(obj for block in body for obj in (block, *block.lines)):
            ordered = order_across_disjoint_gaps(body)
    if ordered is None:
        return False
    dpi = round(scale * 72, 1)
    rebuilt = []
    for origin, run in groupby(ordered, key=lambda entry: entry[0]):
        lines = [line for _, line in run]
        old = body[origin]
        if lines == old.lines:
            rebuilt.append(old)
        else:
            readings = [records.by_line[id(line)] for line in lines]
            rebuilt.append(_ocr_block(index, engine, lines, readings, dpi, (), records.attached))
    blocks[first:] = rebuilt
    return True


def _move_number_boxes(record: Line | Cell, move) -> None:
    if isinstance(record, Line) and record._symbol_words:
        record._symbol_words = tuple((word, move(box)) for word, box in record._symbol_words)
    if record._scan_digits:
        record._scan_digits = tuple((text, confidence, move(box)) for text, confidence, box in record._scan_digits)
    if record.number_boxes:
        for item in record.number_boxes:
            item["bbox"] = move(item["bbox"])
        record.number_boxes = [item for item in record.number_boxes
                               if item["bbox"][0] < item["bbox"][2] and item["bbox"][1] < item["bbox"][3]]


def _move_table_cells(block: Block, move) -> None:
    for row in block.cells or []:
        for cell in row:
            if cell.bbox is not None:
                cell.bbox = move(cell.bbox)
            if cell._scan_box is not None:
                cell._scan_box = move(cell._scan_box)
            _move_number_boxes(cell, move)


def _unrotate_records(doc: Document, first_block: int, first_unread: int, index: int, angle: float, center) -> None:
    """Boxes a deskewed page recorded (its blocks, lines, cells and unread entries), turned back
    into the page's own coordinates."""
    for block in doc.blocks[first_block:]:
        if block.page != index:
            continue
        if block.bbox:
            block.bbox = unrotate_box(block.bbox, angle, center)
        for line in block.lines or []:
            line.bbox = unrotate_box(line.bbox, angle, center)
            _move_number_boxes(line, lambda box: unrotate_box(box, angle, center))
        _move_table_cells(block, lambda box: unrotate_box(box, angle, center))
    for entry in doc.unread[first_unread:]:
        if entry.page == index and entry.bbox:
            entry.bbox = unrotate_box(entry.bbox, angle, center)


def _confident(result) -> bool:
    """Whether a photo option's reading is kept: it has words, confident enough on average."""
    return bool(result.words) and result.mean_confidence >= PHOTO_MIN_CONFIDENCE


def _kept_photo_reading(doc: Document, engine, image, dpi: int):
    """The reading of a straightened photo, when it is confident enough to keep: ``(result, retried)``, or None.
    With ``retry_empty``, a reading with no word is tried again with the local threshold, as an upright page is."""
    progress.stage(doc, "ocr")
    try:
        result = engine.recognize(image, dpi=dpi)
        if _confident(result):
            return result, False
        if not result.words and (doc._ocr_settings or {}).get("retry_empty") and engine.psm == 3 and not time_up(doc):
            result = engine.recognize(image, dpi=dpi, thresholding=SAUVOLA_THRESHOLDING)
            if _confident(result):
                return result, True
    except OcrUnavailable:
        pass
    return None


def _unquarter_records(doc: Document, first_block: int, first_unread: int, index: int, degrees: int, size) -> None:
    """Boxes a page recorded after a quarter or half turn (blocks, lines, cells, number boxes, unread entries), back in
    the coordinates it had before (``size`` points)."""
    _move_records(doc, first_block, first_unread, index, lambda box: orientation.box_before_turn(box, degrees, size))


def _move_records(doc: Document, first_block: int, first_unread: int, index: int, before) -> None:
    """The boxes a page recorded, each moved by ``before``."""
    for block in doc.blocks[first_block:]:
        if block.page != index:
            continue
        if block.bbox:
            block.bbox = before(block.bbox)
        for line in block.lines or []:
            line.bbox = before(line.bbox)
            _move_number_boxes(line, before)
        _move_table_cells(block, before)
    for entry in doc.unread[first_unread:]:
        if entry.page == index and entry.bbox:
            entry.bbox = before(entry.bbox)


def _turned_photo(image, scale: float, form_image, angle: float):
    """The photo (and its colour copy) turned by ``angle`` onto a larger canvas, so nothing is cut off. The new
    corners take the level around the photo's rim: a lighter or darker fill would add a second tone for the
    threshold to split on. A turned raster over ``MAX_RENDER_PIXELS`` is scaled down, with ``scale``."""
    from PIL import Image

    source = image if image.mode in ("L", "RGB") else image.convert("RGB")
    level = border_level(source.convert("L"))
    fill = level if source.mode == "L" else (level, level, level)
    turned = source.rotate(angle, resample=_BICUBIC, expand=True, fillcolor=fill)
    colour = None if form_image is None else form_image.rotate(angle, resample=_BICUBIC, expand=True, fillcolor=(level,) * 3)
    if turned.width * turned.height > MAX_RENDER_PIXELS:
        factor = (MAX_RENDER_PIXELS / (turned.width * turned.height)) ** 0.5
        size = (max(1, int(turned.width * factor)), max(1, int(turned.height * factor)))
        scale *= size[0] / turned.width
        turned = turned.resize(size, Image.Resampling.BOX)
        if colour is not None:
            colour = colour.resize(size, Image.Resampling.BOX)
    return turned, scale, colour


def _unturn_photo_records(doc: Document, first_block: int, first_unread: int, index: int, angle: float,
                          turned_size, page_size) -> None:
    """Boxes read on a straightened photo, back in the page's own coordinates: turned back about the centre of
    the larger canvas, moved to the page's centre, and kept inside the page."""
    center = (turned_size[0] / 2, turned_size[1] / 2)
    _unrotate_records(doc, first_block, first_unread, index, angle, center)
    dx, dy = page_size[0] / 2 - center[0], page_size[1] / 2 - center[1]

    def placed(box):
        x0, x1 = (min(max(v + dx, 0.0), page_size[0]) for v in (box[0], box[2]))
        y0, y1 = (min(max(v + dy, 0.0), page_size[1]) for v in (box[1], box[3]))
        return [x0, y0, x1, y1]

    for block in doc.blocks[first_block:]:
        if block.page != index:
            continue
        if block.bbox:
            block.bbox = placed(block.bbox)
        for line in block.lines or []:
            line.bbox = placed(line.bbox)
            _move_number_boxes(line, placed)
        _move_table_cells(block, placed)
    for entry in doc.unread[first_unread:]:
        if entry.page == index and entry.bbox:
            entry.bbox = placed(entry.bbox)


def _order_ocr_paragraphs(blocks: list[Block], first: int) -> bool:
    """Put consecutive, well-aligned paragraphs in the same visual column in vertical order.

    Require a common horizontal span of at least two thirds of the widest paragraph.
    Overlapping vertical boxes may be different flows, so keep their engine order. A small
    overlap is allowed for OCR boxes that include ascenders, descenders and stray marks.
    """
    changed = False

    def close(start: int, end: int) -> None:
        nonlocal changed
        if end - start < 2:
            return
        run = blocks[start:end]
        ordered = sorted(run, key=lambda b: b.bbox[1])
        if ordered == run:
            return
        for upper, lower in pairwise(ordered):
            a, b = upper.bbox, lower.bbox
            if a[3] - b[1] > 0.15 * min(a[3] - a[1], b[3] - b[1]):
                return
        blocks[start:end] = ordered
        changed = True

    start = first
    left = right = widest = 0.0
    for i in range(first, len(blocks)):
        x0, _, x1, _ = blocks[i].bbox
        common_left, common_right = max(left, x0), min(right, x1)
        width = max(widest, x1 - x0)
        if i > start and common_right - common_left >= (2 / 3) * width:
            left, right, widest = common_left, common_right, width
        else:
            close(start, i)
            start, left, right, widest = i, x0, x1, x1 - x0
    close(start, len(blocks))
    return changed


def _order_ocr_bands(blocks: list[Block], first: int, image, scale: float, *, place=lambda box: box) -> bool:
    """Finish a set of columns before a clearly separated lower part of a scan.

    A separator must be a long printed rule through a gap between the OCR blocks, below
    substantial side-by-side prose. Retain engine order within either side of the rule.
    """
    body = blocks[first:]
    if len(body) < 4:
        return False
    boxes = {id(block): place(block.bbox) for block in body}
    if all(boxes[id(a)][1] <= boxes[id(b)][1] for a, b in pairwise(body)):
        return False
    width, height = (v / scale for v in image.size)
    horizontal, _ = image_rulings(image, scale)
    cuts = []
    for rule in horizontal:
        if rule.end - rule.start < 0.70 * width or not 0.18 * height <= rule.pos <= 0.82 * height:
            continue
        pos = place([rule.start, rule.pos, rule.end, rule.pos])[1]
        above = [b for b in body if boxes[id(b)][3] <= pos]
        below = [b for b in body if boxes[id(b)][1] >= pos]
        # A block that straddles the rule makes its reading relation ambiguous.
        if len(above) < 2 or len(below) < 2 or len(above) + len(below) != len(body):
            continue
        middle = (rule.start + rule.end) / 2
        left = [boxes[id(b)] for b in above if len(b.lines) >= 3 and b.bbox[2] <= middle]
        right = [boxes[id(b)] for b in above if len(b.lines) >= 3 and b.bbox[0] >= middle]
        if any(min(a[3], b[3]) - max(a[1], b[1]) >= 0.5 * min(a[3] - a[1], b[3] - b[1])
               for a in left for b in right):
            cuts.append(pos)
    if not cuts:
        return False
    cuts.sort()
    ordered = sorted(body, key=lambda b: bisect_right(cuts, boxes[id(b)][1]))
    if ordered == body:
        return False
    blocks[first:] = ordered
    return True


# Ink in the rest of a page, once its tables are taken out, is looked for tile by tile: a short faint line
# holds far less ink than a share of a whole page, and was dropped. Bare grainy paper has no tile with a
# pixel REST_FAINT_DELTA levels under the paper; a faint line's tile has hundreds.
REST_FAINT_DELTA = 25
REST_TILE_PT = 30.0


def _rest_has_ink(image, scale: float) -> bool:
    """Whether some tile of ``image`` holds ``MIN_INK_PIXELS`` pixels ``REST_FAINT_DELTA`` levels under its paper."""
    gray = image if image.mode == "L" else image.convert("L")
    cut = paper_level(gray) - REST_FAINT_DELTA
    ink = gray.point(lambda v: 255 if v < cut else 0)
    tile = max(1, round(REST_TILE_PT * scale))
    densest = ink.reduce(tile).getextrema()[1]  # each pixel of the reduced image is one tile's mean
    return densest * tile * tile / 255 >= MIN_INK_PIXELS


# A page heocr itself finds mostly unread is read once more, plainly: the whole page, no ruled tables or layout steps, declared
# to Tesseract at one resolution whatever the file says. A phone camera writes 72 dpi into every file, and at that size
# Tesseract can miss most of a page; a table claimed over the whole page can read empty.
PLAIN_REREAD_INK = 0.80  # of the ink outside every OCR line
SKIPPED_LINES_INK = 0.10  # of the ink outside every OCR line: an image file is searched for skipped lines (DEV, 12-10)
PLAIN_REREAD_DPI = 200
TURN_READ_SURE = 75.0  # a list on its side is read again in the turn its words show; the words must average this much to be kept
PLAIN_REREAD_SURE = 70.0  # a word at least this confident counts
PLAIN_REREAD_TIMES = 1.10  # its letters and digits must come to this many times all that the page had ...
PLAIN_REREAD_MIN = 40  # ... and to at least this many
PLAIN_REREAD_PIECE = 4  # words: a line this short may be a table cell
PLAIN_REREAD_PIECES = 0.25  # of the lines outside tables: more of them side by side, and the reading is a scrambled table
PLAIN_REREAD_SETTINGS = {"cmd", "lang", "psm", "model", "fallback_to_stock", "recover_lines", "photo_gray_otsu",
                         "rtl_number_commas", "numeric_alternatives", "wrapped_rule_tables", "print_dot_leaders",
                         "photo_dpi_retry", "number_batch", "retry_empty", "try_turns", "photo_pieces",
                         "tick_boxes", "digit_boxes", "under_stamps", "line_reader", "boundary_punctuation",
                         "official_order", "verified_gutters", "gutter_reread", "ink_gap_split",
                         "flag_numbers", "scan_tables", "auto_numeric", "numeric_headers"}  # annotations only; scan tables: found on the ordinary layout
BOX_SIGNALS = ("ocr_checkboxes", "ocr_digit_boxes", "ocr_under_stamps")  # what the ordinary reading put into its text or took out of its image
_PLAIN_KEPT_FLAGS = ("render_dpi_reduced", "text_layer_ignored", "text_layer_ignored_broken_mapping")


def _letters_digits(text: str) -> int:
    return sum(ch.isalnum() for ch in text)


def _ordinary_reading(doc: Document) -> bool:
    """Whether the page was laid out in the ordinary way. A reader or a layout the caller chose is not replaced; a line
    model (``crnn_model``) reads the lines of whichever layout is kept."""
    return (set(doc._ocr_settings or ()) <= PLAIN_REREAD_SETTINGS
            and not any((doc._hybrid, doc._handwriting, doc._table_proposer)))


@contextmanager
def _own_line_reader(doc: Document, page_class, signals):
    """Use the line reader of this page's effective Tesseract model.

    For automatic routing, the caller activates it once the page's probe has
    chosen its engine. A provisional OCR result never selects the line reader
    for the final reading.
    """
    from heocr.models import LINE_READER, LINE_READERS

    settings = doc._ocr_settings or {}
    original = doc._crnn
    automatic = settings.get("model") == "auto"
    explicit = (doc.options.get("ocr") or {}).get("line_reader") is True
    eligible = original is None and settings.get("line_reader") and doc._rtl and _ordinary_reading(doc)
    selected_lang = None

    def select(engine, page_signals):
        nonlocal selected_lang
        lang = getattr(engine, "lang", None)
        model = LINE_READERS.get(lang)
        named = model is not None and model[0].name != LINE_READER.name  # a reader of a named kind of print
        if original is not None:
            reason = "custom_line_reader"
        elif not eligible:
            reason = "ineligible_ocr_settings"
        elif engine is None:
            reason = "ocr_engine_unavailable"
        elif model is None:
            reason = "no_matching_line_reader"
        elif engine.psm != 3:
            reason = "ineligible_psm"
        elif (doc._photo and not named
              or not (page_class == "T5" or named and page_signals.get("image_coverage", 0.0) >= PAGE_IMAGE)):
            reason = "ineligible_page"
        else:
            if lang != selected_lang:
                from heocr.ocr.crnn import line_reader_for

                doc._crnn = line_reader_for(doc, lang)
                selected_lang = lang
            # The modern reader mostly leaves out the points of single words. Tesseract's lines are what a scan with hidden text had before.
            doc._keep_points = not named and page_signals.get("invisible_share", 0.0) >= INVISIBLE_SHARE
            reason = None if doc._crnn is not None else "line_reader_unavailable"
        if reason:
            if reason != "line_reader_unavailable":
                doc._crnn, selected_lang, doc._keep_points = original, None, False
            if explicit or automatic and settings.get("line_reader"):
                page_signals["ocr_line_reader_refused"] = {"model": lang, "reason": reason}
        else:
            page_signals.pop("ocr_line_reader_refused", None)

    try:
        if automatic:
            yield select if settings.get("line_reader") or explicit else None
        else:
            if eligible or explicit:
                select(engine_for(doc) if eligible else None, signals)
            yield None
    finally:
        doc._crnn, doc._keep_points = original, False


def _print_sure(blocks) -> float:
    """How sure the print reading of a photo is once HeOCR's line reader has read it, as ``print_weak`` averages it over blocks that
    Tesseract read: it is what tells print from handwriting. Where nothing says how sure it is, that is no sign of print."""
    scored = [(len(b.text), (b.ocr or {}).get("layout_confidence")) for b in blocks if b.text and b.text.strip()]
    scored = [(n, c) for n, c in scored if c is not None]
    return round(sum(n * c for n, c in scored) / sum(n for n, _ in scored), 1) if scored else 0.0


def _photo_line_reader(doc: Document, engine):
    """HeOCR's line reader for the pieces of a phone photo read with the default model, or None. Only the pieces: a doubtful
    photo is also read as a whole page, and that reading, which is weighed against the pieces, stays Tesseract's."""
    from heocr.models import LINE_READER, LINE_READERS

    model = LINE_READERS.get(getattr(engine, "lang", None))
    if (model is None or model[0].name != LINE_READER.name or engine.psm != 3 or not doc._rtl
            or not (doc._ocr_settings or {}).get("line_reader") or not _ordinary_reading(doc)):
        return None
    from heocr.ocr.crnn import line_reader_for

    return line_reader_for(doc, engine.lang)


def _found_on_scan(doc: Document, image) -> list:
    """The text detector's pieces of a scanned page. Where the detector cannot run, none, and no flag: a scan is read without it."""
    from heocr.ocr import pieces

    flags = list(doc.flags)
    detector = pieces.detector_for(doc)
    if detector is None:
        if len(doc.flags) > len(flags):  # tried just now: a photo further on tries again, and says so
            doc.flags[:] = flags
            doc._ocr_engines.pop(("photo_detector",), None)
        return []
    return detector.find(image)


def _line_model_reads(doc: Document) -> bool:
    """Whether a line model, HeOCR's own or one the caller gave (``crnn_model``), reads the page's lines. A step that takes its text from
    Tesseract alone has to read its lines with that model too, or leave the page to the ordinary way."""
    return doc._crnn is not None


def _mostly_unread(record: Page, unread) -> bool:
    reasons = {entry.reason for entry in unread}
    return (record.ink_unread or "ocr_found_no_text" in reasons or "table_row_ink_unread" in reasons
            or "ocr_short_for_ink" in reasons and round(record.coverage.get("ink_outside_ocr_share", 0), 2) >= PLAIN_REREAD_INK)


@dataclass
class _LayerLines:
    """Raw photo line batches from the first reading of a scan. A second layout can ask for exactly the same cuts.
    Keep only successful predictions, before either reading combines them with the text and boxes it found."""
    batches: dict = field(default_factory=dict)
    retry: bool = False

    def read(self, reader, images, settings, recognize):
        from heocr.handwriting_page import _image_key

        key = settings, tuple(_image_key(image) for image in images)
        if self.retry:
            saved = self.batches.get(key)
            if saved is not None and saved[0] is reader:
                return copy.deepcopy(saved[1])
            return recognize()
        result = recognize()
        self.batches[key] = reader, copy.deepcopy(result)
        return result


@dataclass
class _PhotoBatches:
    """The batch reader used by hardphoto. Neither single-line mode sets the engine's page language."""
    engine: Tesseract
    lines: _LayerLines

    def recognize_batch(self, images, dpi, *, psm):
        engine = self.engine
        if psm not in (7, 13):
            return engine.recognize_batch(images, dpi, psm=psm)
        settings = (dpi, psm, engine.lang, engine.hebrew_page, engine.photo_gray_otsu, engine.read_marks,
                    tuple(engine.cmd), engine.tessdata, engine.timeout)
        return self.lines.read(engine, images, settings, lambda: engine.recognize_batch(images, dpi, psm=psm))


def _ocr_over_layer(doc: Document, index: int, page, width, height, page_class, signals, text: PageText, flags) -> None:
    """Read a page by OCR whose own text is not used. A scan is the same picture whatever hidden text lies behind it: it is read
    as one with none (T5), and its record keeps the page's own class."""
    scan = signals["invisible_share"] >= INVISIBLE_SHARE and signals["image_coverage"] >= PAGE_IMAGE
    lists = doc.blocks, doc.unread, doc.pages, doc.form_fields
    starts = [len(items) for items in lists]
    first = starts[2]
    before = copy.deepcopy(signals) if scan else None
    lines = (_LayerLines() if scan and page_class != "T5" and doc._default_model and doc._deadline is None
             and doc._progress is None and doc._crnn is None else None)

    def read_as(kind, found, notes):
        doc._layer_lines = lines
        try:
            _ocr_page(doc, index, page, width, height, kind, found, text, notes)
        finally:
            doc._layer_lines = None

    read_as("T5" if scan else page_class, signals, flags)
    if (scan and page_class != "T5" and len(doc.pages) == first + 1 and not time_up(doc)
            and (_left_unread(doc.pages[-1]) or _mostly_unread(doc.pages[-1], doc.unread[starts[1]:]))):
        # The page is left with little text. Read it the way any other page with a text layer is read, and take that reading when
        # it has clearly more sure letters.
        kept = [items[start:] for items, start in zip(lists, starts)]
        for items, start in zip(lists, starts):
            del items[start:]
        if lines is not None:
            lines.retry = True
        read_as(page_class, before, list(flags))
        if (len(doc.pages) != first + 1 or doc.pages[-1].route != "ocr" or _sure_letters(doc.blocks[starts[0]:])
                < max(PLAIN_REREAD_MIN, PLAIN_REREAD_TIMES * _sure_letters(kept[0]))):
            for items, start, reading in zip(lists, starts, kept):
                items[start:] = reading
        else:
            doc.pages[-1].flags.append("ocr_read_as_text_page")
    ignored = {"T4": "text_layer_ignored", "T3": "text_layer_ignored_broken_mapping"}.get(page_class) if scan else None
    for record in doc.pages[first:]:
        record.page_class = page_class
        if ignored and record.route == "ocr" and ignored not in record.flags:
            record.flags.append(ignored)
        if (record.route == "ocr" and text.unmapped_symbols and not text.invisible
                and not doc.options.get("force_ocr") and not time_up(doc)):
            from heocr.pdf.symbols import retain

            retain(doc, record, doc.blocks[starts[0]:], page, frame_of(page), text)


def _ocr_page(doc: Document, index: int, page, width, height, page_class, signals, text: PageText, flags,
              rendered=None, **options) -> None:
    """Read a page by OCR (``_ocr_page_routed``). What was read of it before its route was chosen is kept no longer than that."""
    doc._hw_kept = doc._first_reading = None
    try:
        _ocr_page_routed(doc, index, page, width, height, page_class, signals, text, flags, rendered, **options)
    finally:
        doc._hw_kept = doc._first_reading = None


LOOK_WEAK = 40.0  # one whole-page print reading averaging under this confidence is noise: well under PRINT_WEAK_CONFIDENCE, near which the full print reading can still end up

SURE_PRINT = 55.0  # a strip of print averages 68 or more, a strip of handwriting 40 or less (TRAIN pages)
STRIP_WORDS = 10


def _surely_print(engine, image, dpi: int) -> bool:
    """Whether print reads a narrow strip across the middle of ``image`` well, as it lies or upside down. Old print passes the
    manuscript gate too; the strip spares it the look, and a print page upside down the handwriting reader."""
    width, height = image.size
    strip = image.crop((0, round(height * 11 / 24), width, round(height * 13 / 24)))
    try:
        for turn in (0, 180):
            engine.hebrew_page = None
            words = [c for line in engine.recognize(strip.rotate(turn), dpi=dpi).lines for c in line.confidences]
            if len(words) >= STRIP_WORDS and sum(words) / len(words) >= SURE_PRINT:
                return True
    except OcrUnavailable:
        pass  # the look, or the full reading, says so for itself
    finally:
        engine.hebrew_page = None
    return False


def _print_look(doc: Document, index: int, image, scale: float, width, height, page_class, signals, flags) -> tuple[Page, list[Block]] | None:
    """One whole-page print reading of a page the manuscript gate accepted, as a provisional page and its lines, when it shows
    what the full print reading would only confirm: words Tesseract is sure of nowhere, and no table. None when it does not, when
    a strip of the page is surely print, or when the page is not read in the ordinary way; the page is then read as ever, and
    this reading, if it was made, serves as its first."""
    engine = engine_for(doc)
    settings = doc._ocr_settings or {}
    if (engine is None or engine.psm != 3 or not _ordinary_reading(doc) or routes.pending(doc) or "few_text_marks" in signals
            or settings.get("old_print_model") is not None  # it can read well what this reading reads badly
            or time_up(doc) or not orientation.lines_run_across(image.convert("L"))):
        return None
    if tables_in(image, scale) or rectify_grid(image, scale) is not None:
        return None
    if settings.get("phone_tables"):
        from heocr.pdf.phone_tables import grids_from_phone

        if grids_from_phone(image):
            return None
    dpi = round(scale * 72)
    if _surely_print(engine, image, dpi):
        return None
    engine.hebrew_page = None
    try:
        result = engine.recognize(image, dpi=dpi)
    except OcrUnavailable:
        return None
    doc._hw_kept["print"] = _print_key(engine, image, dpi), copy.deepcopy(result)
    lines = [line for line in result.lines if line.text.strip()]
    if not lines or not all(line.confidences for line in lines):
        return None
    if OCR_TABLE_ROWS and table_rows(result.lines, scale, doc._rtl, layout=settings.get("layout") == "v1"):
        return None
    blocks = [Block(kind="text", text=line.text, page=index, bbox=[v / scale for v in line.bbox], source="ocr",
                    lines=[Line(line.text, [v / scale for v in line.bbox])], ocr=block_ocr(engine, [line])) for line in lines]
    from heocr.handwriting_page import print_weak

    record = Page(index, width, height, page_class, "ocr", copy.deepcopy(signals), {}, list(flags))
    confidence = print_weak(record, blocks)[1]
    if confidence is None or confidence >= LOOK_WEAK:
        return None
    return record, blocks


def _print_key(engine, image, dpi: int) -> tuple:
    from heocr.handwriting_page import _image_key

    return engine.lang, engine.psm, dpi, _image_key(image)


def _whole_page(doc: Document, engine, image, dpi: int) -> OcrResult:
    """The whole-page print reading of ``image``: the one ``_print_look`` made, when it is of this very image. It is kept for
    ``_first_reading``."""
    kept, key, unmarked = (doc._hw_kept or {}).get("print"), _print_key(engine, image, dpi), engine.hebrew_page is None
    if kept is None or kept[0] != key:
        result = engine.recognize(image, dpi=dpi)
    else:
        result = _read_again(engine, kept[1])
    # What was read before a page can say whether it is Hebrew, and that changes a reading of few lines. Such a one is not kept.
    doc._first_reading = (key, copy.deepcopy(result)) if unmarked else None
    return result


def _read_again(engine, result: OcrResult) -> OcrResult:
    """A copy of a kept whole-page reading, with the engine left as ``recognize`` leaves it."""
    result = copy.deepcopy(result)
    if len(result.lines) >= PAGE_LINES:
        engine.hebrew_page = is_hebrew(result.lines)
    return result


def _first_reading(doc: Document, engine, image, dpi: int) -> OcrResult | None:
    """The page's ordinary reading, when it was made of this very image by the same model: ``orientation.best_turn`` would
    make it once more. None when the ordinary way read another image (straightened, or without its tables) or none."""
    if doc._first_reading is None or doc._first_reading[0] != _print_key(engine, image, dpi):
        return None
    engine.hebrew_page = None  # as ``best_turn`` asks for it
    return _read_again(engine, doc._first_reading[1])


def _ocr_page_routed(doc: Document, index: int, page, width, height, page_class, signals, text: PageText, flags,
                     rendered=None, **options) -> None:
    """With page-level handwriting routing on (``HandwritingPageConfig(mode="auto")``), a page
    the geometry gate finds handwritten and whose print reading is weak is read again line by line
    (``heocr.handwriting_page.reconsider``); every other page is read exactly as without it."""
    notebook = getattr(doc, "_hw_notebook", None)
    diagnostics = getattr(doc, "_hw_diagnostics", None)
    # A scanner can add a bad invisible text layer. These scans have already
    # been sent for OCR, but are not image-only T5 pages. Limit the extra
    # trial to notebooks. Never reconsider a usable native text layer.
    # The page-level routes give the written lines alone, and would drop the printed ones of a sheet filled in by hand.
    picture_alone = page_class == "T5" and signals.get("invisible_share", 0.0) < INVISIBLE_SHARE
    scan_layer = (notebook is not None and not picture_alone
                  and (page_class == "T4" or signals.get("image_coverage", 0) >= PAGE_IMAGE))
    automatic = picture_alone and doc._hw_page_auto is not None
    manuscript = doc._hw_manuscript if picture_alone else None
    trial = notebook is not None and (scan_layer or page_class == "T5")
    register = doc._form_catalog is not None and (page_class == "T5" or scan_layer)
    if not (automatic or trial or register or manuscript is not None or diagnostics is not None):
        _ocr_page_print(doc, index, page, width, height, page_class, signals, text, flags, rendered, **options)
        return
    from heocr import handwriting_page

    image, scale = rendered if rendered is not None else _render(page)
    match = doc._form_catalog.register(image, width, height) if register else None
    if match is not None:
        trial = False
        if not scan_layer:
            signals["form_registration"] = match
    first = len(doc.blocks), len(doc.unread), len(doc.pages)
    judged = automatic and handwriting_page.gate(doc, image, signals)
    gated = {}
    judged_manuscript = (manuscript is not None and "form_registration" not in signals
                         and handwriting_page.with_page_reader(doc, manuscript, handwriting_page.gate, image, gated))
    if diagnostics is not None:
        from heocr.handwriting_notebook import probe

        veto = signals.get("hw_page_auto", {}).get("veto")
        diagnostics[index] = probe(image, scale)
        diagnostics[index].update(enabled=int(notebook is not None), form=int(match is not None),
                                  scan_layer=int(scan_layer or signals.get("invisible_share", 0) >= INVISIBLE_SHARE), nc=int(bool(doc._handwriting_nc)), tried=0,
                                  code=int(veto == "code"), code_unavailable=int(veto == "code_check_unavailable"))
    # A wide space in the writing can make notebook rules look like table
    # rows. Check before a table reading vetoes all handwriting hypotheses.
    if trial and (judged or not automatic) and "form_registration" not in signals:
        layer_class = "T4" if page_class == "T5" and not picture_alone else page_class
        record = Page(index, width, height, layer_class, "ocr", dict(signals),
                      {"chars_total": text.chars_total}, list(flags))
        if layer_class == "T4":
            record.flags.append("text_layer_ignored")
        elif page_class == "T3":
            record.flags.append("text_layer_ignored_broken_mapping")
        if handwriting_page.read_notebook(doc, image, record, scale, notebook):
            return
    before = copy.deepcopy(signals), list(flags)
    tried = {}  # what the handwriting routes said of the page before print tried its other turns

    def handwriting_first() -> bool:
        """Whether the handwriting routes take the page as it stands, asked before print reads it in three more turns: the
        page would be read as handwriting after them too, and they cost more than the handwriting reading itself. Only for
        a page the manuscript gate accepted and whose ink runs across it; what the routes say when they leave the page to
        print is kept for the end, so they are not asked twice."""
        if not judged_manuscript or not orientation.lines_run_across(image.convert("L")):
            return False
        printed = doc.pages[-1]
        found = copy.deepcopy(printed.signals), list(printed.flags)
        if judged:
            handwriting_page.reconsider(doc, image, scale, first, before, text.chars_total)
        handwriting_page.reconsider_manuscript(doc, image, scale, first, before, text.chars_total, dict(gated["hw_page_auto"]))
        tried["page"], tried["routed"] = printed, len(doc.pages) == first[2] + 1 and doc.pages[-1] is not printed
        if not tried["routed"]:
            tried["said"] = copy.deepcopy(printed.signals), list(printed.flags)
            _put_back(printed, found)
        return tried["routed"]

    if judged_manuscript:
        # Print reads a page of writing piece by piece, whole and line by line before it gives up. One look at it often tells.
        doc._hw_kept = {}
        look = _print_look(doc, index, image, scale, width, height, page_class, signals, flags)
        if look is not None:
            doc.pages.append(look[0])
            doc.blocks.extend(look[1])
            if handwriting_first():
                return
            del doc.blocks[first[0]:], doc.unread[first[1]:], doc.pages[first[2]:]
            tried.clear()  # the full print reading is judged for itself; the lines read by hand are kept (``_hw_kept``)
    abstained = _ocr_page_print(doc, index, page, width, height, page_class, signals, text, flags, rendered,
                                handwriting_first=handwriting_first, **options) == 0
    if tried.get("routed"):
        return
    doc._hw_turned_by_words = False
    degrees = _hw_page_turn(doc, first, image, abstained, automatic, manuscript)
    hw_image = orientation.turned(image, degrees) if degrees else image
    turned = {"turned": degrees} if degrees else {}  # an upright page is reconsidered exactly as before
    if degrees:
        # The page lies the way print read it (or the handwriting segmenter found its lines): judge and read it so.
        printed = doc.pages[-1].signals
        printed["hw_page_turn_degrees"] = degrees
        judged = automatic and handwriting_page.gate(doc, hw_image, printed)
        gated = {}
        judged_manuscript = (manuscript is not None and "form_registration" not in signals
                             and handwriting_page.with_page_reader(doc, manuscript, handwriting_page.gate, hw_image, gated))
    if tried and not degrees and doc.pages[-1] is tried["page"]:  # the page stands as it did when they were asked
        _put_back(tried["page"], tried["said"])
        return
    if judged:
        handwriting_page.reconsider(doc, hw_image, scale, first, before, text.chars_total, **turned)
    if judged_manuscript:
        handwriting_page.reconsider_manuscript(doc, hw_image, scale, first, before, text.chars_total, gated["hw_page_auto"],
                                               **turned)
    if degrees and len(doc.pages) == first[2] + 1 and doc.pages[-1].signals.get("hw_page_auto", {}).get("routed"):
        _unquarter_records(doc, first[0], first[1], index, degrees, (image.width / scale, image.height / scale))
        doc.pages[-1].signals["hw_page_turn_degrees"] = degrees
        doc.pages[-1].flags.append("hw_page_turned")
    elif degrees and abstained and doc._hw_turned_by_words and not time_up(doc):
        _print_in_turn(doc, first, before, lambda signals, flags: _ocr_page_kept(
            doc, index, page, width, height, page_class, signals, text, flags, (image, scale), turn=(degrees, hw_image, None), **options))


def _print_in_turn(doc: Document, first, before, read) -> None:
    """Print reads a list the segmenter turned by its words (``handwriting_page._words_turn``) again in that turn, when the
    handwriting routes left the page to it: print had tried the turn and not found it far better, and read the page on its
    side. ``read`` reads it. The new reading is kept only when its words average ``TURN_READ_SURE`` and it has more sure letters
    than the first: a page of mostly wrong words is worse than a few scraps, and print is unsure of most handwriting."""
    kept, route = (doc.blocks[first[0]:], doc.unread[first[1]:], doc.pages[first[2]:]), copy.deepcopy(doc._route)
    del doc.blocks[first[0]:], doc.unread[first[1]:], doc.pages[first[2]:]
    read(copy.deepcopy(before[0]), list(before[1]))
    if (len(doc.pages) != first[2] + 1 or doc.pages[-1].route != "ocr" or time_up(doc)
            or _mean_sureness(doc.blocks[first[0]:]) < TURN_READ_SURE
            or _sure_letters(doc.blocks[first[0]:]) <= _sure_letters(kept[0])):
        doc.blocks[first[0]:], doc.unread[first[1]:], doc.pages[first[2]:] = kept
        doc._route = route
        return
    said = kept[2][-1].signals
    doc.pages[-1].signals.update({name: said[name] for name in ("hw_page_auto", "hw_page_turn_degrees") if name in said})


def _put_back(page: Page, said: tuple[dict, list]) -> None:
    """Give a page the signals and flags in ``said``, in the objects it has."""
    page.signals.clear()
    page.signals.update(said[0])
    page.flags[:] = said[1]


def _hw_page_turn(doc: Document, first, image, abstained: bool, automatic: bool, manuscript) -> int:
    """The quarter or half turn a page's handwriting hypotheses are judged in: print's, when print turned the page,
    with a quarter turn checked against the opposite one (``handwriting_page.quarter_check``); when print tried the
    turns and none read far better (it abstained), the handwriting segmenter's (``handwriting_page.segmenter_turn``);
    else 0, the page as it stands. The page is not segmented when the print reading alone settles that it stays print
    (``handwriting_page.print_settles``)."""
    if not (automatic or manuscript is not None) or len(doc.pages) != first[2] + 1 or doc.pages[-1].route != "ocr" or time_up(doc):
        return 0
    printed = doc.pages[-1]
    reader = manuscript if manuscript is not None else doc._hw_page_auto if automatic else None
    from heocr import handwriting_page

    routes = [route for route in (manuscript, doc._hw_page_auto if automatic else None) if route is not None]
    open_routes = [route for route in routes if not handwriting_page.print_settles(printed, doc.blocks[first[0]:], route)]
    if "ocr_page_turned" in printed.flags:
        degrees = int(printed.signals.get("ocr_page_turn_degrees") or 0)
        # A route that is still open checks with its own line finder: the ruled one's costs far less than the manuscript one's.
        return handwriting_page.quarter_check(doc, open_routes[0], image.convert("L"), degrees) if open_routes else degrees
    if not abstained or reader is None or not open_routes:
        return 0
    return handwriting_page.segmenter_turn(doc, reader, image.convert("L"))


def _ocr_page_print(doc: Document, index: int, page, width, height, page_class, signals, text: PageText, flags,
                    rendered=None, *, handwriting_first=None, **options) -> int | None:
    """Read a page by OCR; when it does not read well as it stands, try it on its side and on its head, and read it
    again the way one of those turns reads far better (``heocr.ocr.orientation``). Returns the turn taken, 0 when the
    turns were tried and none read far better, None when they were not tried. ``handwriting_first`` is asked before the turns
    are tried; when it has taken the page, they are not."""
    first_block, first_unread, first_page = len(doc.blocks), len(doc.unread), len(doc.pages)
    asked = (doc._ocr_settings or {}).get("try_turns")
    route = copy.deepcopy(doc._route)
    doc._sheet_turn = 0
    _ocr_page_kept(doc, index, page, width, height, page_class, signals, text, flags, rendered, **options)
    # A table on its side can read as sure words that say nothing, so the turn its numbers showed goes before ``page_stands``.
    sideways = 0 if doc._photo else doc._sheet_turn
    if sideways:
        from heocr.ocr.table_turns import numbers_stand

        sideways = 0 if numbers_stand(doc.blocks[first_block:]) else sideways
    if (not asked or len(doc.pages) != first_page + 1 or doc.pages[-1].route != "ocr"
            or asked == "default" and not _ordinary_reading(doc)
            or {"ocr_photo_straightened", "ocr_page_turned", "ocr_numeric_grid"} & set(doc.pages[-1].flags)  # settled already
            or "few_text_marks" in signals  # a page number and nothing more: there is too little to tell its other turns by
            or not sideways and orientation.page_stands(doc.blocks[first_block:], _mostly_unread(doc.pages[-1], doc.unread[first_unread:]))
            or time_up(doc)):
        return None
    engine = engine_for(doc)
    if engine is None or engine.psm != 3:
        return None
    if rendered is None:
        rendered = _render(page)
        if rendered[1] * 72 < RENDER_DPI:
            flags = flags + ["render_dpi_reduced"]
    if sideways:
        turn = sideways, orientation.turned(rendered[0], sideways), None
    elif handwriting_first is not None and handwriting_first():
        return None
    else:
        progress.stage(doc, "ocr")  # whole-page readings again, after the lines were counted to their end
        dpi = round(rendered[1] * 72)
        turn = orientation.best_turn(engine, rendered[0], dpi, stop=lambda: time_up(doc), first=_first_reading(doc, engine, rendered[0], dpi),
                                     components=doc.components)
    if turn is None:
        return None
    if not turn[0]:
        return 0
    del doc.blocks[first_block:]
    del doc.unread[first_unread:]
    del doc.pages[first_page:]
    doc._route = route  # an automatic model choice is made from the turned page, not from the noise before it
    _ocr_page_kept(doc, index, page, width, height, page_class, signals, text, flags, rendered, turn=turn, **options)
    return turn[0]


def _ocr_page_kept(doc: Document, index: int, page, width, height, page_class, signals, text: PageText, flags,
                   rendered=None, *, turn=None, **options) -> None:
    """Read a page by OCR: a photo piece by piece, when that reads well (``heocr.ocr.pieces``); else the ordinary way. The lines of
    a scan are read by HeOCR's line reader."""
    photo_in_pdf = False
    if page is not None and rendered is None and page_class in OCR_CLASSES and _reads_photos(doc):
        rendered = _photo_in_pdf(page, signals)  # a phone scanning app's page: one photo and no text layer
        photo_in_pdf = rendered is not None
    doc._photo = ((page is None or photo_in_pdf) and _taken_by_camera(rendered[0], signals, flags, width, height)
                  and not _ruled_straight(rendered, signals, flags))
    # Tinted flatbed sheets can look photographic. Give an image-only PDF a
    # chance to prove it has a dense grid before the photo reader takes it.
    if (photo_in_pdf and doc._photo and turn is None and (doc._ocr_settings or {}).get("auto_numeric")
            and not (doc._hybrid or doc._handwriting or time_up(doc))):
        from heocr.pdf.numeric_grid import candidate

        if candidate(rendered[0]) and (engine := engine_for(doc)) is not None:
            image, scale = _render(page)
            sheet_flags = flags + (["render_dpi_reduced"] if scale * 72 < RENDER_DPI else [])
            doc._photo = False
            if _automatic_sheet(doc, index, engine, image, scale, width, height, page_class,
                                {**signals, "render_dpi": round(scale * 72, 1)}, text, sheet_flags):
                return
            doc._photo = True
    with _own_line_reader(doc, page_class, signals) as select_line_reader:
        _ocr_page_as_found(doc, index, page, width, height, page_class, signals, text, flags, rendered, turn=turn,
                           select_line_reader=select_line_reader, **options)


def _ocr_page_as_found(doc: Document, index: int, page, width, height, page_class, signals, text: PageText, flags,
                       rendered, *, turn, select_line_reader=None, **options) -> None:
    """``_ocr_page_kept``, once it is known whether the page is a photo."""
    first_block, first_unread, first_page = len(doc.blocks), len(doc.unread), len(doc.pages)
    pieces, sure = None, False
    by_camera = doc._photo and _reads_photos(doc)
    if by_camera:
        again = bool(doc.options.get("check_numbers", "suspect"))
        samples = doc._route["pages"] if routes.pending(doc) else None
        sure, turn = _ocr_photo_pieces(doc, index, width, height, page_class, signals, text, flags, rendered, turn,
                                       confirm=again, drop=again, select_line_reader=select_line_reader)
        if sure is not None and (sure >= PIECES_SURE or time_up(doc)):
            _photo_unsure(doc, index, first_block, first_page)
            return
        if sure is not None:  # doubtful: the page is read the ordinary way too, and the fuller reading stays
            pieces = doc.blocks[first_block:], doc.unread[first_unread:], doc.pages[first_page:]
            del doc.blocks[first_block:], doc.unread[first_unread:], doc.pages[first_page:]
    late_rows = _ocr_page_ordinary(doc, index, page, width, height, page_class, signals, text, flags, rendered, turn=turn,
                                   select_line_reader=select_line_reader, **options)
    least, against = _pieces_gate(doc)
    if pieces is not None and (sure >= least
                               and _letters_by_sureness(pieces[0]) * against >= _letters_by_sureness(doc.blocks[first_block:])
                               or _pointed_pieces_fuller(doc, pieces, doc.blocks[first_block:])
                               or _on_end(doc.blocks[first_block:]) >= ON_END > _on_end(pieces[0])):
        doc.blocks[first_block:], doc.unread[first_unread:], doc.pages[first_page:] = pieces
    elif (pieces is not None and sure >= least and turn is None and not late_rows
          and len(doc.pages) == first_page + 1):
        from heocr.ocr.verse import recover

        recover(doc.blocks[first_block:], pieces[0], doc.pages[-1])
    if sure is not False:  # it was read as a photo first
        _photo_unsure(doc, index, first_block, first_page)
    elif not by_camera and page_class in OCR_CLASSES and _read_stacked_table_as_sheet(
            doc, index, page, width, height, page_class, signals, text, flags, rendered, turn, (first_block, first_unread, first_page)):
        late_rows = None  # they were for the first reading
    elif not by_camera and page_class in OCR_CLASSES:
        _read_misread_tables_by_pieces(doc, index, page, width, height, page_class, signals, text, flags, rendered, turn,
                                       (first_block, first_unread, first_page), select_line_reader=select_line_reader)
    if late_rows:
        from heocr.pdf.ocrfieldrows import join_selected_rows

        blocks = doc.blocks[first_block:]
        header = join_selected_rows(blocks, *late_rows)
        doc.blocks[first_block:] = blocks
        if header:
            doc.pages[-1].flags.append("reading_order_ocr_header_reference")


def _pieces_gate(doc: Document) -> tuple[float, float]:
    """The confidence a photo's reading by pieces needs to replace the ordinary one, and how many times the ordinary reading's
    sure letters it must reach. Pointed print reads with lower word confidences (the marks), so its gate is its own."""
    if (doc._ocr_settings or {}).get("model") == "heocr_pointed":
        return POINTED_PIECES_MIN_CONFIDENCE, POINTED_PIECES_AGAINST
    return PIECES_MIN_CONFIDENCE, PIECES_AGAINST


def _pointed_pieces_fuller(doc: Document, pieces, ordinary) -> bool:
    """Whether a photo of pointed print keeps its reading by pieces, whatever confidence Tesseract gave it: niqqud makes Tesseract
    unsure of words it reads right, and a blurred page read right by pieces counted no sure letter at all. Where the pointed line
    reader found marks in the pieces, or the pointed model read them with marks, all letters are compared, sure or not. A table
    only the ordinary reading has keeps that one, and so do as many letters it is sure of as the pieces hold at all."""
    from heocr.ocr.routes import POINTED_MIN_DENSITY, point_density

    blocks, _, pages = pieces
    if not pages or not ("ocr_pointed_lines" in pages[-1].signals or (doc._ocr_settings or {}).get("model") == "heocr_pointed"
                         and point_density("\n".join(block.text for block in blocks))[1] >= POINTED_MIN_DENSITY):
        return False
    if sum(block.kind == "table" for block in blocks) < sum(block.kind == "table" for block in ordinary):
        return False
    letters = _all_letters(blocks)
    return letters * PIECES_AGAINST >= _all_letters(ordinary) and letters > _letters_by_sureness(ordinary)


def _all_letters(blocks) -> int:
    return sum(_letters_digits(block.text if block.kind != "table" else " ".join(cell.text for row in block.cells for cell in row))
               for block in blocks)


def _photo_unsure(doc: Document, index: int, first_block: int, first_page: int) -> None:
    """Warn about a photo that stays hard to read, whichever way it was read in the end: the words that were read average too low a
    confidence, so text, and figures above all, may be wrong though they look right. A page already warned about is left."""
    if len(doc.pages) != first_page + 1 or "ocr_short_for_ink" in doc.pages[-1].flags:
        return
    read = [(_letters_digits(block.text if block.kind != "table" else " ".join(cell.text for row in block.cells for cell in row)), sure)
            for block in doc.blocks[first_block:] if (sure := _judged_by(block)) is not None]
    total = sum(count for count, _ in read)
    average = sum(count * sure for count, sure in read) / total if total else 100.0
    if average < PHOTO_UNSURE:
        doc.pages[-1].flags.append("ocr_short_for_ink")
        doc.pages[-1].coverage["status"] = "partial"
        doc.unread.append(Unread(scope="page", reason="ocr_short_for_ink", page=index,
                                 detail=f"a photo that is hard to read: its words average a confidence of {average:.0f}"))


def _misread_tables(blocks, unread) -> bool:
    """Whether the ordinary reading of a page reports enough table cells it knows it misread. One or two in a good table are
    no reason to read it another way: short cells get lost there."""
    misread = sum(entry.reason in MISREAD_CELLS for entry in unread)
    filled = sum(bool(cell.text.strip()) for block in blocks if block.kind == "table" for row in block.cells or () for cell in row)
    return misread >= MISREAD_CELLS_MIN or 0 < misread >= MISREAD_CELLS_SHARE * filled


STACKED_FIGURES = 3  # a cell with this many figures, ...
STACKED_SHARE = 0.8  # ... which are this share of its words, holds a column's figures from several rows of print, ...
STACKED_CELLS = 2  # ... when this many cells of one row do
STACKED_LETTERS = 0.9  # of the first reading's letters and digits, as many has the number sheet that takes its place


def _rows_stacked(block) -> bool:
    """Whether a table that is no number sheet has several rows of print in one of its rows. One full cell alone can be a
    list, and in a timetable a cell has hours among its words."""
    from heocr.pdf.numeric_grid import _number

    def stacked(cell):
        words = cell.text.split()
        figures = sum(map(_number, words))
        return figures >= max(STACKED_FIGURES, STACKED_SHARE * len(words))

    return block.kind == "table" and "ocr_numeric_grid" not in block.flags and any(
        sum(map(stacked, row)) >= STACKED_CELLS for row in block.cells or ())


def _read_stacked_table_as_sheet(doc: Document, index: int, page, width, height, page_class, signals, text: PageText, flags,
                                 rendered, turn, first: tuple[int, int, int]) -> bool:
    """A page whose only table came out with several rows of print in one of its rows is read as one number sheet too. The sheet
    stays when it has more rows, none of them stacked, and nearly all the letters and digits. Returns whether it stayed."""
    first_block, first_unread, first_page = first
    stacked = [block for block in doc.blocks[first_block:] if _rows_stacked(block)]
    if (not stacked or sum(block.kind == "table" for block in doc.blocks[first_block:]) > 1  # they would be one sheet
            or not (doc._ocr_settings or {}).get("auto_numeric") or doc._hybrid or doc._handwriting or time_up(doc)
            or len(doc.pages) != first_page + 1 or doc.pages[-1].route != "ocr"
            or any(key in doc.pages[-1].signals for key in BOX_SIGNALS)):  # the sheet would lose the boxes
        return False
    from heocr.ocr.table_turns import numeric_turn

    engine = engine_for(doc)
    if rendered is None and page is not None:
        rendered = _render(page)
    if engine is None or rendered is None:
        return False
    image, scale = rendered
    signals, flags = dict(signals), list(flags)
    if scale * 72 < RENDER_DPI and page is not None and "render_dpi_reduced" not in flags:
        flags.append("render_dpi_reduced")
    degrees = numeric_turn(engine, image, round(72 * scale), lambda: time_up(doc))
    if degrees is None:  # the way the first reading had the page
        degrees = int(doc.pages[-1].signals.get("ocr_page_turn_degrees") or 0)
    if degrees:
        image = orientation.turned(image, degrees)
        flags.append("ocr_page_turned")
        signals["ocr_page_turn_degrees"] = degrees
    table, = stacked
    ordinary = doc.blocks[first_block:], doc.unread[first_unread:], doc.pages[first_page:]
    options = dict(doc.options["ocr"])
    del doc.blocks[first_block:], doc.unread[first_unread:], doc.pages[first_page:]
    if _numeric_sheet(doc, index, engine, image, scale, width, height, page_class, signals, text, flags, degrees, True,
                      stacked=table.direction or ("rtl" if doc._rtl else "ltr")):
        blocks = doc.blocks[first_block:]
        sheet, = [block for block in blocks if block.kind == "table"]
        if (len(sheet.cells) > len(table.cells) and not _rows_stacked(replace(sheet, flags=[]))
                and _all_letters(blocks) >= STACKED_LETTERS * _all_letters(ordinary[0])):
            doc.pages[-1].flags.append("ocr_sheet_for_stacked_rows")
            return True
    doc.blocks[first_block:], doc.unread[first_unread:], doc.pages[first_page:] = ordinary
    doc.options["ocr"].clear()
    doc.options["ocr"].update(options)
    return False


SCAN_CELLS_WHOLE = 0.97  # of rows times columns: as many closed cells has a scan's table whose cells the pieces are put into
RULED_KEPT = 0.9  # of the filled cells of tables drawn with lines, as many has a reading that may take the place of another


def _ruled_cells(blocks) -> int:
    """How many filled cells stand in rows of tables whose lines close off each cell. They say which words are a cell and which
    cells a row. A reading without them takes cells of several lines apart, which is worse than a few misread cells."""
    return sum(filled for block in blocks if block.kind == "table" and not {"unruled_table", "table_horizontal_rules"} & set(block.flags)
               for row in block.cells or () if (filled := sum(bool(cell.text.strip()) for cell in row)) >= 2)


def _joins_tables(blocks, others) -> bool:
    """Whether a table of ``blocks`` goes over two tables that stand beside each other in the other reading of the page: the
    columns of a page, each with a table of its own, would be one table with two unrelated rows in each of its rows."""
    boxes = [block.bbox for block in others if block.kind == "table" and block.bbox]
    pairs = [(a, b) for a in boxes for b in boxes if a[2] <= b[0] and min(a[3], b[3]) > max(a[1], b[1])]
    return any(box[0] < (a[0] + a[2]) / 2 and (b[0] + b[2]) / 2 < box[2] and min(box[3], a[3], b[3]) > max(box[1], a[1], b[1])
               for block in blocks if block.kind == "table" and (box := block.bbox) for a, b in pairs)


def _left_unread(record: Page) -> bool:
    """Whether the ordinary reading itself says that it found no text on the page, or too little for the page's ink."""
    return bool({"ocr_found_no_text", "ocr_short_for_ink"} & set(record.flags))


def _read_misread_tables_by_pieces(doc: Document, index: int, page, width, height, page_class, signals, text: PageText, flags,
                                   rendered, turn, first: tuple[int, int, int], *, select_line_reader=None) -> None:
    """A page whose table cells the ordinary reading flags as misread, or whose unruled table it read column by column, is read
    piece by piece too, and that reading replaces it unless the ordinary one has clearly more sure letters. A page that reads
    well is never touched. So is a PDF page the ordinary reading left unread, or short for its ink: print on a painted or
    photographed ground, in a picture that is only part of the page (``_photo_in_pdf`` takes whole-page photos). There the
    pieces must read clearly more, not nearly as much. Figures in its tables that no second reading bears out are flagged: they look as sure as the rest."""
    first_block, first_unread, first_page = first
    if (len(doc.pages) != first_page + 1 or doc.pages[-1].route != "ocr" or not _reads_photos(doc)
            or any(key in doc.pages[-1].signals for key in BOX_SIGNALS)):  # the other reading would lose them
        return
    # A scan with hidden text is no phone photo: where it was read, the pieces lost points and mixed columns. They stay the
    # way out for one that was not.
    hidden_scan = page_class == "T5" and signals.get("invisible_share", 0.0) >= INVISIBLE_SHARE
    # Short lists that stand beside each other in two columns of text look like a table read column by column. Where the page
    # was just found to have such columns, they are no reason to read it another way.
    in_columns = "ocr_columns_no_table" in doc.pages[-1].flags
    misread = not hidden_scan and (_misread_tables(doc.blocks[first_block:], doc.unread[first_unread:])
                                   or not in_columns and columns_apart(doc.blocks[first_block:]))
    whole_page = signals.get("images") == 1 and signals.get("image_coverage", 0.0) >= PAGE_IMAGE  # _photo_in_pdf has judged it
    unread = page is not None and not whole_page and _left_unread(doc.pages[-1]) and "few_text_marks" not in signals
    if not (misread or unread) or time_up(doc):
        return
    ordinary = doc.blocks[first_block:], doc.unread[first_unread:], doc.pages[first_page:]
    del doc.blocks[first_block:], doc.unread[first_unread:], doc.pages[first_page:]
    if rendered is None:
        rendered = _render(page) if page is not None else None
        if rendered is None:
            doc.blocks[first_block:], doc.unread[first_unread:], doc.pages[first_page:] = ordinary
            return
        if rendered[1] * 72 < RENDER_DPI:
            flags = flags + ["render_dpi_reduced"]
    sure, _ = _ocr_photo_pieces(doc, index, width, height, page_class, signals, text, flags, rendered, turn, confirm=True,
                                select_line_reader=select_line_reader)
    letters = _sure_letters(doc.blocks[first_block:]) if sure is not None else 0
    as_good = misread and letters * PIECES_ON_SCANS_AGAINST >= _sure_letters(ordinary[0])
    fuller = unread and letters >= max(PLAIN_REREAD_MIN, PLAIN_REREAD_TIMES * _sure_letters(ordinary[0]))
    if hidden_scan and fuller:  # faint or pointed print seldom counts as sure: the pieces must also read clearly more of it in all
        fuller = _all_letters(doc.blocks[first_block:]) >= PIECES_ON_SCANS_AGAINST * _all_letters(ordinary[0])
    if (sure is not None and sure >= PIECES_MIN_CONFIDENCE and (as_good or fuller)
            and rows_apart(doc.blocks[first_block:]) <= rows_apart(ordinary[0])
            and not _joins_tables(doc.blocks[first_block:], ordinary[0])
            and _ruled_cells(doc.blocks[first_block:]) >= RULED_KEPT * _ruled_cells(ordinary[0])):
        record = doc.pages[-1]
        record.flags.append("ocr_pieces_for_misread_tables" if as_good else "ocr_pieces_for_unread_page")
        if doc.options.get("check_numbers", "suspect") and rendered[1] * 72 < ocrretryfigures.RETRY_DPI:
            body = doc.blocks[first_block:]
            changes, difference = ocrretryfigures.keep_figures(ordinary[0], body)
            if changes:
                record.coverage["chars_ocr"] += difference
                record.signals["ocr_scan_figures_retained"] = changes
                unconfirmed = _unconfirmed_figures(body)
                if unconfirmed:
                    record.signals["ocr_table_figures_unconfirmed"] = unconfirmed
                else:
                    record.signals.pop("ocr_table_figures_unconfirmed", None)
                    record.flags[:] = [flag for flag in record.flags if flag != UNCONFIRMED]
        return
    del doc.blocks[first_block:], doc.unread[first_unread:], doc.pages[first_page:]
    doc.blocks[first_block:], doc.unread[first_unread:], doc.pages[first_page:] = ordinary


def _ocr_page_ordinary(doc: Document, index: int, page, width, height, page_class, signals, text: PageText, flags,
                       rendered=None, *, turn=None, **options) -> _LateScanRows | None:
    """Read the page, with a plain reread when mostly unread, and keep the selected reading's row proposals."""
    first_block, first_unread, first_page = len(doc.blocks), len(doc.unread), len(doc.pages)
    if (turn is None and (doc._ocr_settings or {}).get("table_turns") and not doc._photo
            and doc._hybrid is None and doc._handwriting is None and not time_up(doc)):
        from heocr.ocr.table_turns import table_turn

        engine = engine_for(doc)
        if engine is not None:
            if rendered is None:
                rendered = _render(page)
                if rendered[1] * 72 < RENDER_DPI:
                    flags = flags + ["render_dpi_reduced"]
            image, scale = rendered
            degrees = table_turn(engine, image, round(72 * scale), lambda: time_up(doc))
            if degrees:
                turn = degrees, orientation.turned(image, degrees), None
    late_rows = _ocr_page_once(doc, index, page, width, height, page_class, signals, text, flags, rendered, turn=turn, **options)
    if (len(doc.pages) != first_page + 1 or doc.pages[-1].route != "ocr" or not _ordinary_reading(doc)
            or not _mostly_unread(doc.pages[-1], doc.unread[first_unread:]) or "few_text_marks" in signals or time_up(doc)):
        return late_rows
    image, scale = rendered if rendered is not None else _render(page)
    size = image.size
    if turn is not None:
        image, flags = turn[1], flags + ["ocr_page_turned"]
    if _plain_reread(doc, index, (image, scale), list(flags), first_block, first_unread):
        if turn is not None:
            _unquarter_records(doc, first_block, first_unread, index, turn[0], (size[0] / scale, size[1] / scale))
        return None
    return late_rows


PIECES_MIN_CONFIDENCE = 60.0  # a reading by pieces whose words average less only replaces an ordinary one whose rows stand on end
PIECES_SURE = 85.0  # a photo read piece by piece whose words average less is read the ordinary way too ...
PIECES_AGAINST = 1.05  # ... and that reading is taken when it has more than this many times the sure letters, ...
PIECES_HALF_SURE = 70.0  # ... a block's letters counting by how surely its words were read, ...
ON_END = 0.5  # ... or when this share of its letters stand in lines on end and fewer of the pieces' do
POINTED_PIECES_MIN_CONFIDENCE = 30.0  # the same for the pointed model: on 180 TRAIN photos (tilt x defocus) its pieces averaged 35.3-84.3; every gate 0-35 kept the same readings, none worse
POINTED_PIECES_AGAINST = 2.0  # the same for the pointed model: on the same TRAIN photos any factor 1.5-4 kept one more pieces reading (letters CER 72.5 -> 0.6), none worse
PIECES_ON_SCANS_AGAINST = 1.25  # a page the ordinary reading misread tables of, read piece by piece: that reading stays unless the ordinary has this many times its sure letters
MISREAD_CELLS = ("table_cell_garbled", "table_cell_not_a_number")  # the ordinary reading's own entries for table cells it knows it misread
MISREAD_CELLS_MIN, MISREAD_CELLS_SHARE = 4, 0.08  # a page with this many of them, or this share of its filled cells, is read piece by piece
PHOTO_UNSURE = 70.0  # a photo whose words average less carries a warning
PIECES_PARAGRAPH = 0.8  # line heights of space between two lines start a new block
BANDED_RUNNING = 1 / 3  # of a table whose rows stand apart by white space, at most, is in columns of running text


def _reads_photos(doc: Document) -> bool:
    return bool((doc._ocr_settings or {}).get("photo_pieces")) and doc._rtl and _ordinary_reading(doc)


PAPERS = ((595.3, 841.9), (612.0, 792.0), (612.0, 1008.0), (841.9, 1190.6), (419.5, 595.3))  # points: A4, Letter, Legal, A3, A5
PAPER_NEAR = 0.03  # of each side: an image this near a paper's size, at the resolution it names, is that paper
SCANNER_DPI = 100.0  # a scanner names its resolution, at least this


def _scanned(signals, flags, width, height) -> bool:
    """Whether an image file says that it comes from a scanner: at the resolution it names it is a sheet of paper, or it is a
    PNG or TIFF, which no camera saves."""
    if "dpi_assumed" in flags or (signals.get("dpi") or 0.0) < SCANNER_DPI:
        return False
    short, long = sorted((width, height))
    return (signals.get("image_format") in ("png", "tiff")
            or any(abs(short / a - 1) <= PAPER_NEAR and abs(long / b - 1) <= PAPER_NEAR for a, b in PAPERS))


def _taken_by_camera(image, signals, flags, width, height) -> bool:
    """Whether an image file is a photo: by its light, or a JPEG that names no resolution. A scanner writes one; a chat or
    scanning app on a phone, which may also clean the paper to white, does not. A scan whose paper has tinted parts is uneven
    too, but in even tones."""
    if signals.get("image_format") == "jpeg" and "dpi_assumed" in flags:
        return True
    return is_photo(image) and not (_scanned(signals, flags, width, height) and in_flat_tones(image))


STRAIGHT_ROWS, STRAIGHT_WIDTH = 3, 0.3  # a grid has this many rows and this share of the page's width to speak for a flat page


def _ruled_straight(rendered, signals, flags) -> bool:
    """Whether the page has a table whose lines run exactly level and upright and close, on paper with one even tone. Tinted cells
    and pictures make the paper of a scan as uneven as a photo's. A camera held straight can see straight lines too, but not such
    paper."""
    if signals.get("image_format") == "jpeg" and "dpi_assumed" in flags:
        return False
    image, scale = rendered
    return one_even_tone(image) and any(len(table.rows) >= STRAIGHT_ROWS and max(len(row) for row in table.rows) >= 2
               and (table.bbox[2] - table.bbox[0]) * scale >= STRAIGHT_WIDTH * image.width for table in tables_in(image, scale))


PHOTO_PDF_PROBE_DPI = 40  # a page is looked at this small to tell whether its one image is a photo


def _photo_in_pdf(page, signals) -> tuple | None:
    """A page that is one photo, and nothing else, as ``(image, pixels per point)`` at the photo's own resolution, the way the
    photo reader gets it from an image file; None for any other page (several images, paper-white scans, no image).
    The page is rendered as displayed, so ``/Rotate`` and the crop box are applied."""
    import pypdfium2.raw as raw

    from heocr.pdf.forms import page_bounds

    if signals.get("images") != 1 or signals.get("image_coverage", 0.0) < PAGE_IMAGE:
        return None
    size = None
    for obj in page.get_objects(max_depth=8):
        if obj.type == raw.FPDF_PAGEOBJ_IMAGE:
            try:
                (pixels, (x0, y0, x1, y1)) = obj.get_px_size(), page_bounds(obj)
            except Exception:  # an image pdfium cannot describe
                return None
            if (x1 - x0) * (y1 - y0) > 0:
                size = pixels[0] * pixels[1] / ((x1 - x0) * (y1 - y0))  # pixels per square point
    if not size:
        return None
    probe = page.render(scale=_render_scale(page, PHOTO_PDF_PROBE_DPI / 72)).to_pil()
    if not is_photo(probe):
        return None
    scale = _render_scale(page, size ** 0.5)
    image = page.render(scale=scale).to_pil().convert("L")  # an image file is read in grey levels
    if not is_photo(image):
        return None
    signals["photo_in_pdf_dpi"] = round(scale * 72, 1)
    return image, scale


def _judged_by(block) -> float | None:
    """Tesseract's average confidence in a block's words, also where a line model wrote their text."""
    found = block.ocr or {}
    return found.get("mean_confidence", found.get("layout_confidence"))


def _mean_sureness(blocks) -> float:
    """Tesseract's average confidence over the blocks' letters and digits; those of a block without one count as unsure."""
    read = [(_letters_digits(block.text if block.kind != "table" else " ".join(cell.text for row in block.cells for cell in row)),
             _judged_by(block) or 0) for block in blocks]
    letters = sum(count for count, _ in read)
    return sum(count * sure for count, sure in read) / letters if letters else 0.0


def _sure_letters(blocks) -> int:
    """The letters and digits of the blocks whose words average ``PLAIN_REREAD_SURE`` or more."""
    return sum(_letters_digits(block.text if block.kind != "table" else " ".join(cell.text for row in block.cells for cell in row))
               for block in blocks if (_judged_by(block) or 0) >= PLAIN_REREAD_SURE)


def _on_end(blocks) -> float:
    """The share of the letters read that stand in lines taller than they are long. Hebrew is not set on end: faint or thin
    type that Tesseract's page layout breaks into specks comes out as rows standing across the printed lines."""
    lines = [line for block in blocks for line in block.lines or () if line.bbox]
    total = sum(_letters_digits(line.text) for line in lines)
    return sum(_letters_digits(line.text) for line in lines if line.bbox[3] - line.bbox[1] > line.bbox[2] - line.bbox[0]) / total if total else 0.0


def _all_letters(blocks) -> int:
    """The letters and digits of the blocks, however surely they were read."""
    return sum(_letters_digits(block.text if block.kind != "table" else " ".join(cell.text for row in block.cells for cell in row))
               for block in blocks)


def _letters_by_sureness(blocks) -> float:
    """``_sure_letters`` without its step: a block averaging ``PIECES_HALF_SURE`` counts half, and 10 more or less count all or
    nothing. A photo can be one or two large blocks, and one of them just under a limit would count for nothing."""
    return sum(_letters_digits(block.text if block.kind != "table" else " ".join(cell.text for row in block.cells for cell in row))
               * min(1.0, max(0.0, ((_judged_by(block) or 0) - PIECES_HALF_SURE + 10) / 20)) for block in blocks)


def _photo_count(doc: Document):
    """What ``hardphoto.read`` asks before it reads. The few lines it reads on trial are a look at the page, not its lines."""
    from heocr.ocr.hardphoto import TRIED

    return lambda total: progress.lines(doc, total) if total > TRIED else progress.stage(doc, "ocr")


def _ocr_photo_pieces(doc: Document, index: int, width, height, page_class, signals, text: PageText, flags, rendered, turn,
                      *, confirm: bool = False, drop: bool = False, select_line_reader=None) -> tuple:
    """Read a photo piece by piece: the average confidence of its words, or None when it could not be read so, and the turn the
    page is to be read in from here on (``turn``, or the one found here). ``confirm``: look at every figure in its short lines
    again, and flag those in tables that are not borne out. ``drop``: a table cell of one or two digits that is not stays empty."""
    from heocr.ocr import flatsheet, hardphoto, pieces as found, ruledcells, wayup

    engine = engine_for(doc)
    if engine is None or engine.psm != 3 or not hasattr(engine, "recognize_batch"):
        return None, turn
    detector = found.detector_for(doc)
    if detector is None or time_up(doc):
        return None, turn
    (image, scale), flags = rendered, list(flags)
    size = image.size[0] / scale, image.size[1] / scale
    if turn is not None:
        image, flags = turn[1], flags + ["ocr_page_turned"]
    pieces = detector.find(image)
    if not pieces:
        return None, turn
    dpi = round(scale * 72)
    engine.hebrew_page = True
    progress.stage(doc, "ocr")
    try:
        if turn is None and (doc._ocr_settings or {}).get("try_turns"):
            degrees, image, pieces = found.stand(
                engine, image, pieces, detector.find, lambda cuts: wayup.vote(cuts, components=doc.components)
            )
            if degrees:
                turn = degrees, image, None
                flags = flags + ["ocr_page_turned"]
        if not pieces or not found.upright(pieces):
            return None, turn
        count = _photo_count(doc)
        batches = engine
        if doc._photo and doc._layer_lines is not None and type(engine) is Tesseract:
            batches = _PhotoBatches(engine, doc._layer_lines)

        def reading(image, pieces):
            ruled = ruledcells.find(image.convert("L"), pieces) if OCR_TABLE_ROWS else None
            if ruled is not None and not doc._photo:
                # The ordinary reading of a scan has its own grid. Where a pale line has gaps, cells run together here.
                ruled.grids = [grid for grid in ruled.grids if len(grid.places) >= SCAN_CELLS_WHOLE * grid.rows * grid.columns]
                ruled = ruled if ruled.grids else None
            if ruled is not None:
                pieces = ruledcells.cut_at_lines(ruled, pieces)
            pieces = found.cut_apart(image, pieces)
            # Keep the leans with the reading. A flattened page has its own pieces and leans.
            slopes = hardphoto.leans(image.convert("L"), pieces)
            read = hardphoto.read(batches, image, pieces, RENDER_DPI, more=lambda: not time_up(doc), count=count, slopes=slopes)
            return ruled, pieces, read, slopes

        ruled, pieces, read, slopes = reading(image, pieces)
        sheet = None
        if (doc._photo and not time_up(doc) and flatsheet.may_bend(pieces) and (flattener := flatsheet.flattener_for(doc)) is not None
                and (flat := flattener.flat(image)) is not None):
            # A sheet that bends is read flat too, and the surer reading stays: where its lines were found as it lies, that is often it.
            flat_pieces, other = detector.find(flat.image), None
            if flat_pieces and not time_up(doc):
                try:
                    other = reading(flat.image, flat_pieces)
                except OcrUnavailable:
                    pass  # the first reading stands
            if other is not None and flatsheet.sure_text(line for line, _ in other[2]) > flatsheet.SURER * flatsheet.sure_text(line for line, _ in read):
                sheet, image = flat, flat.image
                ruled, pieces, read, slopes = other
    except OcrUnavailable:
        return None, turn
    result = OcrResult([line for line, _ in read])
    if not result.words:  # a reading Tesseract is unsure of is still kept aside: the ordinary one can be worse yet
        return None, turn
    if select_line_reader is not None and routes.pending(doc):
        last_page = index + 1 >= min(doc.page_count or index + 1, doc._max_pages)
        if routes.observe(doc, image, result, dpi, last_page=last_page):
            engine = engine_for(doc)
            if engine is None:
                return None, turn
            engine.hebrew_page = True
            try:
                read = hardphoto.read(engine, image, pieces, RENDER_DPI, more=lambda: not time_up(doc), count=count, slopes=slopes)
            except OcrUnavailable:
                return None, turn
            result = OcrResult([line for line, _ in read])
            if not result.words:
                return None, turn
    progress.stage(doc, "ocr")  # its brackets and figures once more
    gray = image.convert("L")
    boxes = _bracket_boxes(gray, read, pieces, slopes)
    numbers = _ocr_number_engine(doc)
    number_words = None
    if numbers is not None and numbers is not engine:
        if doc._deadline is None:
            _number_words_ahead(numbers, gray, result, dpi)
        number_words = _reread_number_words(numbers, gray, result, dpi,
                                            protect_short=confirm and not doc._photo and dpi < ocrretryfigures.RETRY_DPI)
        forget_ahead(numbers)
    if confirm:
        (lone.settle_lines if drop else lone.confirm_lines)(engine, gray, result.lines, lambda: number_model_for(doc))
    sure = result.mean_confidence
    if select_line_reader is not None:
        signals = dict(signals)
        select_line_reader(engine, signals)
    pointed_probe = photo_reader = None
    # Raised numbers: a grey page of a scanned book is read this way too. A camera's own picture keeps what it has: its small ink is too soft.
    # ``numbers`` is None for a photo by default; these marks have no first reading that a second one could spoil.
    digits, grey_scan = numbers, signals.get("image_format") != "jpeg"
    if digits is None and grey_scan and doc._ocr_numbers and doc.options.get("check_numbers", "suspect"):
        digits = number_model_for(doc)
    if doc._photo and doc._crnn is None:
        if getattr(doc, "_pointed_pass", False):  # a photo of pointed print keeps the pointed reader
            from heocr.ocr import crnn

            marked, pointed_probe = crnn.pointed_pieces(doc, image, pieces, read)
        if pointed_probe is None and (photo_reader := _photo_line_reader(doc, engine)) is not None:
            doc._crnn = photo_reader  # for the pieces only: put away below
            signals = {name: value for name, value in signals.items() if name != "ocr_line_reader_refused"}
    if pointed_probe is not None:
        read = marked
        result = OcrResult([line for line, _ in read])
    elif _line_model_reads(doc):
        from heocr.ocr import crnn

        if grey_scan:
            _raised_numbers(doc, gray, result.lines, digits, engine)
        noted = {i: line.raised for line, i in read if line.raised}
        read = crnn.read_pieces(doc, image, pieces, read, scale)
        result = OcrResult([line for line, _ in read])
        for line, i in read:
            line.raised = noted.get(i, ())
    elif getattr(doc, "_pointed_pass", False):  # the default model: the pointed line reader reads the pieces' lines where marks appear
        from heocr.ocr import crnn

        read, pointed_probe = crnn.pointed_pieces(doc, image, pieces, read)
        if pointed_probe is not None:
            result = OcrResult([line for line, _ in read])
    if grey_scan and pointed_probe is None and not _line_model_reads(doc):
        _raised_numbers(doc, gray, result.lines, digits, engine)
    first_block, first_unread = len(doc.blocks), len(doc.unread)
    progress.stage(doc, "order")  # minutes, on a newspaper page
    characters, has_tables, foot_moved = _pieces_to_blocks(doc, index, engine, read, pieces, scale, image.width, ruled, image=image)
    if _line_model_reads(doc):
        crnn.mark_blocks(doc, doc.blocks[first_block:])
    if photo_reader is not None:
        from heocr.handwriting_page import PRINT_SURE

        doc._crnn = None
        signals = {**signals, PRINT_SURE: _print_sure(doc.blocks[first_block:])}
    if confirm:
        _table_arithmetic(doc.blocks[first_block:])
    if drop:
        characters -= _drop_short_figures(doc, index, first_block)
    # Ink says little about a photo: the desk, shadows and the paper's shading are dark too. What counts here is the text the
    # detector found and the reader could not read. The ink still decides, as before, whether other turns are looked at.
    unread = found.unread_share(pieces, read)
    short = unread >= found.UNREAD_SHARE
    ink_short, outside = short_for_ink(gray, result)
    signals = {**signals, "render_dpi": round(scale * 72, 1), "ocr_pieces": len(pieces)}
    if boxes:
        signals["ocr_bracket_boxes"] = boxes
    if pointed_probe is not None:
        signals["ocr_pointed_lines"] = pointed_probe
    restored = sum(line.word_order_restored for line in result.lines)
    if restored:
        signals["ocr_word_order_lines"] = restored
    if sheet is not None:
        flags = flags + ["ocr_sheet_flattened"]

        def from_flat(box):
            return [v / scale for v in sheet.box_back([v * scale for v in box])]

        _move_records(doc, first_block, first_unread, index, from_flat)
        _move_crnn_numbers(doc.blocks[first_block:], from_flat)
    if turn is not None:
        signals["ocr_page_turn_degrees"] = turn[0]
        _unquarter_records(doc, first_block, first_unread, index, turn[0], size)
        _move_crnn_numbers(doc.blocks[first_block:], lambda box: orientation.box_before_turn(box, turn[0], size))
    flags = flags + ["ocr_photo_pieces"] + (["unruled_tables"] if has_tables else []) + (["ocr_short_for_ink"] if short else [])
    if foot_moved:
        flags = flags + ["ocr_page_foot_last"]
    if has_tables and toc_tables_to_lists(doc.blocks, first_block):
        flags = flags + ["ocr_contents_as_list"]
    unconfirmed = _unconfirmed_figures(doc.blocks[first_block:])
    if unconfirmed:
        signals["ocr_table_figures_unconfirmed"] = unconfirmed
        flags.append(UNCONFIRMED)
    if short:
        doc.unread.append(Unread(scope="page", reason="ocr_short_for_ink", page=index,
                                 detail=f"{unread:.0%} of the text found on the photo, by length, gave no words or only doubtful ones"))
    doc.pages.append(Page(index, width, height, page_class, "ocr", signals,
                          {"chars_total": text.chars_total, "chars_read": 0, "chars_ocr": characters, "pieces_unread_share": unread,
                           **({"number_words_reread": number_words[0], "number_words_replaced": number_words[1]} if number_words else {}),
                           "status": "partial" if short else "ocr"}, flags,
                          ink_unread=ink_short and round(outside, 2) >= PLAIN_REREAD_INK))
    return sure, turn


def _raised_numbers(doc: Document, gray, lines, numbers, engine) -> None:
    """Keep candidates on their lines. Layout and all other repairs must see the original reading."""
    if (not doc._rtl or not doc.options.get("repairs", True) or getattr(numbers, "lang", "") != "eng" or numbers is engine
            or (doc._ocr_settings or {}).get("capture_type") in ("phone", "iphone", "pixel")
            or doc._handwriting or time_up(doc)):
        return
    from heocr.ocr import note_marks

    try:
        for k, raised in note_marks.look(gray, lines, numbers, engine, stop=lambda: time_up(doc)).items():
            lines[k].raised = tuple(raised)
    except OcrUnavailable:
        return


def _move_crnn_numbers(blocks, move) -> None:
    for entry in (entry for block in blocks for entry in (block.checks or {}).get("number_readings") or ()):
        if entry.get("second_model") == "crnn":
            entry["bbox"] = [round(v, 2) for v in move(entry["bbox"])]


def _unconfirmed_figures(blocks) -> int:
    return sum(UNCONFIRMED in item.flags for block in blocks if UNCONFIRMED in block.flags
               for item in (block.lines or [cell for row in block.cells or () for cell in row]))


SHORT_FIGURE = re.compile(r"[.,:;|']{0,2}\d{1,2}[.,:;|']{0,2}")  # a cell with one or two digits, and loose marks at most


def _drop_short_figures(doc: Document, index: int, first_block: int) -> int:
    """Empty the table cells of one or two digits that no second reading bore out, and say in ``unread`` where they are and what
    was read. On a photo such a figure is read wrong far more often than a longer one, and nothing about it looks wrong.
    Returns the characters taken out."""
    taken = 0
    for block in doc.blocks[first_block:]:
        if block.kind != "table" or UNCONFIRMED not in block.flags:
            continue
        for r, row in enumerate(block.cells):
            for c, cell in enumerate(row):
                if UNCONFIRMED in cell.flags and SHORT_FIGURE.fullmatch(cell.text.strip()):
                    doc.unread.append(Unread(scope="block", reason="table_figure_unconfirmed", page=index, bbox=cell.bbox or block.bbox,
                                             detail=f"row {r}, column {c}: read as {cell.text.strip()!r}, and no second reading bore it out"))
                    taken += sum(not ch.isspace() for ch in cell.text)
                    cell.text = ""
    return taken


ARITHMETIC_CLEARS = True  # a row of a price list that multiplies up loses the flag of its figures


def _table_arithmetic(blocks) -> None:
    """Flag the figures of a price list's row that does not multiply up, though its other rows do (``heocr.ocr.rowsums``), and
    clear those of a row that does."""
    for block in blocks:
        if block.kind != "table" and "ocr_rows" not in block.flags:
            continue
        rows = block.cells if block.kind == "table" else [[line] for line in block.lines]
        verdict = rowsums.judge([" ".join(item.text for item in row) for row in rows])
        if not verdict:
            continue
        doubtful = [entry for entry in (block.checks or {}).get("figures_unconfirmed", ()) if verdict.get(entry["line"]) is None]
        for n, right in sorted(verdict.items()):
            for item in rows[n]:
                words = [word for word in item.text.split() if any(ch.isdigit() for ch in word)]
                if words and not right and UNCONFIRMED not in item.flags:
                    item.flags.append(UNCONFIRMED)
                elif right and ARITHMETIC_CLEARS and UNCONFIRMED in item.flags:
                    item.flags.remove(UNCONFIRMED)
                if block.kind != "table" and UNCONFIRMED in item.flags:
                    doubtful += [{"line": n, "text": word} for word in words]
        if block.kind != "table":
            block.checks = {**(block.checks or {}), "figures_unconfirmed": sorted(doubtful, key=lambda entry: entry["line"])}
            if not doubtful:
                del block.checks["figures_unconfirmed"]
                block.checks = block.checks or None
        block.flags = [flag for flag in block.flags if flag != UNCONFIRMED]
        if any(UNCONFIRMED in item.flags for row in rows for item in row):
            block.flags.append(UNCONFIRMED)


def _bracket_boxes(gray, read, pieces, slopes) -> int:
    """The boxes printed as "[X]" and "[ ]" among the pieces, put into their lines by the ink between the brackets."""
    from heocr.ocr import bracketcells, hardphoto
    from heocr.ocr.bracketboxes import bracket_boxes

    def crop(i):
        return hardphoto.straightened(gray, pieces[i], lean=slopes[i])

    return bracketcells.settle(read, pieces, crop, bracket_boxes)


def _notes_beside(block, doc: Document):
    """A photo's block of rows with the notes in its margin put together, each before or after the item it stands beside
    (``heocr.ocr.beside``), and whether there were any. Read row by row, every line of a note came between two of the text."""
    lines = [line for row in block for line in row]
    items = beside.in_items(lines, doc._rtl) if doc._photo and doc._rtl and any(len(row) > 1 for row in block) else None
    if items is None:
        return block, False
    rows: list[list] = []
    for line in items:
        last = rows[-1][-1] if rows else None
        level = last is not None and abs(line.bbox[1] + line.bbox[3] - last.bbox[1] - last.bbox[3]) <= min(line.bbox[3] - line.bbox[1], last.bbox[3] - last.bbox[1])
        if level and line.paragraph == last.paragraph:
            rows[-1].append(line)  # an item's number and its first line
        else:
            rows.append([line])
    return rows, True


def _closed_tables(ruled, read, pieces, rtl: bool) -> list[TableRows]:
    """The tables of a photo whose cells ruling lines close off, with the levelled lines that lie in each cell."""
    from heocr.ocr import pieces as found
    from heocr.pdf.ocrrows import Piece

    tables, taken = [], set()
    for grid in ruled.grids:
        held: dict[tuple[int, int], list] = {}
        for line, i in read:
            if id(line) not in taken and line.words and (place := ruled.place(grid, pieces[i])) is not None:
                held.setdefault(place, []).append([*line.bbox, line])
        if len({row for row, _ in held}) < 2 or len({column for _, column in held}) < 2:
            continue  # a frame around some text
        rows: list[list[list]] = [[[] for _ in range(grid.columns)] for _ in range(grid.rows)]
        lines = []
        for (row, column), boxes in held.items():
            for parts in found._rows(boxes):
                joined = [box[4] for box in (parts if rtl else parts[::-1])]
                line = joined[0] if len(joined) == 1 else _one_line(joined, 0)
                lines.append(line)
                rows[row][grid.columns - 1 - column if rtl else column].append(Piece(line, line.words))
        before = [[list(cell) for cell in row] for row in rows]
        made = split_tall_rows(rows)
        spans, ragged = widen_figure_columns(rows, made, rtl) if made else ({}, False)
        if ragged:  # figures several to a cell that do not split into columns: the rows alone would not help
            rows[:] = before
            spans = {}
        tables.append(TableRows(rows, lines, closed=True, spans=spans, taken={id(box[4]) for boxes in held.values() for box in boxes}))
        taken |= tables[-1].taken
    return tables


def _meet(a, b) -> bool:
    return min(a[2], b[2]) > max(a[0], b[0]) and min(a[3], b[3]) > max(a[1], b[1])


def _banded_tables(lines, lean: float, rtl: bool) -> list[TableRows]:
    """The tables of a photo whose rows are bands of text with white between them, with the lines that lie in each cell."""
    from heocr.ocr import bandedcells
    from heocr.pdf.ocrrows import Piece

    return [TableRows([[[Piece(box[4], box[5] if len(box) > 5 else box[4].words) for box in cell] for cell in (row[::-1] if rtl else row)] for row in table.rows],
                      list({id(box[4]): box[4] for box in table.boxes}.values()), taken={id(box[4]) for box in table.boxes})
            for table in bandedcells.find([[*line.bbox, line] for line in lines if line.words], lean)]


def _pieces_to_blocks(doc: Document, index: int, engine, read, pieces, scale: float, width: int, ruled=None, *,
                      image=None) -> tuple[int, bool, bool]:
    """The pieces' lines as blocks in reading order, tables in rows. Returns the characters, whether there are unruled tables and
    whether the row at the page's foot was moved to the end.
    ``image``, the page the pieces were found on, gives the rules between columns of verse, which are no table."""
    from heocr.ocr import pieces as found
    from heocr.ocr.signatories import order_signatories

    level = found.Level(pieces)
    on_page = {id(item): item.bbox for line, _ in read for item in (line, *line.words)}

    def place(boxes):  # rows are found where the page's rows are level; the record keeps boxes on the page
        for line, i in read:
            x0, y0, x1, y1 = boxes[i]
            for word in line.words:
                word.bbox = [on_page[id(word)][0], y0, on_page[id(word)][2], y1]
            line.bbox = [x0, y0, x1, y1]

    place(level.boxes)
    closed = _closed_tables(ruled, read, pieces, doc._rtl) if ruled is not None else []
    in_cells = {number for table in closed for number in table.taken}
    lines = [line for line, _ in read if id(line) not in in_cells]
    rules = None
    if image is not None:
        found_rules = []

        def rules():
            if not found_rules:
                found_rules.append(image_rulings(image, scale))
            return found_rules[0]
    if doc._photo and OCR_TABLE_ROWS:
        columns = {id(line) for line in found.running_columns([[*line.bbox, line] for line in lines], doc._rtl, level.lean)}
        place(level.rows())
        if len(verse := verse_columns(lines, scale, doc._rtl, rules)) > 1:  # columns of verse on one leading: no banded table
            columns |= {id(line) for column in verse for line in column}
        banded = _banded_tables(lines, level.lean, doc._rtl)
        place(level.boxes)
        closed += [table for table in banded if len(table.taken & columns) <= BANDED_RUNNING * len(table.taken)
                   and not any(_meet(table.bbox, other.bbox) for other in closed)
                   and not (len(table.rows[0]) == 2 and doc._rtl and beside.in_items(table.lines) is not None)]  # notes in a margin
        in_cells = {number for table in closed for number in table.taken}
        lines = [line for line in lines if id(line) not in in_cells]
    running = {id(line) for line in found.running_columns([[*line.bbox, line] for line in lines], doc._rtl, level.lean)} if OCR_TABLE_ROWS else set()
    place(level.rows())
    columns = page_columns(lines, scale, doc._rtl) if OCR_TABLE_ROWS and not doc._photo else [lines]
    head = []
    if OCR_TABLE_ROWS and len(columns) == 1:
        columns = verse_columns(lines, scale, doc._rtl, rules, head)
    found_tables = [with_header_lines(table_rows([line for line in column if id(line) not in running], scale, doc._rtl, cell_lines=True,
                                                 rulings=rules),
                                      column, doc._rtl) if OCR_TABLE_ROWS else []
                    for column in columns]
    panels = {id(table): panel for column, tables in zip(columns, found_tables)
              for table in tables if (panel := headed_panels(table, column, doc._rtl)) is not None}
    sidebars = {}
    for tables in found_tables:
        for i, table in enumerate(tables):
            if (split := split_table_sidebar(table, scale, doc._rtl)) is not None:
                tables[i], sidebar = split
                sidebars[id(tables[i])] = sidebar
    place(level.boxes)
    found_tables[0] += closed
    in_tables = {id(line) for tables in found_tables for table in tables for line in table.lines}
    head = [line for line in head if id(line) not in in_tables]  # a running head over two columns is read before both
    parts = [[[*line.bbox, line] for line in head]] if head else []  # a table splits its page column: what is above it, the table, what is below
    for column, tables in zip(columns, found_tables):
        tables.sort(key=lambda t: t.bbox[1])
        held = {id(line) for line in head} | {id(line) for table in tables
                for line in (*(panels[id(table)].lines if id(table) in panels else table.lines), *sidebars.get(id(table), ()))}
        rest = [[*line.bbox, line] for line in column if id(line) not in held]
        for table in tables:
            middle = (table.bbox[1] + table.bbox[3]) / 2
            part = panels[id(table)] if id(table) in panels else table
            parts += [[b for b in rest if b[1] + b[3] < 2 * middle], part]
            if id(table) in sidebars:
                parts.append([[*line.bbox, line] for line in sidebars[id(table)]])
            rest = [b for b in rest if b[1] + b[3] >= 2 * middle]
        parts.append(rest)
    from heocr.ocr import ordernet

    def net_groups(part):
        # A photo's pieces are levelled and cut by the photo route, whose own order is still better there.
        return ordernet.groups(part, doc._order, level.lean) if doc._order and doc._rtl and not doc._photo else None

    ordered, number, with_notes = [], 0, False
    for part in parts:
        if isinstance(part, TableRows):
            ordered.append(part)
            continue
        out = []
        groups = ([[[line] for line in column] for column in part.columns] if isinstance(part, TextPanels)
                  else net_groups(part) or found.in_order(part, doc._rtl, level.lean))
        for block in groups:
            block, noted = _notes_beside(block, doc) if not (doc._order and not doc._photo) else (block, False)
            with_notes |= noted
            number, above = number + 1, None
            for row in block:
                top, bottom = min(line.bbox[1] for line in row), max(line.bbox[3] for line in row)
                tall = statistics.median(line.bbox[3] - line.bbox[1] for line in row)
                if above is not None and (top - above[0] > PIECES_PARAGRAPH * min(tall, above[1]) or not 0.7 < tall / above[1] < 1.4):
                    number += 1
                above = bottom, tall
                out.append((row, number))
        ordered.append(out)
    foot = None
    if doc._rtl and (doc._ocr_settings or {}).get("official_order"):
        from heocr.pdf import page_foot

        foot = page_foot.order_parts(ordered)
        ordered = foot or ordered
    for line, _ in read:
        for item in (line, *line.words):
            item.bbox = on_page[id(item)]
    for line in (line for part in ordered if not isinstance(part, TableRows) for row, _ in part for line in row):
        if id(line) not in on_page:  # put together anew beside its item: where its words are
            line.bbox = [f(word.bbox[k] for word in line.words) for k, f in ((0, min), (1, min), (2, max), (3, max))]
    characters = 0
    for part in ordered:
        if isinstance(part, TableRows):
            blocks, count = _ocr_row_tables(doc, index, engine, [part], scale)
            for block in blocks:
                block.flags.append("ocr_photo_pieces")
            doc.blocks.extend(blocks)
        else:
            count = 0
            for in_rows, group in _row_runs(part):
                joined = [_one_line(row, group[0][1] if in_rows else number) for row, number in group]
                signers = order_signatories(joined, width, captions_only=True) if in_rows and doc._rtl else None
                flags = ["ocr_photo_pieces", *(["ocr_rows"] if in_rows else []), *(["reading_order_ocr_items"] if with_notes else [])]
                if signers is not None:
                    joined = signers
                    flags.append("reading_order_ocr_signatories")
                first = len(doc.blocks)
                count += _ocr_blocks(doc, index, engine, OcrResult(joined), scale, flags=flags)
                if in_rows:
                    rows = iter(joined)
                    for block in doc.blocks[first:]:
                        doubtful = []  # a row holds several figures: the block's checks name those meant
                        for n, (record, line) in enumerate(zip(block.lines, rows)):
                            texts = [word.text for word in line.words if word.unconfirmed]
                            record.flags += [UNCONFIRMED] * bool(texts)
                            doubtful += [{"line": n, "text": text} for text in texts]
                        if doubtful:
                            block.flags.append(UNCONFIRMED)
                            block.checks = {**(block.checks or {}), "figures_unconfirmed": doubtful}
        characters += count
    return characters, any(isinstance(part, TableRows) and not part.closed for part in parts), foot is not None


UNCONFIRMED = ocrretryfigures.UNCONFIRMED  # a table, cell or row holds a figure that no second reading bore out


PIECES_CELL_GAP = 1.5  # line heights: pieces of a row this far apart are cells, not words (a word space is about a third)


def _cells(row: list[OcrLine]) -> bool:
    """Whether a row has two or more pieces with a gap between them much wider than a word space."""
    ordered = sorted(row, key=lambda line: line.bbox[0])
    height = statistics.median(line.bbox[3] - line.bbox[1] for line in row)
    return any(b.bbox[0] - a.bbox[2] > PIECES_CELL_GAP * height for a, b in zip(ordered, ordered[1:]))


def _row_runs(part: list) -> list[tuple[bool, list]]:
    """``part``'s ``(row, number)`` pairs in order, split into runs: two or more rows in a row that hold separate cells
    (the rows of a table the detector did not take for one), and the rows between them. Order is kept."""
    runs: list[tuple[bool, list]] = []
    flags = [_cells(row) for row, _ in part]
    i = 0
    while i < len(part):
        j = i
        while j < len(part) and flags[j] == flags[i]:
            j += 1
        in_rows = flags[i] and j - i >= 2
        if runs and runs[-1][0] == in_rows:
            runs[-1][1].extend(part[i:j])
        else:
            runs.append((in_rows, list(part[i:j])))
        i = j
    return runs


def _one_line(row: list[OcrLine], number: int) -> OcrLine:
    """The pieces of one row of running text as one line."""
    boxes = [line.bbox for line in row]
    return OcrLine(" ".join(line.text for line in row),
                   [min(b[0] for b in boxes), min(b[1] for b in boxes), max(b[2] for b in boxes), max(b[3] for b in boxes)],
                   [c for line in row for c in line.confidences], ("photo", str(number)), [w for line in row for w in line.words],
                   raised=row[0].raised if len(row) == 1 else (),  # alignment is local to one piece
                   numbers_replaced=sum(line.numbers_replaced for line in row),
                   number_readings=[r for line in row for r in line.number_readings],
                   word_order_restored=any(line.word_order_restored for line in row),
                   marks_turned=sum((line.marks_turned for line in row), Counter()), marks_unsure=sum(line.marks_unsure for line in row))


def _scrambled(lines) -> bool:
    """Whether many short pieces stand beside other pieces: the cells of a table that were not put in rows, read column by
    column. Their words are all there, in an order nobody can use."""
    def beside(line, other):
        height = min(line.bbox[3] - line.bbox[1], other.bbox[3] - other.bbox[1])
        return (other is not line and min(line.bbox[3], other.bbox[3]) - max(line.bbox[1], other.bbox[1]) >= 0.5 * height
                and (other.bbox[2] <= line.bbox[0] or other.bbox[0] >= line.bbox[2]))

    pieces = sum(0 < len(line.words) <= PLAIN_REREAD_PIECE and any(beside(line, other) for other in lines) for line in lines)
    return pieces > PLAIN_REREAD_PIECES * len(lines)


def _plain_reread(doc: Document, index: int, rendered, flags: list[str], first_block: int, first_unread: int) -> bool:
    """Replace the page's reading by a plain one, if that one is clearly better, and say whether it was. What stays unread
    is still reported."""
    engine = engine_for(doc)
    if engine is None or engine.psm != 3:
        return False
    image, scale = rendered
    record = doc.pages[-1]
    had = sum(_letters_digits(block.text if block.kind != "table" else " ".join(cell.text for row in block.cells for cell in row))
              for block in doc.blocks[first_block:]) - record.letters_added
    record.signals["ocr_plain_reread"] = "rejected"
    progress.stage(doc, "ocr")
    try:
        result = engine.recognize(image, dpi=PLAIN_REREAD_DPI)
    except OcrUnavailable:
        return False
    sure = sum(_letters_digits(word.text) for line in result.lines for word in line.words if word.confidence >= PLAIN_REREAD_SURE)
    if sure < max(PLAIN_REREAD_MIN, PLAIN_REREAD_TIMES * had):
        return False
    # Tesseract reads an unruled table, or one whose rules it cannot see, column by column: its cells go back in rows.
    angle = shallow_skew.estimate(image, result.lines) if not doc._photo else 0.0
    places = shallow_skew.Layout(angle, image.width / 2)
    with places.lines(result.lines):
        tables = table_rows(result.lines, scale, doc._rtl, flat=not doc._photo,
                            source_box=places.source_box if places.slope else None) if OCR_TABLE_ROWS else []
        in_tables = {id(line) for table in tables for line in table.lines}
        running = [line for line in result.lines if id(line) not in in_tables]
        if _scrambled(running):
            return False
    short, outside = short_for_ink(image.convert("L"), result)
    level_tables = _level_ocr_tables(tables, places)
    running = _split_ocr_table_paragraphs(running, tables, places, level_tables)
    line_records = _OcrLineRecords() if any(table.leading_form_words for table in tables) else None
    del doc.blocks[first_block:]
    del doc.unread[first_unread:]
    read = _ocr_blocks(doc, index, engine, OcrResult(running), scale, flags=["ocr_plain_reread"],
                       line_records=line_records, places=places)
    if tables:
        blocks, in_rows = _ocr_row_tables(doc, index, engine, tables, scale, image)
        for block in blocks:
            block.flags.append("ocr_plain_reread")
        points = shallow_skew.Layout(angle, image.width / (2 * scale))
        _place_ocr_row_tables(doc, first_block, blocks, tables, scale, points, level_tables, line_records)
        read += in_rows
    probe = None
    if _line_model_reads(doc):
        from heocr.ocr.crnn import read_page_lines

        read += read_page_lines(doc, doc.blocks[first_block:], image, scale)
        probe, doc._pointed_probe = getattr(doc, "_pointed_probe", None), None
    elif getattr(doc, "_pointed_pass", False):
        from heocr.ocr.crnn import pointed_blocks

        delta, probe = pointed_blocks(doc, doc.blocks[first_block:], image, scale)
        read += delta
    record.signals = {key: value for key, value in record.signals.items() if key not in ("deskew_degrees", "ocr_word_order_lines", *BOX_SIGNALS, "ocr_pointed_lines")}
    if probe is not None:
        record.signals["ocr_pointed_lines"] = probe
    record.signals["ocr_plain_reread"] = "kept"
    restored = sum(line.word_order_restored for line in result.lines)
    if restored:
        record.signals["ocr_word_order_lines"] = restored
    record.flags = flags + [flag for flag in record.flags if flag in _PLAIN_KEPT_FLAGS and flag not in flags] + ["ocr_plain_reread"]
    if tables:
        record.flags.append("unruled_tables")
    if short:
        record.flags.append("ocr_short_for_ink")
        doc.unread.append(Unread(scope="page", reason="ocr_short_for_ink", page=index,
                                 detail=f"{outside:.0%} of the ink lies outside every OCR line"))
    record.coverage = {"chars_total": record.coverage.get("chars_total", 0), "chars_read": 0, "chars_ocr": read,
                     "ink_outside_ocr_share": outside, "status": "partial" if short else "ocr"}
    return True


def _flag_blocks_at(doc: Document, first: int, box, flag: str) -> None:
    """Give the flag to the OCR text blocks of this reading that hold the place (points)."""
    x, y = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    for block in doc.blocks[first:]:
        if block.bbox and block.bbox[0] <= x <= block.bbox[2] and block.bbox[1] <= y <= block.bbox[3] and flag not in block.flags:
            block.flags.append(flag)


def _automatic_sheet(doc, index, engine, image, scale, width, height, page_class, signals, text, flags,
                     quarter_turn=0, route_probed=False, inked=None):
    """Try a single dense sheet without committing its turn to the ordinary fallback. ``inked`` is as in ``_numeric_sheet``."""
    from heocr.pdf.numeric_grid import candidate
    from heocr.ocr.table_turns import numeric_turn

    if not candidate(image) or time_up(doc):
        return False
    signals = dict(signals)
    if not quarter_turn and not (doc._ocr_settings or {}).get("table_turns"):
        sure: list[int] = []
        quarter_turn = numeric_turn(engine, image, round(72 * scale), lambda: time_up(doc), sure)
        doc._sheet_turn = sure[0] if sure else 0  # read by ``_ocr_page_print`` when no sheet comes of it
        if quarter_turn is None:
            return False
        if quarter_turn:
            image = orientation.turned(image, quarter_turn)
            inked = None if inked is None else orientation.turned(inked, quarter_turn)
            flags = flags + ["ocr_page_turned"]
            signals["ocr_page_turn_degrees"] = quarter_turn
    return not time_up(doc) and _numeric_sheet(
        doc, index, engine, image, scale, width, height, page_class, signals, text, flags,
        quarter_turn, route_probed, inked=inked)


def _sheet_tables(doc, result, gray, table, rtl, stacked, *, release_prose=True):
    """What a number sheet's grid holds: ``(grid, rtl, tables, named, beside, other, edge_lines)``.
    ``edge_lines`` counts only whole OCR lines released by the paragraph check.
    None when the time is up."""
    from heocr.pdf import numeric_codes, numeric_grid, numeric_stacks, numeric_wraps

    if stacked is not None and rtl != (stacked == "rtl"):
        table = replace(table, rows=[row[::-1] for row in table.rows], cell_boxes=[row[::-1] for row in table.cell_boxes])
        rtl = not rtl
    held = {id(line) for line in table.lines}
    loose = [line for line in result.lines if id(line) not in held]
    # Keep released prose out of the loose lines offered to header recovery.
    trimmed = numeric_stacks.without_edge_prose(table) if release_prose else table
    edge_lines = len(table.lines) - len(trimmed.lines)
    table = numeric_wraps.join(trimmed) or trimmed
    lists = numeric_grid.two_lists(table) if stacked is None else [table]  # there one table takes the place of one
    beside = len(lists) > 1
    if not beside:
        table = numeric_codes.apart(table)
    tables = lists if beside else [table] if stacked is not None else numeric_stacks.tables_below(table, loose)
    named = [False] * len(tables)
    if not beside and (doc._ocr_settings or {}).get("numeric_headers", True):  # lists have no column names
        from heocr.pdf.numeric_headers import recover

        for k, part in enumerate(tables):
            headers = recover(part, gray, rtl, lambda: time_up(doc), loose)
            if time_up(doc):
                return None
            if headers is not None:
                tables[k], named[k] = headers, True
    other = numeric_stacks.lines_beside(result.lines, table, [table] if beside else tables)
    return table, rtl, tables, named, beside, other, edge_lines


class _SheetWords:
    """The words of a number sheet as they read in the tables it was ``laid`` out in, for other tables of the same words."""

    def __init__(self, table_doc, gray, laid):
        from heocr.ocr import crnn
        from heocr.pdf import numeric_grid

        self.text = {}  # by the word's id: how it reads
        self.read = {}  # by the word's id, where the line model read it: what is noted of its piece, once, and the piece's figures
        tables = [numeric_grid.without_thin_words(table, gray)[0] for table in laid[2]]
        readings = crnn.read_row_tables(table_doc, gray, tables)
        for piece in (piece for table in tables for row in table.rows for cell in row for piece in cell):
            text, note, figures = readings.get(id(piece), (None, None, ()))
            parts = _text_by_word(piece.words, piece.text if text is None else text)
            for k, (word, part) in enumerate(zip(piece.words, parts, strict=True)):
                self.text[id(word)] = part
                if text is not None or note:
                    self.read[id(word)] = text is not None, None if k else note, () if k else figures
        for word in (word for line in laid[5] for word in line.words):
            self.text.setdefault(id(word), word.text)

    def pieces(self, table) -> dict:
        """The pieces of ``table`` as ``crnn.read_row_tables`` gives them."""
        out = {}
        for piece in (piece for row in table.rows for cell in row for piece in cell):
            read = [self.read[id(word)] for word in piece.words if id(word) in self.read]
            text = " ".join(part for word in piece.words if (part := self.text.get(id(word))))
            by_model = any(model for model, _, _ in read) or text != piece.text
            note = next((note for _, note, _ in read if note), None)
            if by_model or note:
                out[id(piece)] = text if by_model else None, note, tuple(figure for _, _, figures in read for figure in figures)
        return out

    def lines(self, lines) -> list:
        out = []
        for line in lines:
            words = [replace(word, text=self.text[id(word)]) for word in line.words if self.text.get(id(word))]
            if words:
                out.append(replace(line, text=" ".join(word.text for word in words), words=words,
                                   confidences=[word.confidence for word in words]))
        return out


def _edge_numbers(doc, gray, grid, trimmed, lines):
    """Keep the cell reader's figures and disagreement notes when a line goes back to prose."""
    from heocr.ocr import crnn

    released = {id(line) for line in grid.lines} - {id(line) for line in trimmed.lines}
    rows = [row for row in grid.rows if any(id(p.line) in released for cell in row for p in cell)]
    readings = crnn.read_row_tables(doc, gray, [TableRows(rows)])
    changes, notes = {}, defaultdict(list)
    for piece in (p for row in rows for cell in row for p in cell):
        text, note, _ = readings.get(id(piece), (None, None, ()))
        if note:
            notes[id(piece.line)].append(note)
        if text is not None and crnn.figures(piece.text) != crnn.figures(text):
            parts = _text_by_word(piece.words, text)
            changes.update((id(word), part) for word, part in zip(piece.words, parts, strict=True))

    out = []
    for line in lines:
        if id(line) not in released:
            out.append(line)
            continue
        words = [replace(w, text=part) for w in line.words if (part := changes.get(id(w), w.text))]
        out.append(replace(line, text=" ".join(w.text for w in words), words=words,
                           confidences=[w.confidence for w in words], number_readings=line.number_readings + notes[id(line)]))
    return out


def _text_by_word(words, text: str) -> list[str]:
    """``text``, another reading of ``words``, shared out among them in order: nothing of it is left out."""
    import difflib

    tokens = text.split()
    if len(tokens) == len(words):
        return tokens
    first = " ".join(word.text for word in words)
    owner = [k for k, word in enumerate(words) for _ in range(len(word.text) + 1)]  # of each character of ``first``
    same = difflib.SequenceMatcher(None, first, " ".join(tokens), autojunk=False).get_matching_blocks()
    places = {b + n: owner[a + n] for a, b, size in same for n in range(size)}
    out, start, last = [[] for _ in words], 0, 0
    for token in tokens:
        votes = Counter(places[k] for k in range(start, start + len(token)) if k in places)
        last = max(last, votes.most_common(1)[0][0]) if votes else last
        out[last].append(token)
        start += len(token) + 1
    return [" ".join(part) for part in out]


def _numeric_sheet(doc, index, engine, image, scale, width, height, page_class, signals, text, flags,
                   quarter_turn, route_probed, stacked=None, inked=None):
    """Take one supported full-page numeric grid, otherwise leave ordinary table detection in charge. ``stacked`` is the
    direction of a table that another reading of the page found, with several rows of print in one of its rows: the page
    holds a table then, whose names may be long, and its columns run the way they did there. ``inked`` is the page in its
    colours, to take stamps out of: their rings and strokes can hide figures, or make text look like a sheet."""
    from heocr.ocr import amount_marks
    from heocr.pdf import numeric_grid, numeric_stacks, numeric_wraps

    dpi = round(scale * 72)
    stamps, under = [], (doc._ocr_settings or {}).get("under_stamps")
    # The page as it was scanned has to be a sheet first: a page of text and a table can look like one only without its stamps.
    for without_stamps in (False, True):
        if without_stamps:
            if inked is None or not under:
                break
            cleaned, stamps = overprint.take_out(inked, scale * 72, grey=under is True)
            if not stamps:
                break
            image = cleaned
        gray, stripped, angle = numeric_grid.prepare(image, dpi)
        if time_up(doc):
            return False
        try:
            result = engine.recognize(stripped, dpi=dpi, psm=6)
            found = numeric_grid.reconstruct(result, image.width, default_rtl=doc._rtl, wordy=stacked is not None)
            if not found or numeric_grid.text_columns(found[0]) or time_up(doc):
                return False
            if not route_probed and routes.pending(doc):
                route_probed = True
                last = index + 1 >= min(doc.page_count or index + 1, doc._max_pages)
                if routes.observe(doc, stripped, result, dpi, last_page=last):
                    engine = engine_for(doc)
                    if engine is None:
                        return False
                    result = engine.recognize(stripped, dpi=dpi, psm=6)
                    found = numeric_grid.reconstruct(result, image.width, default_rtl=doc._rtl, wordy=stacked is not None)
                    if not found or time_up(doc):
                        return False
        except OcrUnavailable:
            return False

        # Use the original ink for coverage. A ruling removed in the probe must not hide missing text.
        short, outside = short_for_ink(gray, result)
        if short and stacked is None:
            return False
    first, first_unread = len(doc.blocks), len(doc.unread)
    numbers = _ocr_number_engine(doc)
    if numbers is not None and numbers is not engine:
        _reread_number_words(numbers, gray, result, dpi, batch=doc._deadline is None)
        # A number check can join several OCR words. Rebuild pieces from the checked lines.
        # The page is a sheet already: when a corrected figure upsets these pieces, the fitted table can still hold them.
        found = numeric_grid.reconstruct(result, image.width, default_rtl=doc._rtl, wordy=stacked is not None)
    from heocr.pdf import numeric_lattice

    settings = doc._ocr_settings or {}
    lattice = settings.get("numeric_lattice")
    if lattice is None:
        lattice = numeric_lattice.bundled(allow_download=doc._deadline is None)
        if lattice is None:
            flags = flags + ["ocr_numeric_lattice_unavailable"]
    refined, widened = None, []
    if lattice is not None:
        refined = numeric_lattice.refine(result, gray, lattice, lambda: time_up(doc), widened)
        if time_up(doc):
            return False
    if not refined and not found:
        return False
    laid = _sheet_tables(doc, result, gray, *(refined or found), stacked)
    if laid is None:
        return False
    table, rtl, tables, named, beside, other, edge_lines = laid
    start = min(line.bbox[1] for line in table.lines)
    from heocr.ocr.crnn import table_document

    table_doc = table_document(doc, engine)
    # A table that takes the place of one the page had without the line at its edge: only the places of the words change.
    kept = None
    if refined and widened and found and _line_model_reads(table_doc):
        before = _sheet_tables(doc, result, gray, *found, stacked, release_prose=False)
        if before is None:
            return False
        kept = _SheetWords(table_doc, gray, before)
        other = kept.lines(other)
    elif edge_lines and table_doc is not doc and _line_model_reads(table_doc):
        other = _edge_numbers(table_doc, gray, (refined or found)[0], table, other)
    read = 0
    for k, table in enumerate(tables):
        # A lower table can hold words of a line that starts in the title above it.
        top = start if beside else table.bbox[1] if k else min(line.bbox[1] for line in table.lines)
        # Last, so that the words left out change no row, column or heading, and do not come back as text.
        table, thin = numeric_grid.without_thin_words(table, gray)
        read += _ocr_blocks(doc, index, engine, OcrResult([line for line in other if line.bbox[1] < top]), scale)
        other = [line for line in other if line.bbox[1] >= top]
        (block,), chars = _ocr_row_tables(table_doc, index, engine, [table], scale, gray if table_doc is not doc else None,
                                          **({} if kept is None else {"found": kept.pieces(table)}))
        read += chars
        block.direction = "rtl" if rtl else "ltr"
        block.flags.append("ocr_numeric_grid")
        if thin:
            block.ocr["thin_words_dropped"] = thin
        if refined is not None:
            block.flags.append("ocr_numeric_lattice")
        if named[k]:
            block.flags.append("ocr_numeric_headers")
        doc.blocks.append(block)
    read += _ocr_blocks(doc, index, engine, OcrResult(other), scale)
    flags = flags + ["ocr_tables", "ocr_numeric_grid"] + ["ocr_two_lists" if beside else "ocr_tables_below"] * (len(tables) > 1)
    amount_marks.check(doc, doc.blocks[first:], gray, scale, flags, signals)
    if edge_lines:
        flags.append("ocr_numeric_edge_prose")
        signals["ocr_numeric_edge_prose"] = edge_lines
    doc.options["ocr"]["numeric_grid"] = True
    doc.options["ocr"]["numeric_headers"] = settings.get("numeric_headers", True)
    if refined is not None:
        if "numeric_lattice" not in settings:
            doc.options["ocr"]["numeric_lattice_sha256"] = numeric_lattice.SHA256
        flags.append("ocr_numeric_lattice")
    if any(named):
        flags.append("ocr_numeric_headers")
    if page_class == "T4":
        flags.append("text_layer_ignored")
    elif page_class == "T3":
        flags.append("text_layer_ignored_broken_mapping")
    center = image.width / (2 * scale), image.height / (2 * scale)
    unsure = []
    if stamps:  # they were found before the page was turned straight, its words after
        middle = image.width / 2, image.height / 2
        places = [replace(patch, bbox=unrotate_box(patch.bbox, -angle, middle)) for patch in stamps]
        unsure = [[v / scale for v in box] for box in overprint.covered(result.lines, places)]
        for box in unsure:
            _flag_blocks_at(doc, first, box, "covered_by_stamp")
    if angle:
        _unrotate_records(doc, first, first_unread, index, angle, center)
        signals["deskew_degrees"] = round(angle, 3)
        flags.append("deskewed")
    if stamps:
        own = overprint.stamp_lines(engine, inked, image, stamps, scale * 72, lambda: time_up(doc))
        if own:
            read += _ocr_blocks(doc, index, engine, OcrResult(own), scale, flags=["ocr_stamp_text"])

        def on_page(box):
            return [round(v, 1) for v in (orientation.box_before_turn(box, quarter_turn, (width, height)) if quarter_turn else box)]

        signals["ocr_under_stamps"] = {"places": [on_page([v / scale for v in patch.bbox]) for patch in stamps],
                                       "unsure": [on_page(unrotate_box(box, angle, center)) for box in unsure]}
        flags.append("ocr_under_stamps_read")
    if quarter_turn:
        _unquarter_records(doc, first, first_unread, index, quarter_turn, (width, height))
    if short:
        flags.append("ocr_short_for_ink")
        doc.unread.append(Unread(scope="page", reason="ocr_short_for_ink", page=index,
                                 detail=f"{outside:.0%} of the ink lies outside every OCR line"))
    doc.pages.append(Page(index, width, height, page_class, "ocr", signals,
                          {"chars_total": text.chars_total, "chars_read": 0, "chars_ocr": read,
                           "ink_outside_ocr_share": outside, "status": "ocr"}, flags))
    return True


def _ocr_page_once(doc: Document, index: int, page, width, height, page_class, signals, text: PageText, flags,
                   rendered=None, *, camera_jpeg: bool = False, form_image=None, colour_image=None, hybrid_image=None,
                   turn=None, select_line_reader=None, route_probed=False) -> _LateScanRows | None:
    """Read a page by OCR. ``rendered`` is (image, pixels per point) when the page is already an
    image (an image file, D4b); otherwise the PDF page is rendered. ``turn`` is the quarter turn the page is to be read
    in, as ``orientation.best_turn`` gives it; its reading may be missing (None).
    Row proposals are applied to the surviving lines after the page's table retry is judged."""
    hybrid = doc._hybrid
    gated = hybrid is not None and hybrid.confidence is not None
    if hybrid is not None and not gated and hybrid.eligible(doc, signals):
        image, scale = rendered if rendered is not None else _render(page)
        if rendered is None and scale * 72 < RENDER_DPI:
            flags = flags + ["render_dpi_reduced"]
        rendered = image, scale
        hosted_image = image if hybrid_image is None else hybrid_image
        if doc._hybrid.read(doc, index, hosted_image, width, height, page_class, signals, text.chars_total, flags):
            signals["ocr_hybrid_render_dpi"] = round(scale * 72, 1) if hybrid_image is None else signals["dpi"]
            return
    if page_class == "T5" and doc._handwriting is not None:
        from heocr import handwriting, handwriting_page

        whole_page = isinstance(doc._handwriting, handwriting_page.HandwritingPageReader)
        read_handwriting = (handwriting_page if whole_page else handwriting).read_page

        image, scale = rendered if rendered is not None else _render(page)
        if rendered is None and scale * 72 < RENDER_DPI:
            flags = flags + ["render_dpi_reduced"]
        record = Page(index, width, height, page_class, "ocr", dict(signals),
                      {"chars_total": text.chars_total}, list(flags))
        degrees = 0
        if whole_page:  # print's turn when it chose one, else the handwriting segmenter's (``segmenter_turn``)
            degrees = (handwriting_page.quarter_check(doc, doc._handwriting, image.convert("L"), turn[0]) if turn is not None
                       else handwriting_page.segmenter_turn(doc, doc._handwriting, image.convert("L")))
        first_block, first_unread = len(doc.blocks), len(doc.unread)
        if read_handwriting(doc, orientation.turned(image, degrees) if degrees else image, record, scale):
            if degrees:
                _unquarter_records(doc, first_block, first_unread, index, degrees, (image.width / scale, image.height / scale))
                record.signals["hw_page_turn_degrees"] = degrees
                record.flags.append("hw_page_turned")
            return
        flags = record.flags
        rendered = image, scale
    engine = engine_for(doc)
    if engine is None:
        if select_line_reader is not None:
            signals = dict(signals)
            select_line_reader(None, signals)
        reason = unavailable_reason(doc)
        doc.pages.append(
            Page(index, width, height, page_class, "none", signals,
                 {"chars_total": text.chars_total, "chars_read": 0, "status": "unread"}, flags + ["route_unavailable"])
        )
        if signals.get("unreadable_font_codes"):
            reason = f"unreadable text layer (font codes); {reason}"
        doc.unread.append(Unread(scope="page", reason="ocr_route_unavailable", page=index, detail=f"class {page_class}; {reason}"))
        return
    engine.hebrew_page = None
    image, scale = rendered if rendered is not None else _render(page)
    if scale * 72 < RENDER_DPI and rendered is None:
        flags = flags + ["render_dpi_reduced"]
    signals = {**signals, "render_dpi": round(scale * 72, 1)}
    photo_turn = None
    turned_read = None  # (the turned image, its reading, whether that was the retry): reused as the page's reading
    if turn is None and (doc._ocr_settings or {}).get("straighten_photos") and page is None and not time_up(doc):
        angle = photo_skew_angle(image)
        if angle:
            turned, turned_scale, turned_form = _turned_photo(image, scale, form_image, angle)
            reading = _kept_photo_reading(doc, engine, turned, round(turned_scale * 72))
            if reading is not None:  # a turn is taken only when the page then reads with confidence
                image, scale, form_image = turned, turned_scale, turned_form
                colour_image = None  # a photo's colours are its light's too
                turned_read = (turned, *reading)
                photo_turn = angle
                turned_size = (image.size[0] / scale, image.size[1] / scale)
                flags = flags + ["ocr_photo_straightened"]
                signals["ocr_photo_turn_degrees"] = angle
                signals["render_dpi"] = round(scale * 72, 1)
    quarter_turn = 0
    quarter_read = None  # (the image read for orientation, its reading): reused as the page's reading
    if (turn is None and (doc._ocr_settings or {}).get("try_turns") is True and engine.psm == 3
            and turned_read is not None and not time_up(doc)):
        # Other pages are tried at other turns only after they read badly (``_ocr_page``). A straightened photo has been
        # read already, and that reading stands for the page as it is.
        turn = orientation.best_turn(engine, image, round(scale * 72), stop=lambda: time_up(doc), first=turned_read[1],
                                     components=doc.components)
    if turn is not None:
        quarter_turn, upright, reading = turn
        engine.hebrew_page = is_hebrew(reading.lines) if reading is not None and len(reading.lines) >= PAGE_LINES else None
        if quarter_turn:
            size_before_turn = (image.size[0] / scale, image.size[1] / scale)
            image = upright
            form_image = None if form_image is None else orientation.turned(form_image, quarter_turn)
            colour_image = None if colour_image is None else orientation.turned(colour_image, quarter_turn)
            flags = flags + ["ocr_page_turned"]
            signals["ocr_page_turn_degrees"] = quarter_turn
        quarter_read = (image, reading)
    hidden_scan = signals.get("invisible_share", 0.0) >= INVISIBLE_SHARE
    settings = doc._ocr_settings or {}
    from heocr.pdf.table_edges import faint_forms, sparse_form

    forms = []
    if settings.get("scan_tables") and not (doc._photo or camera_jpeg or hybrid or time_up(doc)):
        forms = faint_forms(image, scale, doc, index, width, height)
    if ((settings.get("numeric_grid") or settings.get("auto_numeric"))
            and not (doc._photo or camera_jpeg or hybrid or doc._handwriting or photo_turn or time_up(doc))):
        inked = colour_image if colour_image is not None and colour_image.size == image.size else image
        if settings.get("numeric_grid") and _numeric_sheet(
                doc, index, engine, image, scale, width, height, page_class, signals, text, flags,
                quarter_turn, route_probed, inked=inked):
            return None
        if settings.get("auto_numeric") and not sparse_form(forms, image, scale) and _automatic_sheet(
                doc, index, engine, image, scale, width, height, page_class, signals, text, flags,
                quarter_turn, route_probed, inked=inked):
            return None
    # A skewed scan is turned straight first: ruling detection looks for straight runs, and at a
    # degree of skew a ruling leaves its pixel row before it is long enough to count (set C's heavily
    # skewed table scans had no table found at all). Every box this page records is turned back.
    # A page with ruled tables is turned from SKEW_MIN_DEG: its cells are read one by one and need
    # straight rows. Ordinary OCR turns running text and unruled tables only from
    # DESKEW_TEXT_MIN_DEG. The dropout repair below can corroborate a smaller turn.
    deskew = skew_angle(image)
    shallow_turn = None
    first_block, first_unread = len(doc.blocks), len(doc.unread)
    grids = tables_in(image, scale)
    as_scanned, scanned_turn = image, 0.0  # for the scan-table detector, which learned on pages as they were scanned
    if deskew:
        source = image if image.mode in ("L", "RGB") else image.convert("RGB")
        level = paper_level(source)
        turned = source.rotate(deskew, resample=_BICUBIC, fillcolor=level if source.mode == "L" else (level, level, level))
        turned_grids = tables_in(turned, scale)
        if turned_grids or (not grids and abs(deskew) >= DESKEW_TEXT_MIN_DEG):
            image, grids = turned, turned_grids
            scanned_turn = deskew
            if form_image is not None:
                form_image = form_image.rotate(deskew, resample=_BICUBIC, fillcolor=(level,) * 3)
            if colour_image is not None:
                colour_image = colour_image.rotate(deskew, resample=_BICUBIC, fillcolor=(level,) * 3)
            flags = flags + ["deskewed"]
            signals["deskew_degrees"] = deskew
        else:
            if not grids:
                shallow_turn = (turned, deskew)
            deskew = 0.0
    if not scanned_turn:
        for form in forms:
            left, top, right, bottom = form.bbox
            if not any(left < x1 and right > x0 and top < y1 and bottom > y0
                       for x0, y0, x1, y1 in (grid.bbox for grid in grids)):
                grids.append(form)
    # Ruled tables in the image are read cell by cell; the rest of the page once, without them (D3e).
    legacy_grid = rectify_grid(image, scale, tolerate_gaps=camera_jpeg) if not grids else None
    rectified = [legacy_grid] if legacy_grid is not None else []
    if not (grids or rectified) and (doc._ocr_settings or {}).get("phone_tables") and not time_up(doc):
        from heocr.pdf.phone_tables import grids_from_phone

        rectified = grids_from_phone(image)
    learned_grids = []
    if doc._table_proposer is not None and not rectified:
        # Keep learned proposals out of the page mask and the text-layout guards.
        learned_grids, proposal_flags = _ocr_table_proposals(doc, index, image, scale, grids, camera_jpeg)
        flags = flags + proposal_flags
    scan_boxes = None
    if ((doc._ocr_settings or {}).get("scan_tables") and not (doc._photo or camera_jpeg or rectified or time_up(doc))):
        from heocr.pdf import scantables

        if scantables.available():
            scan_boxes = scantables.page_boxes(image, as_scanned, scanned_turn)
            rowless = {id(grid) for grid in scantables.without_rows(grids, scan_boxes, image, scale)}
            scan_boxes = scantables.compatible_boxes(scan_boxes, [grid.bbox for grid in grids if id(grid) not in rowless], scale)
            # An open frame with full inner rules leaves a closed grid of its inner cells only: the box's table takes it.
            # So it does a grid that shows none of the table's rows, unless another grid has turned the box down.
            kept_grids = [grid for grid in grids if not scantables.part_of(grid.bbox, scan_boxes, scale)
                          and not (id(grid) in rowless and scantables.around(grid.bbox, scan_boxes, scale))]
            if len(kept_grids) < len(grids):
                signals["scan_tables_grids_widened"] = len(grids) - len(kept_grids)
                grids = kept_grids
            doc.components[f"scan_tables:{scantables.NAME}"] = f"sha256:{scantables.SHA256}"
        elif "scan_tables_unavailable" not in flags:
            flags = flags + ["scan_tables_unavailable"]
    rectified_read = None
    ticks, ticks_on, digit_rows = [], image, []
    stamps, reading_image = [], image
    steps = {} if doc._photo else doc._ocr_settings or {}  # on scans: a photo's light and bends look like ink and frames
    if steps.get("under_stamps") and not rectified:
        inked = colour_image if colour_image is not None and colour_image.size == image.size else image
        reading_image, stamps = overprint.take_out(inked, scale * 72, grey=steps["under_stamps"] is True)
        if not stamps:
            reading_image = image  # not its colour version: a reading of this very image is used again
    mark_ink = None
    if steps.get("digit_boxes") and not rectified:
        # Both searches use local contrast on the same original image. At
        # lower DPI the checkbox search may enlarge it before thresholding.
        if steps.get("tick_boxes") and reading_image is image and scale * 72 >= tickboxes.LOOK_DPI:
            mark_ink = tickboxes._ink(image, scale * 72)
        digit_rows = digitboxes.read_rows(lambda: (number_engine_for(doc) or engine, engine), reading_image, scale * 72,
                                        lambda: time_up(doc), ink=mark_ink)
        grids = [g for g in grids if not digitboxes.is_row(g.bbox, digit_rows, scale)]
    page_failed = False
    last_page = index + 1 >= min(doc.page_count or index + 1, doc._max_pages)
    dpi = round(scale * 72)
    probe = None
    probed = not route_probed and bool(rectified) and routes.pending(doc)
    progress.stage(doc, "ocr")
    if probed:
        # The unmasked reading can choose the model and serve as fallback.
        try:
            probe = engine.recognize(image, dpi=dpi)
        except OcrUnavailable:
            # The current engine can still read isolated cells after a full-page failure.
            pass
    try:
        if probe is not None:
            switched = routes.observe(doc, image, probe, dpi, last_page=last_page)
            engine = engine_for(doc)
            if switched:
                probe = None
        if rectified:
            if select_line_reader is not None:
                select_line_reader(engine, signals)
            numbers = _ocr_number_engine(doc)
            accepted, blocks, chars = [], [], 0
            for candidate in rectified:
                validated = _validated_rectified_tables(doc, index, engine, candidate, scale, numbers, image.size)
                if validated is not None:
                    accepted.append(candidate)
                    blocks.extend(validated[0])
                    chars += validated[1]
            rectified = accepted
            if rectified:
                rectified_read = (blocks, chars)
                flags = flags + ["ocr_grid_rectified"]
                if legacy_grid is None:
                    flags = flags + ["ocr_phone_tables_rectified"]
            else:
                flags = flags + ["ocr_grid_cell_fallback"]
                if legacy_grid is None and doc._table_proposer is not None:
                    learned_grids, proposal_flags = _ocr_table_proposals(doc, index, image, scale, grids, camera_jpeg)
                    flags = flags + proposal_flags

        page_image = _without(reading_image, scale, [t.bbox for t in grids],
                              polygons=[candidate.mask for candidate in rectified]) if grids or rectified else reading_image
        if (doc._ocr_settings or {}).get("drop_leaders") and not time_up(doc):
            cleaned, leader_rows = drop_leaders(page_image, scale * 72)
            if leader_rows:  # only the image Tesseract reads: table rules were found on the page as it was
                page_image = cleaned
                flags = flags + ["ocr_leader_dots_removed"]
                signals["ocr_leader_rows"] = leader_rows
        page_image = digitboxes.without_rows(page_image, digit_rows, scale * 72)
        if steps.get("tick_boxes"):
            ticks = tickboxes.find_boxes(image, scale * 72, ink=mark_ink)
            mark_ink = None
            if ticks:
                page_image = tickboxes.without_boxes(page_image, ticks, scale * 72)
        # Bare paper outside a table can produce noise when Tesseract thresholds its texture.
        if (grids or rectified) and not _rest_has_ink(page_image, scale):
            result = OcrResult([])
            flags = flags + ["ocr_rest_blank"]
        else:
            result = probe if probe is not None and page_image is image else None
            if result is None and turned_read is not None and page_image is turned_read[0]:
                result = turned_read[1]
                if turned_read[2]:
                    flags = flags + ["ocr_empty_page_retried"]
            if result is None and quarter_read is not None and page_image is quarter_read[0]:
                result = quarter_read[1]
            # Keep the original layout on a scan with a hidden layer. Joining faint strokes can
            # change the line breaks or clip a folio or speech dash before the line reader sees it.
            if (page is not None and page_class == "T5" and doc._rtl and dpi == RENDER_DPI and engine.psm == 3
                    and not (hidden_scan or grids or rectified or routes.pending(doc))):
                from heocr.ocr.scan_gaps import bridge_scan_stroke_gaps, has_prose_column

                # Keep a corroborated repair at the current angle. When tilt
                # hides its dropout bands, a shallow turn can expose them.
                trials = [(page_image, 0.0)]
                if shallow_turn is not None:
                    trials.append(shallow_turn)
                for trial, angle in trials:
                    bridged_image, bands = bridge_scan_stroke_gaps(trial)
                    if not bands:
                        continue
                    try:
                        candidate = engine.recognize(bridged_image, dpi=dpi)
                    except OcrUnavailable:
                        continue
                    if not has_prose_column(candidate.lines, trial.width):
                        continue
                    if angle:
                        image = page_image = trial
                        deskew = angle
                        flags = flags + ["deskewed"]
                        signals["deskew_degrees"] = angle
                    result = candidate
                    flags = flags + ["ocr_scan_stroke_gaps_bridged"]
                    signals["ocr_scan_dropout_bands"] = bands
                    break
            if result is None:
                result = _whole_page(doc, engine, page_image, dpi)
        if not (probed or route_probed) and routes.pending(doc):
            switched = routes.observe(doc, page_image, result, dpi, last_page=last_page)
            engine = engine_for(doc)
            if switched:
                result = engine.recognize(page_image, dpi=dpi)
        if ((doc._ocr_settings or {}).get("retry_empty") and engine.psm == 3 and not result.words
                and not (grids or rectified) and not time_up(doc)):
            # Tesseract's default threshold is one level for the whole page. On a photo it can fall between
            # the sheet and what surrounds it, and the sheet turns black. Sauvola's threshold is local.
            try:
                again = engine.recognize(page_image, dpi=dpi, thresholding=SAUVOLA_THRESHOLDING)
            except OcrUnavailable:
                again = None
            if again is not None and _confident(again):
                result = again
                flags = flags + ["ocr_empty_page_retried"]
    except OcrUnavailable as exc:
        doc.unread.append(Unread(scope="page", reason="ocr_failed", page=index, detail=str(exc)))
        flags = flags + ["ocr_failed"]
        if rectified_read is None and not learned_grids:
            if select_line_reader is not None:
                select_line_reader(None, signals)
            doc.pages.append(Page(index, width, height, page_class, "none", signals,
                                  {"chars_total": text.chars_total, "chars_read": 0, "status": "unread"}, flags))
            return
        # Keep isolated table reads even if the page-level read failed.
        result = OcrResult([])
        page_failed = True
    if select_line_reader is not None:
        select_line_reader(engine, signals)
    historical = None
    settings = doc._ocr_settings or {}
    layout = settings.get("layout") == "v1"
    phone_fast = settings.get("phone_fast", False)
    jpeg = page is None and signals.get("image_format") == "jpeg"
    boxes = [box.bbox for box in (*ticks, *digit_rows)] if image is ticks_on else []
    if (settings.get("photo_dpi_retry") and page is None and doc._rtl and engine.psm == 3
            and jpeg and dpi == signals.get("dpi") == 72
            and not (grids or rectified or learned_grids or page_failed or time_up(doc))
            and not (OCR_TABLE_ROWS and table_rows(result.lines, scale, doc._rtl, layout=layout, boxes=boxes, flat=not doc._photo))):
        retry = retry_photo_dpi(engine, page_image, result)
        if retry is not result and not (OCR_TABLE_ROWS and table_rows(retry.lines, scale, doc._rtl, layout=layout, boxes=boxes, flat=not doc._photo)):
            result = retry
            flags = flags + ["ocr_photo_dpi_retry_accepted"]
    if layout and not (grids or rectified or page_failed or phone_fast or time_up(doc)):
        padded = ocr_layout.clip_guard(engine, page_image, dpi, result)
        if padded is not None:
            result = padded
            flags = flags + ["ocr_layout_clip_guard"]
    if (settings.get("old_print_model") is not None and not (grids or rectified or page_failed)
            and settings.get("capture_type") != "issuer-render"):
        from heocr.ocr.old_print import read_page as read_old_print

        historical = read_old_print(doc, page_image, dpi, result)
        if historical is not None:
            engine, result = historical
            signals["ocr_old_print"] = "phist_v2"
    check_scan_segments = (page_class == "T5" and doc._rtl and doc.options.get("repairs", True)
                           and engine.lang == "heocr_modern_measured" and engine.psm == 3
                           and not (doc._photo or camera_jpeg or doc._handwriting or hybrid or historical or page_failed
                                    or time_up(doc)))
    if check_scan_segments:
        from heocr.models import LINE_READER

        check_scan_segments = getattr(doc._crnn, "sha256", None) == LINE_READER.sha256
    if check_scan_segments:
        from heocr.ocr.scan_segments import repair_lines

        result, split, joined = repair_lines(page_image.convert("L"), result)
        if split or joined:
            flags = flags + ["ocr_scan_line_segments"]
            signals["ocr_scan_line_segments"] = {"split": split, "joined": joined}
    merged_rows = []
    if (settings.get("recover_lines", True) and doc._rtl and engine.psm == 3 and _ordinary_reading(doc)
            and not (doc._photo or camera_jpeg or grids or rectified or page_failed or time_up(doc))):
        # Two rows that Tesseract's layout ran together into one line. They are read apart when the page is done.
        merged_rows = ocrmerged.find(page_image, result)
    layout_angle = 0.0
    if (len(result.lines) >= shallow_skew.MIN_LINES
            and not (deskew or grids or rectified or learned_grids or doc._photo or camera_jpeg or page_failed or time_up(doc))):
        layout_angle = shallow_skew.estimate(page_image, result.lines)
        if not layout_angle and shallow_turn and abs(shallow_turn[1]) >= shallow_skew.MIN_ANGLE:
            # OCR boxes can clip the descenders of a short amount. In that
            # case use the page estimate only when both raster votes agree.
            ink_angle = shallow_skew.estimate(page_image)
            if abs(ink_angle - shallow_turn[1]) <= 0.20:
                layout_angle = ink_angle
    places = shallow_skew.Layout(layout_angle, image.width / 2)
    points = shallow_skew.Layout(layout_angle, image.width / (2 * scale))

    def row_rulings():
        horizontal, vertical = image_rulings(image, scale)
        if points.slope:
            horizontal = [replace(rule, pos=points.box([rule.start, rule.pos, rule.end, rule.pos])[1])
                          for rule in horizontal]
        return horizontal, vertical

    def unruled_rows(lines, column_lists=None):
        if not OCR_TABLE_ROWS:
            return []
        with places.lines(lines):
            return table_rows(lines, scale, doc._rtl, layout=layout, boxes=[places.box(box) for box in boxes], flat=not doc._photo,
                              column_lists=column_lists, rulings=row_rulings,
                              source_box=places.source_box if places.slope else None)

    first = len(doc.blocks)
    numbers = _ocr_number_engine(doc)
    number_words = None
    if numbers is not None and numbers is not engine:
        batch_numbers = settings.get("number_batch") or (page is None and settings.get("phone_geometry"))
        if not batch_numbers and (doc._deadline is None or _timed_number_batch(doc, grids, result)):
            _number_words_ahead(numbers, page_image, result, dpi)
        number_words = _reread_number_words(numbers, page_image, result, dpi,
                                           batch=bool(batch_numbers) and doc._deadline is None)
        forget_ahead(numbers)
    page_numbers = None
    english_page = None
    if number_words is not None and PAGE_NUMBER_PASS and not phone_fast:
        try:
            page_numbers, english_page = _page_number_pass(numbers, page_image, result, round(scale * 72))
        except OcrUnavailable:
            page_numbers = None
    if (settings.get("phone_latin_edges") and number_words is not None and numbers.lang == "eng"
            and not (grids or rectified or page_failed or time_up(doc))):
        from heocr.ocr.phone_geometry import _sheet

        if _sheet(page_image.convert("L")) is None:
            edges_read = reread_latin_edges(page_image, dpi, result.lines, numbers)
            if edges_read:
                signals["ocr_phone_latin_edges"] = edges_read
    # An unruled table is read by Tesseract column by column; its cells are given back in rows.
    restored = sum(line.word_order_restored for line in result.lines)
    if restored:
        signals["ocr_word_order_lines"] = restored
    ltr_changes = ocr_layout.normalize_ltr(result.lines) if layout and doc._rtl else 0
    column_lists = []
    unruled = unruled_rows(result.lines, column_lists)
    taken = {id(line) for table in unruled for line in table.lines}
    if english_page is not None and numbers.lang == "eng":
        english, english_size = english_page
        body = (line for line in result.lines if id(line) not in taken)
        reread_latin_runs(page_image, round(scale * 72), body, english, english_size, lambda: latin_reviewer_for(doc))
    gray = page_image.convert("L")
    short, outside_share = short_for_ink(gray, result)
    recovered_lines = 0
    pixel_gap_lines = 0
    fragments_removed = 0
    # A scan is a scan whatever hidden text layer it carries: one with a broken or foreign layer is read by OCR alone too.
    scanned = page_class == "T5" or signals.get("image_coverage", 0.0) >= PAGE_IMAGE
    recovery_eligible = scanned and doc._rtl and not (unruled or grids or rectified)
    if page is not None and recovery_eligible and not time_up(doc):
        supplemented = recover_scan_lines(engine, gray, result, scale, outside_share)
        if supplemented is not result:
            recovered_lines = len(supplemented.lines) - len(result.lines)
            result = supplemented
            short, outside_share = short_for_ink(gray, result)
            flags = flags + ["ocr_same_column_lines_recovered"]
        before_pixels = result
        stop = lambda: time_up(doc)
        recovered = recover_pixel_lines(engine, gray, result, scale, outside_share, stop=stop, short=short)
        cleaned = suppress_contained_fragments(engine, gray, recovered, scale, stop=stop)
        result = recover_narrow_lines(engine, gray, cleaned, scale, outside_share, stop=stop)
        fragments_removed = len(recovered.lines) - len(cleaned.lines)
        pixel_gap_lines = len(recovered.lines) - len(before_pixels.lines) + len(result.lines) - len(cleaned.lines)
        if result is not before_pixels:
            short, outside_share = short_for_ink(gray, result)
        if pixel_gap_lines:
            flags = flags + ["ocr_pixel_lines_recovered"]
        if fragments_removed:
            flags = flags + ["ocr_contained_fragments_removed"]
    photo_gap_lines = 0
    joined_camera_lines = 0
    extend_recovery = settings.get("recover_lines", True)
    if page is None and recovery_eligible and (jpeg or extend_recovery) and (not jpeg or not time_up(doc)):
        firing = {} if extend_recovery else None
        supplemented = recover_photo_lines(engine, gray, result, dpi,
                                           stop=lambda: not jpeg and time_up(doc), firing=firing)
        if firing:
            signals["ocr_line_recovery"] = firing
        if supplemented is not result:
            photo_gap_lines = len(supplemented.lines) - len(result.lines)
            result = supplemented
            short, outside_share = short_for_ink(gray, result)
            flags = flags + ["ocr_photo_gap_lines_recovered"]
        if camera_jpeg and short:
            # Bound the proposal analysis on large camera images. Crop reads still
            # use the original raster.
            narrow = recover_narrow_lines(engine, gray, result, scale, outside_share,
                                          stop=lambda: time_up(doc), preview_size=1150)
            if narrow is not result:
                pixel_gap_lines = len(narrow.lines) - len(result.lines)
                result = narrow
                short, outside_share = short_for_ink(gray, result)
                flags = flags + ["ocr_pixel_lines_recovered"]
        if camera_jpeg:
            joined = join_camera_line_fragments(engine, gray, result, scale, stop=lambda: time_up(doc))
            if joined is not result:
                joined_camera_lines = len(result.lines) - len(joined.lines)
                result = joined
                flags = flags + ["ocr_camera_line_fragments_joined"]
    if (page is None and recovery_eligible and extend_recovery and not signals.get("ocr_line_recovery") and not doc._photo
            and outside_share >= SKIPPED_LINES_INK and not time_up(doc)):
        # Then an image file (not a photo) whose gaps between lines held nothing to retry gets the pixel-line pass of
        # scanned PDF pages, for whole lines Tesseract's layout skipped.
        before_pixels = result
        result = recover_pixel_lines(engine, gray, result, scale, outside_share, stop=lambda: time_up(doc), short=True,
                                     line_reader=doc._crnn if _line_model_reads(doc) else None)
        if result is not before_pixels:
            pixel_gap_lines += len(result.lines) - len(before_pixels.lines)
            short, outside_share = short_for_ink(gray, result)
            flags = flags + ["ocr_pixel_lines_recovered"]
    skipped_lines, lines_unread = 0, []
    by_camera = extend_recovery and doc._rtl and engine.psm == 3 and (
        _taken_by_camera(gray, signals, flags, width, height) if page is None else is_photo(gray) and not in_flat_tones(gray))
    # Paper that has yellowed unevenly looks like a photo by its light. A PDF page that is not read as a photo is searched for lost
    # lines all the same: nothing else would look for them.
    lines_checked = (page is not None and scanned or page is None and not by_camera) and extend_recovery and not doc._photo
    typical = None  # how high the page's words are by its own reading, where lines were added to it
    if (recovery_eligible and lines_checked and engine.psm == 3
            and _ordinary_reading(doc) and not page_failed and not time_up(doc)):
        # Whole lines Tesseract's layout passed over, pointed print's above all, where the photo reader's detector sees them.
        before_found = result
        result = ocrfound.recover_found_lines(engine, lambda image: _found_on_scan(doc, image), page_image, result, dpi,
                                              stop=lambda: time_up(doc), line_reader=doc._crnn if _line_model_reads(doc) else None,
                                              unread=lines_unread)
        lines_unread = without_pale(gray, result.lines, lines_unread)
        if result is not before_found:
            around = [box for box, _ in ink_rows(gray, result.lines, lines_unread)]
            result, fragments = ocrfound.without_fragments(before_found, result, lines_unread + around)
            lines_unread += fragments
        if result.lines != before_found.lines:
            # Short pieces of text are cut out by the height of the page's words. With the added lines counted in, a piece could be cut
            # otherwise, read as nothing and lost without a word.
            typical = ocrspots.word_height(gray, before_found)
            known = {id(line) for line in before_found.lines}
            skipped_lines = sum(id(line) not in known for line in result.lines)
            short, outside_share = short_for_ink(gray, result)
            flags = flags + ["ocr_skipped_lines_read"]
    spots_read, letters_added, spots_unread = 0, 0, []
    spot_tables = [[v * scale for v in t.bbox] for t in grids]
    spot_tables += [[f(p[k] for p in c.mask) for f in (min, max) for k in (0, 1)] for c in rectified]
    # Whether the page is read once more, plainly, and which reading stays, goes by its own reading, not by what is found beside it.
    mostly_unread = not result.lines or short and round(outside_share, 2) >= PLAIN_REREAD_INK
    if (extend_recovery and doc._rtl and engine.psm == 3 and _ordinary_reading(doc) and not page_failed
            and not by_camera):
        recovered = ocrspots.recover(engine, lambda: _second_model(doc), gray, result, spot_tables, stop=lambda: time_up(doc), whole=taken, places=places,
                                     typical=typical)
        spots_read, spots_unread = len(recovered.added), recovered.unread
        letters_added = sum(_letters_digits(text) for text in recovered.added)
        if spots_read:
            result = recovered.result
            flags = flags + ["ocr_short_text_recovered"]
            tables = unruled_rows(result.lines)
            if sum(len(table.lines) for table in tables) >= sum(len(table.lines) for table in unruled):
                unruled = tables
                taken = {id(line) for table in unruled for line in table.lines}
            result = OcrResult(ocrspots.into_rows(result.lines, recovered.rows, taken), result.line_model_sha256)
            short, outside_share = short_for_ink(gray, result)
        for box in spots_unread:
            doc.unread.append(Unread(scope="part_line", reason="ocr_short_text_unread", page=index, bbox=[v / scale for v in box],
                                     detail="ink that looks like a short piece of text, outside every line; its readings do not agree"))
        if spots_unread:
            flags = flags + ["ocr_short_text_unread"]
    if lines_checked and doc._rtl and _ordinary_reading(doc) and not page_failed and not time_up(doc):
        # Rows of letters that are still outside everything read or reported: they must not be lost without a word.
        lines_unread += uncovered_lines(engine, gray, result.lines, spot_tables + spots_unread + lines_unread, dpi,
                                        stop=lambda: time_up(doc))
        lines_unread = ocrfound.joined(lines_unread, [line.bbox for line in result.lines])
    for box in lines_unread:
        doc.unread.append(Unread(scope="line", reason="ocr_line_unread", page=index, bbox=[v / scale for v in box],
                                 detail="a line of text that the page layout left out and that could not be read surely"))
    if lines_unread:
        flags = flags + ["ocr_line_unread"]
    ruled_rows = []
    if (OCR_TABLE_ROWS and len(result.lines) >= 8
            and not (doc._photo or camera_jpeg or grids or rectified or page_failed or time_up(doc))):
        from heocr.pdf.ocrhorizontal import horizontal_tables

        row_options = {"wrapped_rows": True} if page_class == "T5" and settings.get("wrapped_rule_tables") else {}
        ruled_rows = horizontal_tables(page_image, result.lines, scale, doc._rtl, boxes=boxes, **row_options)
        if ruled_rows:
            if wrapped_count := sum(table.wrapped_body for table in ruled_rows):
                signals["ocr_wrapped_rule_tables"] = wrapped_count
            ruled_lines = {id(line) for table in ruled_rows for line in table.lines}
            remaining = [line for line in result.lines if id(line) not in ruled_lines]
            unruled = ruled_rows + unruled_rows(remaining)
            taken = {id(line) for table in unruled for line in table.lines}
    found_before = unruled

    def scan_tables(refused):
        if not scan_boxes or not result.lines or page_failed or time_up(doc):
            return found_before, None
        with places.lines(result.lines):
            return scantables.find(image, result.lines, scale, doc._rtl, found_before, [t.bbox for t in grids], scan_boxes,
                                   refused) or (found_before, None)

    unruled, scores, text_columns = tables_without_columns(
        scan_tables, result.lines, across=doc._rtl and not (doc._photo or camera_jpeg), others=bool(grids or rectified))
    if scores is not None:
        flags = flags + ["scan_tables_found"]
        signals["scan_tables_found"] = [round(score, 3) for score in scores]
        # For joining a table to the next page's part (pdf.table_continuations, with the detector's link head).
        scantables.sign(image, unruled)
    if scores is not None or text_columns:
        taken = {id(line) for table in unruled for line in table.lines}
    small_lists = []
    if text_columns:
        flags = flags + ["ocr_columns_no_table"]
        if doc._rtl and not (doc._photo or camera_jpeg or page_failed):
            with places.lines(result.lines):
                small_lists = lists_in_columns(result.lines, page_image.width)
    if (page is None and settings.get("phone_geometry") and historical is None
            and not (page_failed or unruled or grids or rectified or time_up(doc))):
        from heocr.ocr.phone_geometry import read_lines as read_phone_lines

        line_options = {"skip_confident": True} if phone_fast else {}
        if "phone_model" in settings:
            from heocr.ocr.phone_profile import line_engine

            line_options["line_engine"] = lambda: line_engine(doc)
        if settings.get("oblique_rivok"):
            from heocr.ocr.phone_profile import oblique_engine

            line_options["alternate_engine"] = lambda: oblique_engine(doc)
        corrected = read_phone_lines(engine, gray, result, **line_options)
        if corrected is not None:
            result = corrected
            short, outside_share = short_for_ink(gray, result)
            flags = flags + ["ocr_phone_geometry_rectified"]
            if corrected.line_model_sha256:
                signals["ocr_phone_geometry_line_sha256"] = corrected.line_model_sha256
            elif profile := doc.options["ocr"].get("profile"):
                signals["ocr_phone_geometry_line_sha256"] = profile["line_model_sha256"]
    with places.lines(result.lines):
        panels = [panel for table in unruled if (panel := headed_panels(table, result.lines, doc._rtl)) is not None]
    if panels:
        panel_lines = {id(line) for panel in panels for line in panel.lines}
        unruled = [table for table in unruled if all(id(line) not in panel_lines for line in table.lines)]
        taken = {id(line) for table in unruled for line in table.lines}
    columns = None
    if layout and doc._rtl:
        ltr_changes += ocr_layout.normalize_ltr(line for line in result.lines if id(line) not in taken)
        if ltr_changes:
            signals["ocr_layout_ltr_runs"] = ltr_changes
        if not (unruled or grids or rectified or panels):
            with places.lines(result.lines):
                columns = ocr_layout.column_order(result.lines, page_image.width)
            if columns is not None:
                result = OcrResult(columns)
                flags = flags + ["ocr_layout_rtl_columns"]
            elif settings.get("issuer_staggered_lanes"):
                with places.lines(result.lines):
                    columns = ocr_layout.staggered_lanes(result.lines, page_image.width)
                if columns is not None:
                    result = OcrResult(columns)
                    flags = flags + ["ocr_layout_issuer_staggered_lanes"]
    form_tables = [t.bbox for t in grids] + [[v / scale for v in table.bbox] for table in ruled_rows]
    margin_page = image.size if doc._rtl and not unruled and not (grids or rectified) else None
    record_lines = page is not None and page_class == "T5" and margin_page is not None
    scan_marks = settings.get("form_scan_marks") and page_class == "T5" and not camera_jpeg
    form_grid = doc._form_grid_recovery and page_class == "T5"
    form_before_table = any(table.leading_form_words for table in unruled)
    review_punctuation = (settings.get("boundary_punctuation") and doc.options.get("repairs", True) and page_class == "T5"
                          and not (doc._photo or camera_jpeg or grids or rectified or unruled or doc._hybrid)
                          and ("boundary_punctuation_review", index) not in doc._ocr_engines)
    if review_punctuation:
        from heocr.models import LINE_READER

        review_punctuation = getattr(doc._crnn, "sha256", None) == LINE_READER.sha256 and hasattr(engine, "recognize_line_batch")
    review_admin_marks = (doc.options.get("repairs", True) and doc._rtl and page_class == "T5"
                          and engine.lang == "heocr_modern_measured" and _line_model_reads(doc)
                          and not (doc._photo or camera_jpeg or doc._hybrid or page_failed or gated or historical)
                          and ("admin_marks_review", index) not in doc._ocr_engines)
    if review_admin_marks:
        from heocr.models import LINE_READER

        review_admin_marks = getattr(doc._crnn, "sha256", None) == LINE_READER.sha256 and hasattr(engine, "recognize_line_batch")
    rtl_number_commas = (settings.get("rtl_number_commas") and doc.options.get("repairs", True) and doc._rtl
                         and page_class == "T5" and not (doc._photo or camera_jpeg or rectified or gated)
                         and is_hebrew(result.lines))
    leader_option = settings.get("print_dot_leaders")
    cover_title = None
    print_dot_leaders = (leader_option is not False and doc.options.get("repairs", True)
                         and doc._rtl and page_class == "T5"
                         and not (doc._photo or camera_jpeg or page_failed or gated or settings.get("drop_leaders")))
    if print_dot_leaders and leader_option is None:
        from heocr.pdf.furniture import gazette_title_bottom

        cover_title = gazette_title_bottom(result.lines, gray.height)
        print_dot_leaders = cover_title is not None
    locate_layer = (page_class == "T3" and "text_layer_whitespace_draws_ink" in flags and doc.options.get("repairs", True)
                    and not (text.invisible or text.misdrawn_digits or _number_flags_enabled(doc)))
    locate_symbols = text.unmapped_symbols and not (text.invisible or doc.options.get("force_ocr"))
    line_records = (_OcrLineRecords() if locate_layer or locate_symbols or record_lines or gated or scan_marks or form_grid or form_before_table
                    or review_punctuation or review_admin_marks or check_scan_segments or rtl_number_commas or print_dot_leaders
                    or merged_rows else None)
    running = [line for line in result.lines if id(line) not in taken]
    late_rows = []
    if doc._rtl and not (doc._photo or camera_jpeg):
        from heocr.pdf.ocrfieldrows import detached, detached_on_tracks, header_reference

        fields = detached(running, scale, unruled) if not (grids or rectified) else {}
        if not page_failed:
            late = detached_on_tracks(running, scale, places.box, fields)
            reference = header_reference(running, page_image.width, page_image.height, places.box)
            header = (reference is not None and 0 not in fields and 0 not in late
                      and reference not in fields.values() and reference not in late.values())
            if header:
                late[0] = reference
            late_rows = [(id(running[i]), id(running[j]), header and i == 0) for i, j in late.items()]
            if late_rows and line_records is None:
                line_records = _OcrLineRecords()
        if fields:
            values = set(fields.values())
            running = [replace(_one_line([line, running[fields[i]]], i), paragraph=line.paragraph,
                               latin_runs_reread=line.latin_runs_reread + running[fields[i]].latin_runs_reread)
                       if i in fields else line for i, line in enumerate(running) if i not in values]
    if panels:
        for number, panel in enumerate(panels):
            held = {id(line) for line in panel.lines}
            top = min(line.bbox[1] for line in panel.lines)
            rest = [line for line in running if id(line) not in held]
            before = [line for line in rest if line.bbox[1] < top]
            after = [line for line in rest if line.bbox[1] >= top]
            body = [replace(line, paragraph=(f"panel:{number}:{side}:{line.paragraph[0]}", line.paragraph[1]))
                    for side, column in enumerate(panel.columns) for line in column]
            running = before + body + after
        columns = running
        flags = flags + ["reading_order_ocr_headed_panels"]
    gutter_scan = (page_class == "T5" and doc._rtl
                   and not (doc._photo or camera_jpeg or page_failed or grids or rectified or learned_grids))
    verify_gutters = settings.get("verified_gutters") and gutter_scan
    gutter_reread = settings.get("gutter_reread") and gutter_scan and _line_model_reads(doc)
    seams = {}
    if (verify_gutters or gutter_reread) and not (panels or unruled or late_rows or form_grid or gated or scan_marks):
        from heocr.pdf.verified_gutters import note_seams

        seams = note_seams(running, page_image.width)
        if seams and verify_gutters and line_records is None:
            line_records = _OcrLineRecords()
    # A gap inside a line can be the space before a marginal date. On scans with a
    # discarded layer, keep the original line boxes and their order through both passes.
    if (settings.get("ink_gap_split") and gutter_scan and not hidden_scan
            and not (panels or unruled or column_lists or form_grid or gated or scan_marks or time_up(doc))):
        from heocr.ocr.inkgaps import split_boxes

        protected = {key for left, right, _ in late_rows for key in (left, right)}
        if gutter_reread and seams:
            protected.update(id(line) for line in running if any(id(word) in seams for word in line.words))
        running, split_count = split_boxes(page_image, running, scale, protected=protected)
        if split_count:
            flags = flags + ["ocr_ink_gap_split"]
            signals["ocr_ink_gap_split"] = split_count
    from heocr.ocr import ordernet
    if doc._order and doc._rtl and not (doc._photo or camera_jpeg or page_failed or panels):
        with places.lines(running):
            ordered = ordernet.in_order(running, doc._order)
        if ordered is not None:
            running, column_lists = ordered, []
            columns = running
            flags = flags + ["reading_order_network"]
            signals["reading_order_network_sure"] = dict(ordernet.LAST)
    untabled = OcrResult(place_column_lists(running, column_lists))
    if ticks and image is ticks_on:
        untabled = tickboxes.put_back(untabled, tickboxes.outside(ticks, [t.bbox for t in grids], scale), scale * 72, place=places.box)
    if image is ticks_on:
        untabled = digitboxes.put_back(untabled, digit_rows, scale * 72, place=places.box)
    if columns is None and doc._rtl and not (doc._photo or camera_jpeg or page_failed):
        items = beside.in_items(untabled.lines)
        if items is not None:
            columns, untabled = items, OcrResult(items, untabled.line_model_sha256)
            flags = flags + ["reading_order_ocr_items"]
    level_tables = _level_ocr_tables(unruled, places)
    untabled.lines = _split_ocr_table_paragraphs(untabled.lines, unruled, places, level_tables)
    if doc._rtl and not (doc._photo or camera_jpeg or page_failed):
        from heocr.ocr.signatories import order_signatories

        signatories = order_signatories(untabled.lines, page_image.width, captions_only=bool(grids or rectified))
        if signatories is not None:
            untabled = OcrResult(signatories, untabled.line_model_sha256)
            flags = flags + ["reading_order_ocr_signatories"]
        if "reading_order_network" in flags and not rectified:
            from heocr.ocr.letterhead import order_letterhead

            letterhead = order_letterhead(untabled.lines, page_image.width, page_image.height)
            if letterhead is not None:
                untabled = OcrResult(letterhead, untabled.line_model_sha256)
                flags = flags + ["reading_order_ocr_letterhead"]
    if gutter_reread and seams:
        from heocr.pdf.verified_gutters import split_line_crops

        untabled.lines, split_crops = split_line_crops(untabled.lines, seams)
        if split_crops:
            flags = flags + ["ocr_gutter_reread"]
            signals["ocr_gutter_reread"] = split_crops
    if not (doc._photo or camera_jpeg or page_failed or historical):
        _raised_numbers(doc, gray, untabled.lines, numbers, engine)
    read = _ocr_blocks(doc, index, engine, untabled, scale, form_tables=form_tables, margin_page=margin_page,
                       line_records=line_records, places=places)
    with points.boxes(doc.blocks[first:]):
        paragraphs_ordered = columns is None and _order_ocr_paragraphs(doc.blocks, first)
    if paragraphs_ordered:
        flags = flags + ["reading_order_ocr_adjusted_unverified"]
    if columns is None and not (unruled or grids or rectified):
        if _order_ocr_bands(doc.blocks, first, image, scale, place=points.box):
            flags = flags + ["reading_order_ocr_bands_unverified"]
        elif record_lines and not hidden_scan and _order_ocr_gaps(doc.blocks, first, index, engine, scale, line_records, places=points):
            flags = flags + ["reading_order_ocr_disjoint_gaps_unverified"]
    if unruled:
        progress.stage(doc, "tables")
        row_blocks, in_rows = _ocr_row_tables(doc, index, engine, unruled, scale, page_image)
        if verify_gutters:
            from heocr.pdf.verified_gutters import locate_table, split_table

            located = split_cells = 0
            for block, table in zip(row_blocks, unruled, strict=True):
                located += locate_table(block, table, scale)
                split_cells += split_table(block, table, scale)
            if located or split_cells:
                flags = flags + ["ocr_verified_table_gutter"]
                signals["ocr_verified_table_gutter"] = {"located": located, "split": split_cells}
        _place_ocr_row_tables(doc, first, row_blocks, unruled, scale, points, level_tables, line_records)
        if toc_tables_to_lists(doc.blocks, first):
            flags = flags + ["ocr_contents_as_list"]
        read += in_rows
        if any(not table.horizontal_rules for table in unruled):
            flags = flags + ["unruled_tables"]
        if ruled_rows:
            flags = flags + ["ocr_horizontal_rule_tables"]
    if grids or rectified:
        if rectified_read is not None:
            t_blocks, in_cells = rectified_read
        else:
            form_probe = ()
            if (page is not None and page_class == "T5" and doc._rtl and not time_up(doc)
                    and any(needs_form_probe(image, grid, scale) for grid in grids)):
                try:
                    form_probe = engine.recognize(image, dpi=dpi).lines
                except OcrUnavailable:
                    pass
            table_image = reading_image if image is ticks_on else image
            if (page is not None and page_class == "T5" and doc._rtl and dpi == RENDER_DPI and engine.psm == 3
                    and not (page_failed or routes.pending(doc) or time_up(doc))
                    and all("table_open_sides_inferred" not in grid.flags for grid in grids)):
                from heocr.ocr.scan_gaps import bridge_scan_stroke_gaps

                table_image, bands = bridge_scan_stroke_gaps(table_image)
                if bands:
                    flags = flags + ["ocr_scan_table_stroke_gaps_bridged"]
                    signals["ocr_scan_table_dropout_bands"] = bands
            progress.stage(doc, "tables")
            t_blocks, in_cells = _ocr_tables(doc, index, engine, table_image, scale, grids,
                                            None if numbers is engine else numbers,
                                            **({"form_probe": form_probe} if form_probe else {}),
                                            **({"ticks": ticks} if ticks and image is ticks_on else {}))
        for block in t_blocks:
            tidy(block)  # D3g: learned proposals only; ruled grids are never reshaped
            desnake(block)
        _place_tables(doc, first, t_blocks)
        read += in_cells
        flags = flags + ["ocr_tables"]
        if any("table_cells_ink_unread" in t.flags for t in t_blocks):
            flags = flags + ["table_cells_ink_unread"]
    if historical is None and settings.get("line_v6") is not None:
        from heocr.ocr.line_models import read_page_lines as route_page_lines

        read += route_page_lines(doc, doc.blocks[first:], page_image, scale, engine)
    if _line_model_reads(doc):
        from heocr.ocr.crnn import read_page_lines, table_document

        line_options = {}
        if review_punctuation:
            from heocr.ocr.boundary_punctuation import Review

            line_options["punctuation"] = Review(doc, engine, line_records.by_line, index)
        if (settings.get("numeric_alternatives") and doc.options.get("repairs", True) and gutter_scan
                and round(scale * 72) >= 200 and not doc._hybrid and hasattr(engine, "recognize_line_batch")
                and ("numeric_alternatives_review", index) not in doc._ocr_engines):
            from heocr.models import LINE_READER
            from heocr.ocr.numeric_alternatives import Review as NumericReview

            if getattr(doc._crnn, "sha256", None) == LINE_READER.sha256:
                line_options["numeric_review"] = NumericReview(doc, engine, index)
        line_options["lists_reader"] = lambda: table_document(doc, engine)._crnn
        read += read_page_lines(doc, doc.blocks[first:], page_image, scale, **line_options)
        if getattr(doc, "_pointed_probe", None) is not None:
            signals["ocr_pointed_lines"], doc._pointed_probe = doc._pointed_probe, None
        if (numeric := line_options.get("numeric_review")) is not None:
            if changes := numeric.apply(round(scale * 72)):
                flags = flags + ["ocr_numeric_alternatives"]
                signals["ocr_numeric_alternatives"] = changes
        if review_admin_marks:
            from heocr.ocr.admin_marks import review

            changes, delta = review(doc, engine, doc.blocks[first:], line_records.by_line, page_image, scale, index)
            if changes:
                read += delta
                flags = flags + ["ocr_admin_marks"]
                signals["ocr_admin_marks"] = changes
        if check_scan_segments and not time_up(doc):
            from heocr.ocr.heh import review as review_heh
            from heocr.ocr.scan_segments import repair_words

            if boundaries := repair_words(gray, doc.blocks[first:], line_records.by_line, scale):
                flags = flags + ["ocr_scan_word_boundaries"]
                signals["ocr_scan_word_boundaries"] = dict(boundaries)
            if letters := review_heh(gray, doc.blocks[first:], line_records.by_line):
                flags = flags + ["ocr_detached_heh"]
                signals["ocr_detached_heh"] = letters
        if review_admin_marks:
            from heocr.ocr.bullet_colon import review as review_bullet_colon
            from heocr.ocr.contact_fields import review as review_contacts, review_separators
            from heocr.ocr.header_graphic import review as review_header_graphic
            from heocr.ocr.heading_letters import review as review_heading_letters
            from heocr.ocr.latin_parentheses import review as review_latin_parentheses
            from heocr.ocr.percentage_range_stop import review as review_percentage_range_stop
            from heocr.ocr.paired_quotes import review as review_quotes
            from heocr.ocr.raised_numbers import review as review_raised_numbers
            from heocr.ocr.repeated_heading import review as review_headings
            from heocr.ocr.slanted_quotes import review as review_slanted_quotes
            from heocr.ocr.small_heading import review as review_small_heading
            from heocr.ocr.underlined_comma import review as review_commas

            if changes := review_bullet_colon(gray, doc.blocks[first:], line_records.by_line):
                flags = flags + ["ocr_bullet_colon"]
                signals["ocr_bullet_colon"] = changes
            if contacts := review_contacts(doc.blocks[first:], line_records.by_line):
                flags = flags + ["ocr_contact_fields"]
                signals["ocr_contact_fields"] = contacts
            changes, delta = review_separators(doc, engine, doc.blocks[first:], line_records.by_line,
                                               gray, round(scale * 72))
            if changes:
                flags = flags + ["ocr_contact_separators"]
                signals["ocr_contact_separators"] = changes
                read += delta
            changes, delta = review_latin_parentheses(doc.blocks[first:], line_records.by_line, gray)
            if changes:
                flags = flags + ["ocr_latin_parentheses"]
                signals["ocr_latin_parentheses"] = changes
                read += delta
            if commas := review_commas(gray, doc.blocks[first:], line_records.by_line):
                flags = flags + ["ocr_underlined_comma"]
                signals["ocr_underlined_comma"] = commas
            if slanted := review_slanted_quotes(gray, doc.blocks[first:], line_records.by_line):
                flags = flags + ["ocr_slanted_quotes"]
                signals["ocr_slanted_quotes"] = slanted
            if changes := review_raised_numbers(gray, doc.blocks[first:], line_records.by_line):
                flags = flags + ["ocr_raised_number"]
                signals["ocr_raised_number"] = changes
            if changes := review_percentage_range_stop(gray, doc.blocks[first:], line_records.by_line):
                flags = flags + ["ocr_percentage_range_stop"]
                signals["ocr_percentage_range_stop"] = changes
            if quotes := review_quotes(doc.blocks[first:], line_records.by_line, gray):
                flags = flags + ["ocr_paired_quotes"]
                signals["ocr_paired_quotes"] = quotes
                read += quotes
            if review_heading_letters(gray, doc.blocks[first:], line_records.by_line):
                flags = flags + ["ocr_heading_letters"]
                signals["ocr_heading_letters"] = 1
            if removed := review_header_graphic(gray, doc.blocks[first:], line_records.by_line):
                flags = flags + ["ocr_header_graphic"]
                signals["ocr_header_graphic"] = 1
                read -= removed
            if not time_up(doc):
                delta = review_small_heading(gray, doc.blocks[first:], line_records.by_line, doc._crnn)
                if delta is not None:
                    flags = flags + ["ocr_small_heading"]
                    signals["ocr_small_heading"] = 1
                    read += delta
            if headings := review_headings(doc.blocks[first:], line_records.by_line, gray.height):
                flags = flags + ["ocr_repeated_heading"]
                signals["ocr_repeated_heading"] = headings
    elif getattr(doc, "_pointed_pass", False):  # the default model, no line model on this page: the pointed line reader where marks appear
        from heocr.ocr.crnn import pointed_blocks

        delta, probe = pointed_blocks(doc, doc.blocks[first:], page_image, scale)
        if probe is not None:
            read += delta
            signals["ocr_pointed_lines"] = probe
    if verify_gutters and seams:
        from heocr.pdf.verified_gutters import split_notes

        splits = split_notes(doc.blocks[first:], line_records.by_line, seams, scale)
        if splits:
            flags = flags + ["ocr_verified_note_gutter"]
            signals["ocr_verified_note_gutter"] = splits
    if stamps and image is ticks_on:
        unsure = [[v / scale for v in box] for box in overprint.covered(untabled.lines, stamps)]  # read, but not surely
        signals["ocr_under_stamps"] = {"places": [[round(v / scale, 1) for v in p.bbox] for p in stamps],
                                       "unsure": [[round(v, 1) for v in box] for box in unsure]}
        flags = flags + ["ocr_under_stamps_read"]
        for box in unsure:
            _flag_blocks_at(doc, first, box, "covered_by_stamp")
        own = [] if page_failed else overprint.stamp_lines(engine, inked, reading_image, stamps, scale * 72, lambda: time_up(doc))
        if own:
            if check_scan_segments and doc.options.get("check_numbers", True):
                overprint.check_stamp_phone(own, inked, engine, doc._crnn, scale, lambda: time_up(doc))
            stamp_start = len(doc.blocks)
            read += _ocr_blocks(doc, index, engine, OcrResult(own), scale, flags=["ocr_stamp_text"])
            combined, removed = overprint.coalesce(doc.blocks[first:stamp_start], doc.blocks[stamp_start:], untabled.lines, scale)
            doc.blocks[first:] = combined
            read -= removed
        if review_admin_marks and not time_up(doc):
            if borders := overprint.review_border(doc.blocks[first:], stamps, inked, reading_image, scale):
                flags = flags + ["ocr_stamp_border"]
                signals["ocr_stamp_border"] = borders
                read -= borders
    if digit_rows:
        signals["ocr_digit_boxes"] = {"read": sum(r.text is not None for r in digit_rows), "unsure": sum(r.text is None for r in digit_rows),
                                      "check_digit": [[round(v / scale, 1) for v in r.bbox] for r in digit_rows if not r.check]}
        for row in digit_rows:
            if row.text is None:
                doc.unread.append(Unread(scope="part_line", reason="digit_boxes_unsure", page=index,
                                         bbox=[v / scale for v in row.bbox], detail="a number in boxes: the readings do not agree"))
            elif not row.check:  # read, and the same three times: a place to check, not missing text
                _flag_blocks_at(doc, first, [v / scale for v in row.bbox], "digit_boxes_check_digit")
    if ticks and image is ticks_on:
        for block in doc.blocks[first:]:
            if block.kind != "table" and any(sign in block.text for sign in tickboxes.SIGNS):
                block.flags.append("ocr_checkbox")
        signals["ocr_checkboxes"] = tickboxes.record(ticks, scale)
        for box in ticks:
            if box.state is None:
                doc.unread.append(Unread(scope="part_line", reason="checkbox_state_unsure", page=index,
                                         bbox=[v / scale for v in box.bbox], detail="a tick box: empty or marked is not clear"))
    entries = []
    if form_image is not None and not page_failed and not time_up(doc):
        from heocr.pdf.formtext import recover_colored_form_entries

        tables = [[v * scale for v in block.bbox] for block in doc.blocks[first:] if block.kind == "table"]
        crnn_read: list[str] = []
        entries = recover_colored_form_entries(engine, form_image, gray, result, tables, dpi, lambda: time_up(doc),
                                               crnn=doc._crnn, crnn_read=crnn_read)
        if entries:
            read += _ocr_blocks(doc, index, engine, OcrResult(entries), scale,
                                flags=["ocr_form_entry", *(["crnn_form_entry_read"] if crnn_read else [])])
            flags = flags + ["ocr_form_entries_recovered"]
    if gated:
        read += hybrid.read_lines(doc, doc.blocks[first:], page_image, line_records, signals)
        if signals["ocr_hybrid_lines"]["changed"]:
            flags = flags + ["ocr_hybrid_unverified"]
    if scan_marks and not page_failed and not time_up(doc):
        from heocr.pdf.form_marks import collect

        collect(doc, doc.blocks[first:], image, line_records.by_line)
    if form_grid:
        for block in doc.blocks[first:]:
            for line in block.lines or ():
                if reading := line_records.by_line.get(id(line)):
                    line._form_grid_words = tuple((word.text, word.bbox) for word in reading.words)
    flagger = None if page_failed or rectified else _number_flagger(doc, engine)
    if flagger is not None:
        # Words, not lines: a line's box would hide a number dropped from between its words. Tables are left to
        # their cells.
        words = [box for line in [*result.lines, *entries] for box in ([w.bbox for w in line.words] or [line.bbox])]
        tables_px = [[v * scale for v in block.bbox] for block in doc.blocks[first:] if block.kind == "table" and block.bbox]
        tables_px += [[v * scale for v in grid.bbox] for grid in [*grids, *learned_grids]]
        critical = [line.bbox for line in result.lines if numberflags.priority(line.text) == 0]
        if _flag_numbers_outside(doc, index, flagger, engine, gray, words + tables_px, words, scale, critical):
            flags = flags + ["number_flags_capped"]
    if rtl_number_commas:
        from heocr.ocr.rtl_number_commas import apply

        apply(doc, doc.blocks[first:], line_records.by_line, gray)
    if print_dot_leaders and not time_up(doc):
        from heocr.ocr.dot_leaders import apply as read_dot_leaders

        counts, leader_chars = read_dot_leaders(doc, doc.blocks[first:], line_records.by_line, gray, scale * 72,
                                                below_title=cover_title)
        read += leader_chars
        if counts:
            flags = flags + ["ocr_printed_dot_leaders"]
            signals["ocr_printed_dot_leaders"] = counts
    separated = ocrmerged.separate(engine, page_image, merged_rows, doc.blocks[first:], line_records.by_line if line_records else {}, scale * 72,
                                   reader=doc._crnn if _line_model_reads(doc) else None, stop=lambda: time_up(doc))
    if separated.lines:
        read += separated.characters
        flags = flags + ["ocr_merged_rows_separated"]
    # What was reported for a place before is read now, or is part of a place where both rows are in doubt: one report for it is enough.
    for reason, boxes, now, share in (("ocr_short_text_unread", spots_unread, separated.words, 0.5),
                                      ("ocr_line_unread", lines_unread, separated.words, 0.8),
                                      ("ocr_line_unread", lines_unread, separated.unread, 0.8)):
        settled = [box for box in boxes if ocrfound.covered(box, now) >= share]
        if settled:
            settled_boxes = [[v / scale for v in box] for box in settled]
            doc.unread[first_unread:] = [entry for entry in doc.unread[first_unread:]
                                         if entry.reason != reason or entry.bbox not in settled_boxes]
            boxes[:] = [box for box in boxes if box not in settled]
            if not boxes:
                flags = [flag for flag in flags if flag != reason]
    for box in separated.unread:
        doc.unread.append(Unread(scope="line", reason="ocr_line_unread", page=index, bbox=[v / scale for v in box],
                                 detail="the page layout ran two rows together into one line; the text lacks what stands here, one of them or both"))
    if separated.unread and not lines_unread:
        flags = flags + ["ocr_line_unread"]
    lines_unread = lines_unread + separated.unread
    if settings.get("official_order") and doc._rtl and not (page_failed or learned_grids):
        from heocr.pdf import page_foot

        if page_foot.order_blocks(doc.blocks, first):
            flags = flags + ["ocr_page_foot_last"]
    if grids and not (page_failed or rectified):
        from heocr.ocr import amount_marks

        # The copy for reading prose has the ruled tables painted out.
        amount_marks.check(doc, doc.blocks[first:], image, scale, flags, signals)
    if locate_layer or locate_symbols:
        # Project word boxes after the line reader, before undoing any page turns.
        for block in doc.blocks[first:]:
            for line in block.lines or ():
                if reading := line_records.by_line.get(id(line)):
                    if locate_layer:
                        line.number_boxes = numberflags.number_locations(line.text, reading.words, lambda box: [v / scale for v in box])
                    if locate_symbols:
                        line._symbol_words = tuple((w.text, [v / scale for v in w.bbox]) for w in reading.words)
    small_lists = [(table, given) for table in small_lists if (given := cells_from_text(doc.blocks, first, table, scale))]
    if deskew:
        center = (image.size[0] / 2 / scale, image.size[1] / 2 / scale)
        _unrotate_records(doc, first_block, first_unread, index, deskew, center)
    if quarter_turn:
        _unquarter_records(doc, first_block, first_unread, index, quarter_turn, size_before_turn)
    if photo_turn is not None:
        _unturn_photo_records(doc, first_block, first_unread, index, photo_turn, turned_size, (width, height))
    if settings.get("footer_order"):
        from heocr.pdf.furniture import order_isolated_ocr_footer

        if order_isolated_ocr_footer(doc.blocks, first, width, height):
            flags = flags + ["ocr_footer_order_adjusted"]
    if settings.get("official_order") and doc._rtl and not (page_failed or doc._photo or camera_jpeg or learned_grids):
        from heocr.pdf.furniture import order_official_folio

        if order_official_folio(doc.blocks, first, width, height):
            flags = flags + ["ocr_official_folio_order"]
    if any([put_list(doc.blocks, first, table, given) for table, given in small_lists]):  # last: the page is in order
        flags = flags + ["unruled_tables", "ocr_lists_in_columns"]
    if learned_grids and not time_up(doc):
        # Let the plain page finish before appending cell readings. Interleaving
        # these blocks could split a field that spans consecutive text blocks.
        first_learned, first_cell_unread = len(doc.blocks), len(doc.unread)
        learned_blocks, learned_chars = _ocr_tables(
            doc, index, engine, image, scale, learned_grids, None if numbers is engine else numbers,
        )
        for block in learned_blocks:
            tidy(block)
            desnake(block)
            block.flags.append("ocr_table_supplement")
        doc.blocks.extend(learned_blocks)
        if deskew:
            _unrotate_records(doc, first_learned, first_cell_unread, index, deskew, center)
        if quarter_turn:
            _unquarter_records(doc, first_learned, first_cell_unread, index, quarter_turn, size_before_turn)
        if photo_turn is not None:
            _unturn_photo_records(doc, first_learned, first_cell_unread, index, photo_turn, turned_size, (width, height))
        read += learned_chars
        flags = flags + ["ocr_tables"]
        if any("table_cells_ink_unread" in block.flags for block in learned_blocks):
            flags = flags + ["table_cells_ink_unread"]
    if page_class == "T4":
        flags = flags + ["text_layer_ignored"]
    elif page_class == "T3":
        flags = flags + ["text_layer_ignored_broken_mapping"]
    found = read > 0 or (doc._crnn is None and bool(result.lines))  # text read in table cells counts (D3e)
    if not found:
        flags = flags + ["ocr_found_no_text"]
        doc.unread.append(Unread(scope="page", reason="ocr_found_no_text", page=index, detail=f"class {page_class}"))
    if short and found:
        flags = flags + ["ocr_short_for_ink"]
        doc.unread.append(
            Unread(scope="page", reason="ocr_short_for_ink", page=index, detail=f"{outside_share:.0%} of the ink lies outside every OCR line")
        )
    doc.pages.append(
        Page(index, width, height, page_class, "ocr", signals,
             {"chars_total": text.chars_total, "chars_read": 0, "chars_ocr": read,
              "ink_outside_ocr_share": outside_share,
              **({"ocr_form_entries_recovered": len(entries)} if entries else {}),
              **({"ocr_same_column_lines_recovered": recovered_lines} if recovered_lines else {}),
              **({"ocr_photo_gap_lines_recovered": photo_gap_lines} if photo_gap_lines else {}),
              **({"ocr_short_text_recovered": spots_read} if spots_read else {}),
              **({"ocr_short_text_unread": len(spots_unread)} if spots_unread else {}),
              **({"ocr_pixel_lines_recovered": pixel_gap_lines} if pixel_gap_lines else {}),
              **({"ocr_skipped_lines_read": skipped_lines} if skipped_lines else {}),
              **({"ocr_merged_rows_separated": separated.lines} if separated.lines else {}),
              **({"ocr_line_unread": len(lines_unread)} if lines_unread else {}),
              **({"ocr_contained_fragments_removed": fragments_removed} if fragments_removed else {}),
              **({"ocr_camera_line_fragments_joined": joined_camera_lines} if joined_camera_lines else {}),
              **({"number_words_reread": number_words[0], "number_words_replaced": number_words[1]} if number_words else {}),
              **({"page_number_tokens": page_numbers[0], "page_number_words_replaced": page_numbers[1]} if page_numbers else {}),
              "status": "ocr" if found and not (short or page_failed or spots_unread or lines_unread) else "partial" if found else "unread"}, flags,
             ink_unread=bool(spots_read and mostly_unread), letters_added=letters_added)
    )
    if late_rows:
        records = {id(reading): line for block in doc.blocks[first_block:] for line in block.lines or ()
                   if (reading := line_records.by_line.get(id(line))) is not None}
        pairs = [(records[i], records[j], header) for i, j, header in late_rows if i in records and j in records]
        return (pairs, line_records.by_line) if pairs else None
    return None


# Unruled tables on OCR pages (``heocr.pdf.ocrrows``): off, the table stays as OCR text.
OCR_TABLE_ROWS = True


def _envelope_of(cell_boxes) -> list[float]:
    boxes = [box for row in cell_boxes for box in row]
    return [min(b[0] for b in boxes), min(b[1] for b in boxes), max(b[2] for b in boxes), max(b[3] for b in boxes)]


def _ocr_row_tables(doc: Document, index: int, engine, tables: list[TableRows], scale: float, image=None,
                    found=None) -> tuple[list[Block], int]:
    """Table blocks for unruled tables found in an OCR result, their cells in rows. Returns the
    blocks and their characters. With ``image``, the page they were found on, a line model reads the cells, unless
    ``found`` has their text already, as ``crnn.read_row_tables`` gives it."""
    from heocr.ocr import crnn

    if image is not None and tables:
        doc = crnn.table_document(doc, engine)
    to_pt = 1 / scale
    remember_figures = doc._crnn is not None and not doc._photo and round(scale * 72) < ocrretryfigures.RETRY_DPI
    blocks: list[Block] = []
    read = 0
    by_model, noted = {}, {}  # the pieces with the model's text, and what it read differently in pieces that keep Tesseract's
    if found is not None or image is not None and _line_model_reads(doc):
        found = crnn.read_row_tables(doc, image, tables) if found is None else found
        by_model = {piece: entry for piece, entry in found.items() if entry[0] is not None}
        noted = {piece: entry for piece, entry in found.items() if entry[0] is None}
    for table in tables:
        cells = [[Cell("\n".join(by_model.get(id(piece), (piece.text,))[0] for piece in cell),
                       colspan=table.spans.get((r, c), 1),
                       rowspan=table.rowspans.get((r, c), 1),
                       flags=[UNCONFIRMED] * any(word.unconfirmed and (id(piece) not in by_model or word.text in by_model[id(piece)][0].split())
                                                 for piece in cell for word in piece.words))
                  for c, cell in enumerate(row)] for r, row in enumerate(table.rows)]
        differ = []
        for r, row in enumerate(table.rows):
            for c, cell in enumerate(row):
                if any(id(piece) in by_model for piece in cell):
                    cells[r][c].flags.append("crnn_cell_read")
                entries = [entry for piece in cell if (entry := (by_model.get(id(piece)) or noted.get(id(piece), (None, None)))[1])]
                if entries:
                    cells[r][c].flags.append(crnn.NUMBER_FLAG)
                    differ += [{**entry, "bbox": [round(v * to_pt, 2) for v in entry["bbox"]], "row": r, "column": c} for entry in entries]
        for row, pieces in zip(cells, table.rows):
            for cell, held in zip(row, pieces):
                if held and (remember_figures or cell.flags and doc._photo):
                    place = [v * to_pt for v in (*(min(piece.bbox[k] for piece in held) for k in (0, 1)),
                                                  *(max(piece.bbox[k] for piece in held) for k in (2, 3)))]
                    if cell.flags and doc._photo:  # its place is named if the figure is dropped
                        cell.bbox = place
                    if remember_figures:
                        cell._scan_box = place
                        if all(id(piece) in by_model for piece in held):
                            digits = ocrretryfigures.located((word for piece in held for word in piece.words),
                                                           lambda box: [v * to_pt for v in box])
                            raw = [figure for piece in held for figure in by_model[id(piece)][2]]
                            cell._scan_digits = ocrretryfigures.corroborated(digits, cell.text, raw)
        if table.cell_boxes is not None:  # the grid is known: each cell's place, for joining it to the next page
            for row, places_px in zip(cells, table.cell_boxes):
                for cell, place in zip(row, places_px):
                    cell.bbox = [round(v * to_pt, 2) for v in place]
        read += sum(1 for row in cells for cell in row for ch in cell.text if not ch.isspace())
        replaced = sum(line.numbers_replaced for line in table.lines)
        readings = [r for line in table.lines for r in line.number_readings]
        if by_model:  # what an earlier reading of a number says holds only for text the model left as it was
            left = defaultdict(set)
            for piece in (piece for row in table.rows for cell in row for piece in cell):
                if id(piece) not in by_model:
                    left[id(piece.line)].update(piece.text.split())
            readings = [r for line in table.lines for r in line.number_readings if set(str(r["second"]).split()) & left[id(line)]
                        or r.get("used") is False and set(str(r["first"]).split()) & left[id(line)]]
            replaced = min(replaced, sum(r.get("used") is not False for r in readings))
        readings += differ
        blocks.append(
            Block(
                kind="table",
                cells=cells,
                page=index,
                # A grid the detector placed spans its frame, not only the text in it: the next page's part is joined by it.
                bbox=[v * to_pt for v in (_envelope_of(table.cell_boxes) if table.cell_boxes else table.bbox)],
                source="ocr",
                tool=engine.version,
                direction="rtl" if doc._rtl else "ltr",
                ocr={**block_ocr(engine, table.lines), "dpi": round(scale * 72, 1), **({"number_words_replaced": replaced} if replaced else {}),
                     **({"duplicate_lines_dropped": table.duplicates} if table.duplicates else {})},
                checks=({"number_readings": readings} if readings else {})
                | ({"scan_table": {"score": table.detector_score}} if table.detector_score is not None else {}) or None,
                flags=["ruled_table" if table.closed else "table_horizontal_rules" if table.horizontal_rules else "unruled_table", "ocr_unverified"]
                + (["scan_table_detected"] if table.detector_score is not None else [])
                + (["ocr_row_major_table"] if table.row_major else [])
                + (["render_dpi_reduced"] if scale * 72 < RENDER_DPI else [])
                + (["wrapped_table_headings"] if table.header_rows else [])
                + (["ocr_wrapped_rule_body"] if table.wrapped_body else [])
                + (["numbers_from_second_reading"] if replaced else [])
                + [UNCONFIRMED] * any(UNCONFIRMED in cell.flags for row in cells for cell in row)
                + (_readers_differ(table.lines) or ([crnn.NUMBER_FLAG] if differ else []))
                + _unsure_marks(table.lines),
                repairs=_turned_marks(table.lines),
                _scan_signature=table.link_signature,
            )
        )
    return blocks, read


def _without(image, scale: float, boxes, *, polygons=()) -> object:
    """A copy of the page image with the given boxes (points) painted in the paper's own grey
    (``paper_level``: not white, which a global threshold would split the page on)."""
    from PIL import ImageDraw

    # Only grey and RGB images take a grey fill as is: in RGBA the fill's fourth value would be the
    # alpha, and in "P" a palette index. Anything else is read as RGB first.
    out = image.copy() if image.mode in ("L", "RGB") else image.convert("RGB")
    level = paper_level(image)
    fill = level if out.mode == "L" else (level, level, level)
    draw = ImageDraw.Draw(out)
    for x0, y0, x1, y1 in boxes:
        draw.rectangle([(x0 - 2) * scale, (y0 - 2) * scale, (x1 + 2) * scale, (y1 + 2) * scale], fill=fill)
    for polygon in polygons:
        draw.polygon(polygon, fill=fill)
    return out


def _validated_rectified_tables(doc: Document, index: int, engine, rectified, scale: float, numbers, page_size) -> tuple[list[Block], int] | None:
    """Stage isolated reads before committing a projective mask to the page."""
    before = len(doc.unread)
    factor = min(1, CELL_TEXT_PAGE_EDGE / max(page_size))
    blocks, chars = _ocr_tables(doc, index, engine, rectified.image, rectified.cell_scale or scale, [rectified.grid],
                                None if numbers is engine else numbers, text_scale=factor)
    unread = doc.unread[before:]
    rows = [row for block in blocks for row in block.cells]
    read_rows = [row for row in rows if any(cell.text.strip() for cell in row)]
    # An inked row may yield only ruling marks such as "|". Require a letter or digit in each read row.
    if (not read_rows
            or not all(any(ch.isalnum() for cell in row for ch in cell.text) for row in read_rows)
            or any("ocr_failed" in cell.flags for row in rows for cell in row)
            or any(entry.reason == "table_row_ink_unread" for entry in unread)):
        del doc.unread[before:]
        return None
    for block in blocks:
        block.bbox = rectified.source_box(block.bbox, scale)
        _move_table_cells(block, lambda box: rectified.source_box(box, scale))
    for entry in unread:
        if entry.bbox is not None:
            entry.bbox = rectified.source_box(entry.bbox, scale)
    return blocks, chars


def _cell_number_boxes(text, result, geometry, window, scale, offset):
    """Project matched cell words through crop and resize geometry to page points."""
    if result is None:
        return None
    lines = [line for line in result.lines if line.text.strip()]
    if "\n".join(line.text for line in lines) != text:
        return None  # the emitted cell came from a different reading

    (crop_x, crop_y), (step_x, step_y) = geometry
    left, top, right, bottom = window

    def placed(box):
        return numberflags.project_word_box(
            [box[0] * step_x + crop_x, box[1] * step_y + crop_y,
             box[2] * step_x + crop_x, box[3] * step_y + crop_y],
            (0, 0), (right - left, bottom - top), scale,
        )

    found, start = [], 0
    dx, dy = left / scale + offset[0], top / scale + offset[1]
    for line in lines:
        for item in numberflags.number_locations(line.text, line.words, placed):
            item["start"] += start
            item["end"] += start
            item["bbox"] = [v + (dy if i % 2 else dx) for i, v in enumerate(item["bbox"])]
            found.append(item)
        start += len(line.text) + 1
    return found


def _cell_to_read(image, box, scale: float, ticks, own_line: bool = True) -> tuple:
    """(a cell's image for OCR, or None without ink; whether its ink is faint; the tick boxes in it, painted out). With
    ``own_line`` a line along the cell's side is ink too: it can be a pen's (``cells_with_a_line_of_their_own``).
    Without a grid there is no neighbouring cell to confirm that a line continues."""
    crop = cell_crop(image, box, scale, whole=True)
    in_cell = tickboxes.in_window(ticks, cell_window(image, box, scale, whole=True)) if ticks else []
    if in_cell:
        crop = tickboxes.without_boxes(crop, in_cell, round(scale * 72))
    # What the wider crop takes in belongs to the letters of the plain one: it makes no blank cell a written one.
    plain = crop if in_cell else cell_crop(image, box, scale)
    inked = cell_has_ink(plain)
    if not inked and not cell_has_faint_ink(plain):
        return None, False, in_cell
    if not own_line and cell_has_only_lines(plain, scale, at_side=True):
        return None, False, in_cell
    if inked:
        return crop, False, in_cell
    # Ink too light for the ink test: read with its contrast stretched, and flagged so.
    return faint_cell_image(crop), True, in_cell


def _cells_ahead(engine, numbers, image, scale: float, grids, text_scale, ticks) -> None:
    """Read ahead the cells ``_ocr_tables`` will read, and the second readings of their numbers, so that they share a few
    processes. It decides nothing: a crop it leaves out is read when its cell is, and one too many is dropped."""
    if not isinstance(engine, Tesseract):
        return
    dpi = round(scale * 72)
    cells = []
    for grid in grids:
        own_line = cells_with_a_line_of_their_own(grid)
        for cell in (cell for row in grid.rows for cell in row if not cell["placeholder"]):
            crop = _cell_to_read(image, cell["box"], scale, ticks, id(cell) in own_line)[0]
            if crop is not None:
                if text_scale is not None:
                    crop = isolated_cell_text(crop, text_scale)
                cells.append((crop, cell_psm(crop)))
    engine.read_ahead((crop, dpi, psm) for crop, psm in cells)
    texts = [(crop, psm, "\n".join(line.text for line in made.lines if line.text.strip()))
             for crop, psm in cells if (made := engine.made_ahead(crop, dpi, psm)) is not None]

    def trial(asking):
        for crop, psm, text in texts:
            half = second = None
            waiting = False
            if CELL_HALF_READING and _number_like_cell(text):
                try:
                    half = _half_number_reading(asking, crop, dpi)
                except ReadLater:
                    waiting = True
            if any(ch.isdigit() for ch in text):
                try:
                    second = _second_number_reading(asking, crop, dpi, psm, {"text": text}, [], Counter())
                except ReadLater:
                    waiting = True
            if half is not None and not waiting:
                try:
                    _take_half_reading(half, second[0] if second else text, second[2] if second else None, asking, crop, dpi)
                except ReadLater:
                    pass

    read_wanted(numbers, trial)


def _ocr_tables(doc: Document, index: int, engine, image, scale: float, grids, numbers=None, offset=(0.0, 0.0), *, text_scale=None, form_probe=(), ticks=()) -> tuple[list[Block], int]:
    """Table blocks for ruled tables found in a page image, each inked cell OCR'd as its own region.

    With ``numbers`` (the number model), a cell whose reading holds digits is read a second time.
    ``offset`` (points) places an image that is a crop of the page (an image region, T6).
    ``text_scale`` enables tight, padded text crops inside rectified cells.
    """
    from heocr.ocr.crnn import table_document
    from heocr.ocr.plusminus import checked_reading, number_value

    if grids:
        doc = table_document(doc, engine)
    if redactions := regiontext.redacted_cells(image, scale, grids):
        # OCR reads a blacked-out box as a symbol or two: no reader sees it.
        image = regiontext.blank_boxes(image, redactions, max(2, round(regiontext.REDACTION_PAD_PT * scale)))
    ox, oy = offset
    layout = (doc._ocr_settings or {}).get("layout") == "v1"
    locate_numbers = _number_flags_enabled(doc)
    flagger = _number_flagger(doc, engine) if grids else None
    dpi = round(scale * 72)
    blocks: list[Block] = []
    read = 0
    if doc._deadline is None or (_small_grid_batch(grids) and time_left(doc) >= BATCH_RESERVE_SECONDS):
        _cells_ahead(engine, numbers, image, scale, grids, text_scale, ticks)
    pending_checks = []
    for grid in grids:
        rows: list[list[Cell]] = []
        lines_all = []
        unread_cells = 0
        psms: Counter = Counter()
        preserved = 0
        final_nuns = Counter()
        checks = {"numbers": 0, "agreed": 0, "disagreed": 0, "read_by_number_model": 0}
        cell_numbers: list[dict] = []  # cells whose figures Tesseract and the line model read differently
        own_line = cells_with_a_line_of_their_own(grid)
        for row in grid.rows:
            ordered = sorted(row, key=lambda cell: -cell["col"] if doc._rtl else cell["col"])
            out_row: list[Cell] = []
            inked = empty = 0
            for cell in ordered:
                if cell["placeholder"]:
                    out_row.append(Cell("", colspan=cell["colspan"], flags=["merged_above"]))
                    continue
                x0, y0, x1, y1 = cell["box"]
                cell_bbox = [x0 + ox, y0 + oy, x1 + ox, y1 + oy]
                crop, faint, in_cell = _cell_to_read(image, cell["box"], scale, ticks, id(cell) in own_line)
                if crop is None:
                    signs = tickboxes.in_cell("", None, in_cell, dpi)
                    out_row.append(Cell(signs, colspan=cell["colspan"], rowspan=cell["rowspan"], bbox=cell_bbox,
                                        flags=[*(["ocr_checkbox"] if in_cell else []), *(["redaction_box"] if cell.get("redacted") else [])]))
                    read += len(signs.replace(" ", ""))
                    continue
                inked += 1
                cell_image = crop
                native_crop = crop if text_scale is not None and text_scale < 1 else None
                geometry = ((0, 0), (1, 1))
                if text_scale is not None:
                    if locate_numbers:
                        crop, origin, pixel_scale = isolated_cell_text_geometry(crop, text_scale)
                        geometry = origin, pixel_scale
                    else:
                        crop = isolated_cell_text(crop, text_scale)
                psm = cell_psm(crop)
                result = None
                try:
                    result = engine.recognize(crop, dpi=dpi, psm=psm)
                    text = "\n".join(line.text for line in result.lines if line.text.strip())
                    cell_flags = []
                except OcrUnavailable:
                    text, cell_flags = "", ["ocr_failed"]
                if result is not None and not text and psm == LINE_PSM and native_crop is None and not time_up(doc):
                    # Solid boxes over names can join a cell's lines into one band of ink: Tesseract finds nothing in "one line".
                    try:
                        block = engine.recognize(crop, dpi=dpi, psm=CELL_PSM)
                    except OcrUnavailable:
                        pass
                    else:
                        block_text = "\n".join(line.text for line in block.lines if line.text.strip())
                        if ((block.mean_confidence or 0) >= REGION_MIN_CONFIDENCE
                                and sum(ch.isalnum() for ch in block_text) >= 2):
                            psm, result, text = CELL_PSM, block, block_text
                            cell_flags.append("ocr_cell_block_retry")
                if result is not None and not text and native_crop is not None and not time_up(doc):
                    # Reducing a rectified crop can erase weak strokes in an otherwise readable cell.
                    if locate_numbers:
                        native_crop, origin, pixel_scale = isolated_cell_text_geometry(native_crop, 1)
                        native_geometry = origin, pixel_scale
                    else:
                        native_crop = isolated_cell_text(native_crop, 1)
                    native_psm = cell_psm(native_crop)
                    try:
                        native = engine.recognize(native_crop, dpi=dpi, psm=native_psm)
                    except OcrUnavailable:
                        pass
                    else:
                        native_text = "\n".join(line.text for line in native.lines if line.text.strip())
                        if ((native.mean_confidence or 0) >= REGION_MIN_CONFIDENCE
                                and any(ch.isalnum() for ch in native_text)):
                            crop, psm, result, text = native_crop, native_psm, native, native_text
                            if locate_numbers:
                                geometry = native_geometry
                            cell_flags.append("ocr_cell_native_scale_retry")
                widened = True
                if (result is not None and not any(ch.isalnum() for ch in text) and text_scale is None and not in_cell
                        and not time_up(doc)):
                    plain = cell_crop(image, cell["box"], scale)
                    if plain.size != crop.size:  # the wider crop gave no letter and no digit: the plain one decides
                        plain = faint_cell_image(plain) if faint else plain
                        try:
                            again = engine.recognize(plain, dpi=dpi, psm=cell_psm(plain))
                        except OcrUnavailable:
                            pass
                        else:
                            again_text = "\n".join(line.text for line in again.lines if line.text.strip())
                            if again_text != text:
                                crop, psm, result, text, widened = plain, cell_psm(plain), again, again_text, False
                if layout and result is not None:
                    if not time_up(doc):
                        padded = ocr_layout.clip_guard(engine, crop, dpi, result, psm=psm)
                        if padded is not None:
                            result = padded
                            cell_flags.append("ocr_layout_clip_guard")
                    if doc._rtl and ocr_layout.normalize_ltr(result.lines):
                        cell_flags.append("ocr_layout_ltr_runs")
                    text = "\n".join(line.text for line in result.lines if line.text.strip())
                tesseract_text = text
                cell_crnn = False
                if doc._crnn is not None and result is not None and result.lines:
                    from heocr.ocr.crnn import NUMBER_FLAG, LineReading, figures_differ, number_reading, reread_lines

                    reading = reread_lines(doc, crop, result.lines)
                    if reading is not None and any(line.text.strip() for line in reading):
                        whole = LineReading("\n".join(line.text for line in reading if line.text.strip()),
                                            tuple(figure for line in reading for figure in line.figures),
                                            signs=tuple(" ".join(filter(None, side)) for side in zip(*(line.signs for line in reading))))
                        if figures_differ(text, whole.text) or any(whole.signs):
                            cell_flags.append(NUMBER_FLAG)
                            entry = number_reading([(w.text, w.confidence) for line in result.lines for w in line.words],
                                                   text, whole, cell_bbox)
                            cell_numbers.append({**entry, "row": len(rows), "column": len(out_row)})
                        if any(line.confidence is not None for line in reading) or whole.text != text:  # else every line of it stayed Tesseract's
                            text, cell_crnn = whole.text, True
                            cell_flags.append("crnn_cell_read")
                if result is not None and not cell_crnn and any(line.word_order_restored for line in result.lines):
                    cell_flags.append("ocr_word_order")
                psms[psm] += 1
                if result is not None:
                    lines_all.extend(result.lines)
                if faint:
                    cell_flags.append("faint_ink_read")
                line_sign = (bool(text.strip()) and not _LINE_FIGURE.match(text.strip())
                             and cell_has_only_lines(cell_image, scale))
                if line_sign and not _LINE_SIGN.match(text.strip()):
                    # A divider the grid does not have, or a cell struck out with a pen: ink, but no such text.
                    text, cell_crnn, line_sign = "", False, False
                    cell_flags = [flag for flag in cell_flags if flag != "crnn_cell_read"]
                if not text.strip():
                    empty += 1
                    cell_flags.append("ocr_empty_with_ink")
                readings = None
                if numbers is not None and numbers is not engine and CELL_HALF_READING and _number_like_cell(text):
                    # Read at half resolution first, before the cell's own second reading decides.
                    half = _half_number_reading(numbers, crop, dpi)
                else:
                    half = None
                second = None
                first = {"model": "crnn" if cell_crnn else engine.lang, "text": text,
                         "confidence": None if cell_crnn else (result.mean_confidence if text.strip() else None)}
                # A number-only model cannot adjudicate an entire Hebrew sentence.
                # Keep checking isolated amounts and any digits the readers disagree on.
                corroborated = (cell_crnn and _prose_cell(text) and _line_fold(text) == _line_fold(tesseract_text))
                checked = not corroborated and numbers is not None and any(ch.isdigit() for ch in text)
                # The line reader misreads far fewer figures than the number model: another reading can put its
                # figure in doubt, but does not take its place.
                line_reader_figure = cell_crnn and any(ch.isdigit() for ch in text)
                if checked:
                    text, readings, second = _second_number_reading(numbers, crop, dpi, psm, first, cell_flags, checks)
                    if readings and line_reader_figure:
                        text = first["text"]
                        checks["read_by_number_model"] -= 1
                        checks["disagreed"] += 1
                        cell_flags[:] = [f for f in cell_flags if f != "number_read_by_number_model"] + ["number_disagreement"]
                    elif readings:
                        text = _with_marks(result, text)
                if half is not None:
                    half_text = checked_reading(text, half["text"])
                    taken = (not line_reader_figure and half_text != text
                             and _take_half_reading(half, text, second, numbers, crop, dpi))
                    if taken:
                        checks["read_by_number_model"] += 1
                        cell_flags[:] = [f for f in cell_flags if f not in ("number_disagreement", "ocr_empty_with_ink")] + ["number_read_at_half_resolution"]
                        readings = [r for r in (readings or [first, second]) if r is not None] + [half]
                        if not text.strip():
                            empty -= 1
                        text = _with_marks(result, half_text)
                        second = half
                # A third reading that agrees with the cell's text confirms it.
                confirmed = half is not None and half["text"] == text.strip()
                if checked and second is not None and not confirmed:
                    if _unconfirmed(first, second):
                        # Two independent readings that disagree, neither confident: the cell's text
                        # is a guess, and the record says so (fixed rule, not tuned to a measure).
                        cell_flags.append("table_cell_unconfirmed")
                        readings = readings or [first, second]
                        doc.unread.append(Unread(scope="block", reason="table_cell_unconfirmed", page=index,
                                                 bbox=cell_bbox.copy(),
                                                 detail=f"row {len(rows)}, column {len(out_row)}: two readings differ and neither is confident"))
                if text.strip():
                    own = {"model": engine.lang, "text": tesseract_text, "confidence": result.mean_confidence if result is not None else None}
                    others = [r for r in (own, first if cell_crnn else None, second) if r is not None]
                    figure_readings = _cell_figure(text, others, cell_flags, cell_crnn and not any(f.startswith("number_read_") for f in cell_flags))
                    if figure_readings and "table_cell_unconfirmed" not in cell_flags:
                        cell_flags.append("table_cell_unconfirmed")
                        named = " or ".join(dict.fromkeys(f"'{r['text'].strip()}'" for r in figure_readings))
                        doc.unread.append(Unread(scope="block", reason="table_cell_unconfirmed", page=index, bbox=cell_bbox.copy(),
                                                 detail=f"row {len(rows)}, column {len(out_row)}: the readings disagree on the figure: {named}"))
                    readings = readings or figure_readings
                    text, sign_readings = _cell_sign(text, others, crop, cell_flags, cell_crnn)
                    if sign_readings is not None:
                        readings = readings or sign_readings
                        if "table_cell_sign_unconfirmed" in cell_flags:
                            named = " or ".join(dict.fromkeys(f"'{r['text'].strip()}'" for r in sign_readings))
                            doc.unread.append(Unread(scope="block", reason="table_cell_sign_unconfirmed", page=index,
                                                     bbox=cell_bbox.copy(),
                                                     detail=f"row {len(rows)}, column {len(out_row)}: the readings disagree on the sign: {named}"))
                if line_sign and "table_cell_unconfirmed" not in cell_flags:
                    cell_flags.append("table_cell_unconfirmed")
                    doc.unread.append(Unread(scope="block", reason="table_cell_unconfirmed", page=index, bbox=cell_bbox.copy(),
                                             detail=f"row {len(rows)}, column {len(out_row)}: a straight line across the cell, read as "
                                                    "a sign; it can be a divider or a pen stroke"))
                if (doc._crnn is not None and not cell_crnn and "table_cell_unconfirmed" not in cell_flags
                        and _mark_like(text, cell_image, scale, first["confidence"]) and not time_up(doc)):
                    # Of a tick, a cross or a scribble Tesseract makes a sign or two; the line reader makes nothing of it.
                    cell_flags.append("table_cell_unconfirmed")
                    doc.unread.append(Unread(scope="block", reason="table_cell_unconfirmed", page=index, bbox=cell_bbox.copy(),
                                             detail=f"row {len(rows)}, column {len(out_row)}: a sign or two that the line reader "
                                                    "does not confirm; it can be a pen mark"))
                if (_garbled_cell(text) and number_value(text) is None
                        and not any(f.startswith("number_read_") for f in cell_flags)):
                    # Letters and marks no table cell holds (letters and commas for an amount, ₪ fused with
                    # letters): a misreading, flagged on the cell itself, whatever the other cells' readings.
                    cell_flags.append("table_cell_garbled")
                    doc.unread.append(Unread(scope="block", reason="table_cell_garbled", page=index,
                                             bbox=cell_bbox.copy(),
                                             detail=f"row {len(rows)}, column {len(out_row)}: OCR read letters and marks no cell holds"))
                if form_probe and text_scale is None and result is not None and readings is None:
                    augmented = preserve_form_cell_lines(engine, image, cell["box"], scale, result,
                                                         form_probe, lambda: time_up(doc), widened)
                    if augmented is not result:
                        native_ids = {id(line) for line in result.lines}
                        additions = [line for line in augmented.lines if id(line) not in native_ids]
                        preserved += len(additions)
                        lines_all.extend(additions)
                        if not text.strip():
                            empty -= 1
                            cell_flags.remove("ocr_empty_with_ink")
                        text = "\n".join(line.text for line in augmented.lines if line.text.strip())
                        if cell_crnn:   # the text is Tesseract's again, and the cell says so
                            cell_crnn = False
                            cell_flags.remove("crnn_cell_read")
                if cell_crnn and doc._rtl and doc.options.get("repairs", True) and "וו" in text:
                    from heocr.ocr.cell_nun import clipped_nun

                    corrected = clipped_nun(crop, result.lines, text)
                    if corrected != text:
                        final_nuns["ו", "ן"] += corrected.count("ן") - text.count("ן")
                        text = corrected
                        cell_flags.append(repairs.OCR_CELL_FINAL_NUN.rule_id)
                first_kept = None
                if flagger is not None:
                    first_kept = {"model": "crnn" if cell_crnn else engine.lang, "text": text,
                                  "confidence": None if cell_crnn else first["confidence"]}
                    if doc._deadline is None:
                        readings = _flag_cell_numbers(flagger, crop, dpi, psm, result, first_kept, readings, cell_flags)
                if in_cell:
                    text = tickboxes.in_cell(text, result, in_cell, dpi)
                    cell_flags.append("ocr_checkbox")
                if cell.get("redacted"):
                    cell_flags.append("redaction_box")
                read += sum(1 for ch in text if not ch.isspace())
                boxes = None
                if locate_numbers and not cell_crnn:
                    window = cell_window(image, cell["box"], scale, whole=widened)
                    boxes = _cell_number_boxes(text, result, geometry, window, scale, offset)
                output_cell = Cell(text, colspan=cell["colspan"], rowspan=cell["rowspan"], flags=cell_flags,
                                   readings=readings, bbox=cell_bbox, number_boxes=boxes)
                out_row.append(output_cell)
                if first_kept is not None and doc._deadline is not None:
                    pending_checks.append((output_cell, crop, psm, result, first_kept))
            unread_cells += empty
            if inked and empty == inked:
                boxes = [c["box"] for c in row if c["box"] is not None]
                bbox = [min(b[0] for b in boxes) + ox, min(b[1] for b in boxes) + oy, max(b[2] for b in boxes) + ox, max(b[3] for b in boxes) + oy]
                doc.unread.append(Unread(scope="page", reason="table_row_ink_unread", page=index, bbox=bbox, detail=f"{inked} inked cells, OCR read none"))
            rows.append(out_row)
        _flag_cells_out_of_column(doc, index, grid, rows, (ox, oy))
        flags = ([] if PROPOSED in grid.flags else ["ruled_table"]) + ["ocr_unverified", *grid.flags]
        if unread_cells:
            flags.append("table_cells_ink_unread")
        if any("redaction_box" in cell.flags for row in rows for cell in row):
            flags.append("table_cell_redacted")
        if preserved:
            flags.append("table_native_lines_preserved")
        if checks["disagreed"]:
            flags.append("number_disagreement")
        if checks["read_by_number_model"]:
            flags.append("numbers_read_by_number_model")
        blocks.append(
            Block(
                kind="table",
                cells=rows,
                page=index,
                bbox=[grid.bbox[0] + ox, grid.bbox[1] + oy, grid.bbox[2] + ox, grid.bbox[3] + oy],
                source="ocr",
                tool=engine.version,
                direction="rtl" if doc._rtl else "ltr",
                ocr={**block_ocr(engine, lines_all), "psm": "per_cell", "cells_psm7": psms[7], "cells_psm6": psms[6], "dpi": round(scale * 72, 1),
                     **({"native_lines_preserved": preserved} if preserved else {})},
                checks={**(checks if checks["numbers"] or checks["read_by_number_model"] else {}),
                        **({"number_readings": cell_numbers} if cell_numbers else {})} or None,
                flags=flags + (["render_dpi_reduced"] if scale * 72 < RENDER_DPI else []) + _unsure_marks(lines_all),
                repairs=_turned_marks(lines_all) + repairs.record(repairs.OCR_CELL_FINAL_NUN, final_nuns),
            )
        )
    if pending_checks:
        pending_checks.sort(key=lambda item: numberflags.priority(item[4]["text"]))
        for cell, crop, psm, result, first in pending_checks:
            if (bounded := _bounded_number_flagger(doc, flagger)) is None:
                cell.flags.append(numberflags.SKIPPED)
                continue
            try:
                cell.readings = _flag_cell_numbers(bounded, crop, dpi, psm, result, first, cell.readings, cell.flags,
                                                    report_failure=True)
            except OcrUnavailable:
                cell.flags.append(numberflags.SKIPPED)
    forget_ahead(engine, numbers)
    return blocks, read


_HEBREW_WORD_IN = re.compile(r"[\u05d0-\u05ea]{3,}")


# A scanned table's number cells read once more at half resolution: at 300 dpi the number model reads a
# cell's short line of digits poorly (a date read as letters), at 150 it reads them well, as on a page.
# Taken only under the conditions of ``_take_half_reading``, it rights most such cells and leaves the
# rest as they were.
CELL_HALF_READING = True
# A misread cell: marks no table cell holds, a final letter inside a word, ₪ against a letter, digits
# fused with two letters or more, or a letter glued to a digit by number punctuation (letters and commas
# for an amount). Cells it matches are read wrong; cells read right do not match it.
_GARBLED_CELL = re.compile(r"[=\]\[<>*+^~\\]|[ךםןףץ][\u05d0-\u05ea]|₪[\u05d0-\u05ea]|[\u05d0-\u05ea]₪|\d[\u05d0-\u05ea]{2,}|[\u05d0-\u05ea]{2,}\d|[\u05d0-\u05ea][.,/]+\d")
CELL_HALF_MIN_CONFIDENCE = 85.0  # alone, without the other evidence below
# What thin straight lines can truly be in a cell: a 1 or a dash, and with a doubt flag a thin letter or a bar.
_LINE_FIGURE = re.compile(r"[\d\s\-–—−]+$")
_LINE_SIGN = re.compile(r"[\d\s\-–—−_וןיIl|/\\]+$")
_CELL_NUMBER_SHAPE = re.compile(r"^[\d.,/%₪\-]+$")


def _mark_like(text, crop, scale: float, confidence: float | None) -> bool:
    """One or two characters, as OCR makes of a pen mark. Not figures, which short cells mostly hold and OCR reads well, nor
    the dash and the two dots that tables print for "none" and "not available"."""
    from heocr.pdf.cellrules import broad_mark

    seen = "".join(text.split())
    if not 0 < len(seen) <= 2 or seen in ("-", "–", "—", "−", "..") or any(ch.isdigit() for ch in seen):
        return False
    return broad_mark(crop, scale, uncertain=confidence is not None and confidence < 50)


def _prose_cell(text):
    return len(_HEBREW_WORD_IN.findall(text)) >= 4


def _garbled_cell(text):
    # A single footnote after a parenthetical note is ordinary prose. Check
    # the rest of the cell for corruption even when the marker is present.
    if text.endswith(")*") and "(" in text and _prose_cell(text):
        text = text[:-1]
    return _GARBLED_CELL.search(text) is not None


NUMBER_COLUMN_SHARE = 2 / 3  # a column whose body cells mostly hold digits is a column of numbers
NUMBER_COLUMN_MIN_CELLS = 3


def _flag_cells_out_of_column(doc: Document, index: int, grid, rows: list[list[Cell]], offset) -> None:
    """In a column of numbers (``NUMBER_COLUMN_SHARE`` of its read body cells hold a digit), a body cell
    read with no digit at all is a misreading: heb can read an amount as letters and marks. It is flagged
    ``table_cell_not_a_number`` with its own unread entry, whatever the other cells' readings. The first
    row (a header) is not checked. Compare by the grid's physical column: a cell spanning
    several columns has no single column type, and can shift the other cells' list positions."""
    ox, oy = offset
    columns: dict[int, list[tuple[int, int, Cell, list[float]]]] = defaultdict(list)
    for r, (row, grid_row) in enumerate(zip(rows[1:], grid.rows[1:]), 1):
        ordered = sorted(grid_row, key=lambda cell: -cell["col"] if doc._rtl else cell["col"])
        for c, (cell, geometry) in enumerate(zip(row, ordered)):
            if cell.colspan == 1 and cell.text.strip():
                columns[geometry["col"]].append((r, c, cell, geometry["box"] or grid.bbox))
    for body in columns.values():
        numeric = sum(not _prose_cell(cell.text) and any(ch.isdigit() for ch in cell.text)
                      for _, _, cell, _ in body)
        if len(body) < NUMBER_COLUMN_MIN_CELLS or numeric < NUMBER_COLUMN_SHARE * len(body):
            continue
        for r, c, cell, box in body:
            if any(ch.isdigit() for ch in cell.text) or "table_cell_garbled" in (cell.flags or []):
                continue
            cell.flags = list(cell.flags or []) + ["table_cell_not_a_number"]
            doc.unread.append(Unread(scope="block", reason="table_cell_not_a_number", page=index,
                                     bbox=[box[0] + ox, box[1] + oy, box[2] + ox, box[3] + oy],
                                     detail=f"row {r}, column {c}: no digit in a column of numbers"))


def _with_marks(result, text: str) -> str:
    """A cell's number from the number model, with the brackets and comparison signs the page shows around it."""
    return mark_shapes.keep(result.lines[0].words, text) if result is not None and len(result.lines) == 1 else text


def _number_like_cell(text: str) -> bool:
    """A cell heb read with no Hebrew word and no Latin letter: digits misread as letters ("סזכ,./" for
    4,370), a lone letter ("ו" for a date), digits, or nothing at all though it has ink."""
    return not _HEBREW_WORD_IN.search(text) and not re.search(r"[A-Za-z]", text)


def _half_number_reading(numbers, crop, dpi: int) -> dict | None:
    """The number model's one-line reading of a cell at half resolution, when it is number-shaped."""
    from PIL import Image

    gray = crop.convert("L")
    w, h = gray.size
    half = gray.resize((max(1, w // 2), max(1, h // 2)), Image.LANCZOS)
    try:
        result = numbers.recognize(half, dpi=max(1, dpi // 2), psm=7)
    except OcrUnavailable:
        return None
    words = [w for line in result.lines for w in line.words if w.text.strip("|")]
    text = " ".join(w.text for w in words)
    if not words or not _CELL_NUMBER_SHAPE.match(text.replace(" ", "")):
        return None
    return {"model": numbers.lang, "text": text, "confidence": round(sum(w.confidence for w in words) / len(words), 2), "dpi": max(1, dpi // 2)}


def _take_half_reading(half: dict, text: str, second: dict | None, numbers, crop, dpi: int) -> bool:
    """Whether the half-resolution reading replaces the cell's text: it differs, and it agrees with the
    number model's full-resolution reading, or is a whole date or grouped amount, or is read with
    confidence at least ``CELL_HALF_MIN_CONFIDENCE``. Each of the three is evidence the new reading is
    right; without them, most changes would be wrong."""
    if half["text"] == text.strip():
        return False
    if second is None:
        try:
            result = numbers.recognize(crop, dpi=dpi, psm=7)
            full = " ".join(w.text for line in result.lines for w in line.words if w.text.strip("|"))
        except OcrUnavailable:
            full = ""
    else:
        full = " ".join(w for w in second["text"].split() if w.strip("|"))
    return full == half["text"] or bool(_WELL_FORMED.match(half["text"])) or (half["confidence"] or 0) >= CELL_HALF_MIN_CONFIDENCE
# A whole date (d.m.yyyy) or an amount in comma groups, nothing else in the cell.
_WELL_FORMED = re.compile(r"^(?:\d{1,2}[./]\d{1,2}[./](?:\d{2}|\d{4})|\d{1,3}(?:,\d{3})+(?:\.\d{1,2})?)$")
WELL_FORMED_MIN_CONFIDENCE = 30.0


# line_fold_v1 (D-bench's scoring profile): NFC, signs our references do not write consistently, spaces.
_LINE_FOLD = str.maketrans({"־": "-", "׳": "'", "״": '"', "“": '"', "”": '"', "„": '"', "—": "–"})


def _line_fold(text: str) -> str:
    return " ".join(unicodedata.normalize("NFC", text).translate(_LINE_FOLD).split())


def _cell_figure(text: str, readings: list[dict], cell_flags: list[str], by_line_reader: bool) -> list[dict] | None:
    """A cell of one figure whose figure is in doubt, named and not chosen: the line reader's figure against two readings
    that agree on another one ("1.157" against "1.75" twice), or three readings with three figures
    (``table_cell_figures_differ``). The text stays: Tesseract and the number model read the same crop with the same
    engine, and agree on wrong digits too ("2.19" twice for "2.75"). Returns the readings when the figure is in doubt."""
    from heocr.ocr.plusminus import figure_sign

    own = figure_sign(text)
    if own is None:
        return None
    found = [(reading, figure_sign(reading["text"])) for reading in readings if reading["text"].strip()]
    figures = [parsed[1] for _, parsed in found if parsed is not None]
    if len(figures) < 3:
        return None
    others = Counter(figure for figure in figures if figure != own[1])
    if not others:
        return None
    outvoted = by_line_reader and others.most_common(1)[0][1] >= 2
    if outvoted or len(set(figures)) == len(figures):
        cell_flags.append("table_cell_figures_differ")
        return [reading for reading, parsed in found if parsed is not None]
    return None


def _cell_sign(text: str, readings: list[dict], crop, cell_flags: list[str], by_line_reader: bool = False) -> tuple[str, list[dict] | None]:
    """A cell of one figure whose readings disagree on its plus or minus: the sign the ink shows (``table_cell_sign_checked``),
    or, when the ink doesn't tell, the cell's text as it is and ``table_cell_sign_unconfirmed`` (``heocr.ocr.plusminus``).

    The readings are Tesseract's, the line reader's and the number model's, those the cell has. A reading that has the
    figure and no sign disagrees with one that has a sign. A sign that only the line reader gives, ``by_line_reader``, with
    no other reading of the figure to confirm it, is looked at too. Returns the text and, when the sign was in question,
    the readings."""
    from heocr.ocr.plusminus import number_value, sign_shape, with_sign

    own = number_value(text)
    if own is None:
        return text, None
    parsed = [(reading, found) for reading in readings if (found := number_value(reading["text"])) is not None]
    identity = own["digits"], own["unit"]
    matching = [(reading, found) for reading, found in parsed if (found["digits"], found["unit"]) == identity]
    signs = {found["sign"] for _, found in matching} | {own["sign"]}
    alone = by_line_reader and own["sign"] and not any(found["sign"] == own["sign"]
                                                      for reading, found in matching if reading["model"] != "crnn")
    if len(signs) < 2 and not alone:
        return text, None
    kept = [reading for reading, _ in parsed] or None
    # Ink can identify a sign. It cannot verify digits or a unit changed by
    # another recognizer. The original non-empty numeric reading must agree.
    if (parsed and parsed[0] not in matching) or "table_cell_figures_differ" in cell_flags:
        cell_flags.append("table_cell_sign_unconfirmed")
        return text, kept
    shape = sign_shape(crop)
    if shape is None:
        cell_flags.append("table_cell_sign_unconfirmed")
        return text, kept
    cell_flags.append("table_cell_sign_checked")
    return with_sign(text, shape), kept


def _unconfirmed(first: dict, second: dict) -> bool:
    """A cell's two readings differ after line_fold_v1, and neither has confidence of at least
    ``numbers.MIN_CONFIDENCE`` (``table_cell_unconfirmed``)."""
    from heocr.pdf.numbers import MIN_CONFIDENCE

    if _line_fold(first["text"]) == _line_fold(second["text"]):
        return False
    return all((reading["confidence"] or 0.0) < MIN_CONFIDENCE for reading in (first, second))


def _second_number_reading(numbers, crop, dpi: int, psm: int, first: dict, cell_flags: list[str], checks: dict) -> tuple[str, list | None, dict | None]:
    """Amounts in an OCR'd cell read a second time, by the number model (``eng``).

    A **numeric cell** (no letters in either reading) takes the number model's reading when it is
    confident and differs: stock ``heb`` misreads digits too often (dev: a cell's "8,500,000" read
    as "00"). The cell is flagged ``number_read_by_number_model`` and keeps both readings in
    ``readings`` (model, text, confidence); the table stays ``source: "ocr"``, unverified. Both
    readings are OCR, so this chooses between readings and overwrites no layer text: a cell read
    from the layer is only ever checked. In any other cell the readings are only compared, and a
    disagreement is flagged, never resolved (D3d's asymmetry).
    """
    from heocr.ocr.plusminus import checked_reading
    from heocr.pdf.numbers import MIN_CONFIDENCE, compare, significant

    text = first["text"]
    try:
        result = numbers.recognize(crop, dpi=dpi, psm=psm)
    except OcrUnavailable:
        return text, None, None
    # A cell's own rulings come back as "|" tokens, at confidences that pull the reading's mean down
    # ("222,720 |" at 95.9 and 73.7): they are no part of the cell's text.
    kept = [[w for w in line.words if w.text.strip("|")] for line in result.lines]
    second = "\n".join(" ".join(w.text for w in words) for words in kept if words)
    values = [w.confidence for words in kept for w in words if w.confidence >= 0]
    confidence = round(sum(values) / len(values), 2) if values else None
    reading = {"model": numbers.lang, "text": second, "confidence": confidence}
    selected = checked_reading(text, second)
    # A numeric cell: the number model reads no letter, and heb read no Hebrew word (a misreading
    # of digits as letters, "סז5,.?" for 4,370, is no word).
    if not _HEBREW_WORD_IN.search(text) and not any("a" <= ch.lower() <= "z" for ch in text) and second and not any(ch.isalpha() for ch in second):
        if second.split() == text.split():
            checks["numbers"] += len(significant(text))
            checks["agreed"] += len(significant(text))
            return text, None, reading
        well_formed = _WELL_FORMED.match(second) and not _WELL_FORMED.match(text)
        if selected != text and confidence is not None and (confidence >= MIN_CONFIDENCE or (well_formed and confidence >= WELL_FORMED_MIN_CONFIDENCE)):
            # Both readings are OCR: this chooses between two readings, it overwrites no layer
            # text. Both are kept in the cell; the block stays source "ocr", unverified. A reading
            # that is a whole date or a grouped amount, against one that is neither ("14.09.2023"
            # against "₪11.22"), is taken at a lower confidence: its form is evidence of its own.
            checks["read_by_number_model"] += 1
            cell_flags.append("number_read_by_number_model")
            return selected, [first, reading], reading
    checked, agreed, disagreed, _ = compare(text, second, confidence)
    checks["numbers"] += checked
    checks["agreed"] += agreed
    checks["disagreed"] += disagreed
    if disagreed:
        cell_flags.append("number_disagreement")
    return text, None, reading


def _second_model(doc: Document):
    """The number model where figures are read once, or None when it is not installed."""
    engine = number_engine_for(doc)
    return None if engine is engine_for(doc) else engine


def _ocr_number_engine(doc: Document):
    """The reader of an OCR page's numbers, or None when they are read once: by default those of a photo, where a second
    reading breaks more than it mends."""
    if not doc._ocr_numbers or doc._ocr_numbers == "scans" and doc._photo:
        return None
    return number_engine_for(doc) if doc.options.get("check_numbers", "suspect") else None


def _number_flags_enabled(doc: Document) -> bool:
    return bool((doc._ocr_settings or {}).get("flag_numbers"))


def _number_flagger(doc: Document, engine):
    """The number model for ``ocr_flag_numbers``, or None when it is off or has no second model to read with."""
    if not (doc._ocr_settings or {}).get("flag_numbers"):
        return None
    numbers = number_engine_for(doc)
    if numbers is None or numbers is engine or numbers.lang == engine.lang:
        if "number_flags_unavailable" not in doc.flags:
            doc.flags.append("number_flags_unavailable")
        return None
    return numbers


def _bounded_number_flagger(doc: Document, engine):
    """Leave headroom for the main read and bound the optional subprocess."""
    left = time_left(doc)
    if left is None:
        return engine
    if left <= 0.5:
        return None
    if isinstance(engine, Tesseract):
        return replace(engine, timeout=min(engine.timeout, left - 0.5))
    return engine


def _flag_cell_numbers(numbers, crop, dpi: int, psm: int, cell_result, first: dict, readings, cell_flags: list[str],
                       *, report_failure: bool = False):
    """A table cell read once more for numbers its text does not have. Returns the cell's readings; the flag is
    added to ``cell_flags`` and the text is left as it is."""
    try:
        result = numbers.recognize(crop, dpi=dpi, psm=psm)
    except OcrUnavailable:
        if report_failure:
            raise
        return readings
    found = numberflags.missing_in_cell(first["text"], result, cell_result or OcrResult([]))
    if not found:
        return readings
    cell_flags.append(numberflags.FLAG)
    return [*(readings or [first]), numberflags.reading(numbers.lang, found)]


def _flag_numbers_outside(doc: Document, index: int, numbers, engine, gray, covered_px, words_px, scale: float,
                          critical=()) -> bool:
    """Add one located flag per number word read in the ink outside each prior word."""
    height = numberflags.line_height(words_px, scale)
    rest = numberflags.paint_out(gray, covered_px, max(2, round(0.12 * height)))
    def away_from_number(box):
        middle = (box[1] + box[3]) / 2
        return not any(line[1] - height <= middle <= line[3] + height for line in critical)

    priority = away_from_number if doc._deadline is not None and critical else None
    found_regions, capped = numberflags.regions(rest, height, priority=priority)
    for box in found_regions:
        bounded = _bounded_number_flagger(doc, numbers)
        if bounded is not None:
            crop, origin = numberflags.region_crop(rest, box, height)
            try:
                result = bounded.recognize(crop, dpi=round(scale * 72), psm=7)
            except OcrUnavailable:
                bounded = None
        if bounded is None:
            if doc._deadline is not None:
                doc.unread.append(Unread(scope="part_line", reason=numberflags.SKIPPED, page=index,
                                         bbox=[v / scale for v in box],
                                         detail="optional number reread did not complete within the document budget"))
            continue
        for word in numberflags.missing_numbers("", result):
            loc = numberflags.project_word_box(word.bbox, origin, gray.size, scale)
            if loc is not None:
                doc.unread.append(Unread(
                    scope="part_line", reason=numberflags.FLAG, page=index, bbox=loc,
                    detail="a second reading of ink outside every word read finds a number",
                    readings=[{"model": engine.lang, "text": "", "confidence": None}, numberflags.reading(numbers.lang, [word])],
                ))
    return capped


def _layer_line_boxes(boxes) -> list[list[float]]:
    """A text layer's character boxes merged into line boxes (points): characters whose vertical
    centres lie within half a height of each other and that sit at most three heights apart."""
    lines: list[list[float]] = []
    for x0, y0, x1, y1 in sorted(boxes, key=lambda b: ((b[1] + b[3]) / 2, b[0])):
        h = max(y1 - y0, 1e-6)
        cy = (y0 + y1) / 2
        for line in reversed(lines[-8:]):
            lh = line[3] - line[1]
            if abs((line[1] + line[3]) / 2 - cy) <= 0.5 * max(h, lh) and x0 - line[2] <= 3 * h and line[0] - x1 <= 3 * h:
                line[0], line[1], line[2], line[3] = min(line[0], x0), min(line[1], y0), max(line[2], x1), max(line[3], y1)
                break
        else:
            lines.append([x0, y0, x1, y1])
    return lines


def _repeat_region(doc: Document, index: int, box, record: dict, digest: str) -> int:
    """Copies of a repeated image's first reading, placed in this occurrence's box (``box``), flagged
    ``repeated_image_text`` and pointing to the first one. Returns the characters emitted."""
    fx0, fy0, fx1, fy1 = record["box"]
    sx = (box[2] - box[0]) / max(fx1 - fx0, 1e-6)
    sy = (box[3] - box[1]) / max(fy1 - fy0, 1e-6)

    def moved(b):
        return [box[0] + (b[0] - fx0) * sx, box[1] + (b[1] - fy0) * sy, box[0] + (b[2] - fx0) * sx, box[1] + (b[3] - fy0) * sy]

    for entry in record.get("unread", ()):
        doc.unread.append(replace(entry, page=index, bbox=moved(entry.bbox) if entry.bbox else box))
    chars = 0
    for original in record["blocks"]:
        block = copy.deepcopy(original)
        block.page = index
        if block.bbox:
            block.bbox = moved(block.bbox)
        for line in block.lines or []:
            line.bbox = moved(line.bbox)
            _move_number_boxes(line, moved)
        _move_table_cells(block, moved)
        block.flags = [f for f in block.flags if f != "repeated_image_text"] + ["repeated_image_text"]
        block.checks = {**(block.checks or {}), "repeated_image": {"first_page": record["page"], "image": digest}}
        chars += sum(1 for ch in block.text if not ch.isspace())
        doc.blocks.append(block)
    return chars


REPEAT_PRINT_REDUCE = 3  # repeated-image checks compare ink at a third of the render scale (about 100 dpi)
REPEAT_INK_LEVEL = 160  # pixels darker than this are ink
REPEAT_INK_DIFF_PX = 6  # more ink than this in one occurrence and not the other (a digit, at least) and they differ


def _visible_print(rendered, box, drawn_boxes) -> tuple | None:
    """What an image region shows on its page, for the repeated-image check: its ink at
    REPEAT_PRINT_REDUCE, and where the page's own text-layer characters sit (read from the layer,
    so not compared). Drawn over or clipped differently, the same image shows something else."""
    from PIL import Image, ImageDraw

    image, scale = rendered
    crop = [int(box[0] * scale), int(box[1] * scale), int(box[2] * scale + 0.999), int(box[3] * scale + 0.999)]
    if crop[2] - crop[0] < MIN_REGION_PX or crop[3] - crop[1] < MIN_REGION_PX:
        return None
    grey = image.crop(crop).convert("L").reduce(REPEAT_PRINT_REDUCE)
    ink = grey.point(lambda v: 255 if v < REPEAT_INK_LEVEL else 0)
    care = Image.new("L", grey.size, 255)
    draw = ImageDraw.Draw(care)
    k = scale / REPEAT_PRINT_REDUCE
    for b in drawn_boxes:
        if b[0] < box[2] and b[2] > box[0] and b[1] < box[3] and b[3] > box[1]:
            draw.rectangle([(b[0] - box[0]) * k - 2, (b[1] - box[1]) * k - 2, (b[2] - box[0]) * k + 2, (b[3] - box[1]) * k + 2], fill=0)
    return ink, care


def _same_visible(first, this) -> bool:
    """Whether two occurrences of one image show the same ink outside both pages' layer text
    (a pixel of slack for placement). Unknown either side: not the same."""
    from PIL import ImageChops, ImageFilter

    if first is None or this is None:
        return False
    (ink_a, care_a), (ink_b, care_b) = first, this
    if abs(ink_a.width - ink_b.width) > 1 or abs(ink_a.height - ink_b.height) > 1:
        return False
    size = (0, 0, min(ink_a.width, ink_b.width), min(ink_a.height, ink_b.height))
    ink_a, ink_b = ink_a.crop(size), ink_b.crop(size)
    care = ImageChops.multiply(care_a.crop(size), care_b.crop(size))
    for x, y in ((ink_a, ink_b), (ink_b, ink_a)):
        extra = ImageChops.multiply(ImageChops.subtract(x, y.filter(ImageFilter.MaxFilter(3))), care)
        if sum(extra.histogram()[1:]) > REPEAT_INK_DIFF_PX:
            return False
    return True


def _read_layer_scan_bands(doc, index, engine, gray, scale, scans, layer_boxes, bands, extra=(), layer_lines=()):
    """Recover missing rows from a retained scan without recognizing its text layer again.

    ``extra`` holds (band, bar) pairs for short words and light-on-dark bar text (``bar`` is the dark bar,
    read inverted): each is recovered when a confident line read confirms it. Otherwise its text stays out
    of the output, and it is returned as unconfirmed, for a line entry ``layer_scan_line_unconfirmed``: it is not
    counted as lost body ink (``ocr_short_for_ink``), but it is never dropped silently. Returns the plain rows
    not read, the characters recovered per scan, and the unconfirmed rows as (scan, box in points, detail).
    """
    isolated = _without(gray, scale, layer_boxes)
    # The extra bands read with only the layer's lines blanked: a bar's edges are rulings, and blanking them takes the bar.
    isolated_lines = _without(gray, scale, layer_lines) if extra else isolated
    unread = []
    recovered = {}
    unconfirmed = []
    items = [(band, False, None) for band in bands] + [(band, True, bar) for band, bar in extra]
    # The row limit counts the plain rows first; the rows are read top to bottom, so recovered blocks keep that order.
    for rank, (band, optional, bar) in sorted(enumerate(items), key=lambda item: (item[1][0][1], item[1][0][0])):
        x0, y0, x1, y1 = [coord / scale for coord in band]
        region = next((i for i, (left, top, right, bottom) in enumerate(scans)
                       if left <= x0 and top <= y0 and right >= x1 and bottom >= y1), None)
        line = None
        attempted = region is not None and rank < regiontext.MAX_MISSED_ROWS and not time_up(doc)
        if attempted:
            source = regiontext.inverted_bar(isolated_lines, bar) if bar else isolated_lines if optional else isolated
            line = regiontext.read_uncovered_band(engine, source, round(scale * 72), band)
        if line is None:
            if not optional:
                unread.append(band)
            elif region is not None:
                # A row on the scan that no confident read confirmed: its text stays out, its place is reported.
                kind = "Light text on a dark bar" if bar else "A short word"
                why = "no confident line read confirmed it" if attempted else "it was not read (row or time limit)"
                unconfirmed.append((region, [x0, y0, x1, y1], f"{kind} on the scan outside the OCR layer: {why}"))
            continue
        flags = ("from_image_region", "layer_scan_row_recovered", "reading_order_region_appended")
        chars = _ocr_blocks(doc, index, engine, OcrResult([line]), scale, flags=flags)
        recovered[region] = recovered.get(region, 0) + chars
    return unread, recovered, unconfirmed


BOX_COVERED_SHARE = .6  # of a row's area under text read later: the row was read after all


SCAN_SEEN_SHARE = .95  # of a scan's area inside scans already read around the layer: the same pixels, not read again
REPEAT_BOX_PT = 1.0  # two blocks with the same text whose box edges are this close are one reading repeated


def _box_covered(box, boxes, share: float = BOX_COVERED_SHARE) -> bool:
    """Whether ``boxes`` (points) cover at least ``share`` (BOX_COVERED_SHARE) of ``box``'s area."""
    area = max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])
    if not area:
        return False
    under = sum(max(0.0, min(box[2], b[2]) - max(box[0], b[0])) * max(0.0, min(box[3], b[3]) - max(box[1], b[1]))
                for b in boxes)
    return min(under, area) >= share * area


def _read_layer_scan_rest(doc, index, engine, gray, scale, scans, layer_lines, pad, first) -> dict:
    """Read the scan under a partial OCR layer where neither the layer nor its recovered rows cover it.

    The layer's lines and the rows already recovered (``doc.blocks[first:]``) are blanked, padded as in the
    coverage check; each scan is then read as an image region: its ruled tables cell by cell, the rest once.
    The layer's own text is kept as it is: OCR never reads it again. The page's new blocks are then put in
    its reading order among the layer's blocks by their tops (``_merge_layer_scan_blocks``).

    The scans are read from the one rendering of the page, so a scan whose box the scans already read cover (a
    compressed PDF draws its page twice: a sharp scan and a coarse copy under it) is not read again, and what one
    scan's reading found is blanked before the next. A flat, dark filled box (a field blacked out on the scan,
    ``regiontext.solid_dark_boxes``) is blanked before OCR too: it holds no text, and OCR read it as symbols. A
    block that would repeat one of the page's blocks, same box and same text, is dropped (``_drop_repeated_blocks``).

    Returns the scans read (indexes into ``scans``), the characters and tables read, the boxes (points) of every
    new block's lines and tables and of the blacked-out boxes, for the coverage check after the reading, and those
    blacked-out boxes on their own (``redactions``).
    """
    dpi = round(scale * 72)
    grow = pad / scale

    def padded(box):
        return [box[0] - grow, box[1] - grow, box[2] + grow, box[3] + grow]

    def line_boxes(blocks):
        boxes = []
        for block in blocks:
            if block.kind == "table" or not block.lines:
                if block.bbox is not None:
                    boxes.append(list(block.bbox))
            else:
                boxes += [list(line.bbox) for line in block.lines]
        return boxes

    done = [padded(box) for box in [*layer_lines, *line_boxes(doc.blocks[first:])]]
    isolated = _without(gray, scale, done)
    out = {"read": [], "chars": 0, "tables": 0, "boxes": [], "redactions": []}
    rows = len(doc.blocks)
    flags = ("from_image_region", "layer_scan_rest_read", "reading_order_region_appended")
    # Found on the scan as it is: with the layer's lines blanked, what is left of a dark bar around its text would
    # look like a blacked-out box. One under the layer's lines or recovered rows is theirs, not the rest's.
    redactions = [box for box in regiontext.solid_dark_boxes(gray, scale) if not _box_covered([v / scale for v in box], done)]
    if redactions:
        isolated = regiontext.blank_boxes(isolated, redactions, max(2, round(regiontext.REDACTION_PAD_PT * scale)))
        out["redactions"] = [[v / scale for v in box] for box in redactions]
    seen: list[list[float]] = []
    for number, box in enumerate(scans):
        if time_up(doc):
            break
        if any(_box_covered(box, [other], share=SCAN_SEEN_SHARE) for other in seen):
            continue  # the same pixels again: read with the scan before
        if seen and len(doc.blocks) > rows:
            # Only part of this scan was read: what the readings so far found is not read twice.
            isolated = _without(isolated, scale, [padded(b) for b in line_boxes(doc.blocks[rows:])])
        seen.append(box)
        crop = [max(0, int(box[0] * scale)), max(0, int(box[1] * scale)),
                min(gray.width, int(box[2] * scale + 0.999)), min(gray.height, int(box[3] * scale + 0.999))]
        if crop[2] - crop[0] < MIN_REGION_PX or crop[3] - crop[1] < MIN_REGION_PX:
            continue
        offset = (crop[0] / scale, crop[1] / scale)
        region = isolated.crop(crop)
        if not has_ink(region) and not any(regiontext.text_bands(region)):
            continue
        mark = len(doc.blocks)
        tables, in_cells = _region_tables(doc, index, engine, region, scale, offset)
        chars = in_cells
        if tables:
            region = _without(region, scale, [[b.bbox[0] - offset[0], b.bbox[1] - offset[1], b.bbox[2] - offset[0], b.bbox[3] - offset[1]]
                                              for b in tables])
        if has_ink(region) or any(regiontext.text_bands(region)):
            try:
                result = engine.recognize(region, dpi=dpi)
            except OcrUnavailable:
                result = None
            if result is not None and result.lines:
                result, _ = regiontext.check_lines(region, result, engine, dpi, lambda: time_up(doc))
                numbers = _ocr_number_engine(doc)
                if numbers is not None and numbers is not engine:
                    _reread_number_words(numbers, region, result, dpi)
                    forget_ahead(numbers)
                # Paragraphs under the region floor are marks of the blanking, rulings and drawings: left out.
                chars += _ocr_blocks(doc, index, engine, result, scale, offset=offset, flags=flags, min_confidence=REGION_MIN_CONFIDENCE)
        if tables:
            for table in tables:
                table.flags.append("layer_scan_rest_read")
            _place_tables(doc, mark, tables)
        chars -= _drop_repeated_blocks(doc, index, mark)
        if len(doc.blocks) > mark:
            out["read"].append(number)
            out["chars"] += chars
            out["tables"] += sum(block.kind == "table" for block in doc.blocks[mark:])
    out["boxes"] = line_boxes(doc.blocks[first:]) + out["redactions"]
    if len(doc.blocks) > rows or rows > first:
        _merge_layer_scan_blocks(doc, index, first, rows)
    return out


def _block_key(block) -> str:
    """A block's text for comparing readings: its cells' text for a table, spaces and Unicode forms evened."""
    if block.kind == "table":
        text = "\n".join("\t".join(cell.text for cell in row) for row in block.cells)
    else:
        text = block.text
    return " ".join(unicodedata.normalize("NFC", text or "").split())


def _drop_repeated_blocks(doc: Document, index: int, mark: int) -> int:
    """Drop the blocks from ``mark`` on that repeat a block of page ``index``: the same box (to
    REPEAT_BOX_PT) and the same text. Returns the characters dropped.

    The same text elsewhere on the page (a note printed twice) is not a repeat; the same text in the same
    box is the same ink read twice.
    """
    kept: list[Block] = [block for block in doc.blocks[:mark] if block.page == index and block.bbox is not None]
    dropped = 0
    out: list[Block] = []
    for block in doc.blocks[mark:]:
        key = _block_key(block)
        if block.bbox is not None and key and any(
                _block_key(other) == key and all(abs(a - b) <= REPEAT_BOX_PT for a, b in zip(block.bbox, other.bbox))
                for other in kept):
            dropped += len(key.replace(" ", "").replace("\t", "").replace("\n", ""))
            continue
        out.append(block)
        if block.bbox is not None:
            kept.append(block)
    doc.blocks[mark:] = out
    return dropped


def _merge_layer_scan_blocks(doc: Document, index: int, first: int, rows: int) -> None:
    """Put the blocks read from a partial layer's scan in the page's reading order.

    ``doc.blocks[first:rows]`` are rows recovered one by one (top to bottom), ``doc.blocks[rows:]`` the scan's
    region reading (in its own order, tables placed by their tops). The rows go into the region reading by
    their tops; the result goes among the page's layer blocks, each before the first layer block in its
    column that starts below it, keeping its own order. Blocks so placed are flagged
    ``reading_order_region_placed`` instead of ``reading_order_region_appended``.
    """
    recovered, read = doc.blocks[first:rows], doc.blocks[rows:]
    del doc.blocks[first:]
    new = list(read)
    for block in recovered:
        top = block.bbox[1] if block.bbox is not None else math.inf
        at = next((i for i, other in enumerate(new) if other.bbox is not None and other.bbox[1] > top), len(new))
        new.insert(at, block)
    start = first
    while start > 0 and doc.blocks[start - 1].page == index:
        start -= 1
    layer = doc.blocks[start:first]

    def slot(block) -> int:
        if block.bbox is None:
            return len(layer)
        x0, top, x1, _ = block.bbox
        return next((i for i, other in enumerate(layer) if other.bbox is not None and other.bbox[1] > top
                     and min(other.bbox[2], x1) > max(other.bbox[0], x0)), len(layer))

    merged: list[Block] = []
    taken = 0
    for block in new:
        at = max(slot(block), taken)
        merged += layer[taken:at]
        taken = at
        if at < len(layer):
            block.flags = [("reading_order_region_placed" if f == "reading_order_region_appended" else f) for f in block.flags]
        merged.append(block)
    merged += layer[taken:]
    doc.blocks[start:] = merged


def _ocr_regions(
    doc: Document, index: int, page, width: float, height: float, boxes: list[list[float]], drawn_boxes, ocr_wanted: bool = True,
    layer_is_ocr: bool = False,
    digests: list[str] | None = None,
) -> dict:
    """Region OCR for the image regions of a page read from its text layer. Returns coverage counts.

    The layer's own characters are masked out of each region first, so text already read from
    the layer (labels over a diagram, text on a background image) is not read again by OCR.
    Regions under REGION_MIN_PAGE_SHARE of the page (logos, icons) are counted, not recognized.
    On a page whose layer is an OCR layer that was kept (``layer_is_ocr``), an image covering the
    page (``PAGE_IMAGE``) is that layer's own scan: it is counted as needing no OCR. Masking the
    layer out of a scan leaves residue that OCR reads as noise at low confidence, which was
    reported as unread although the layer holds the scan's text.
    """
    # Every region lands in exactly one count: ocr + small + unread + no_ocr_needed == image_regions.
    counts = {
        "image_regions": len(boxes),
        "image_regions_ocr": 0,
        "image_regions_small": 0,
        "image_regions_unread": 0,
        "image_regions_no_ocr_needed": 0,
        "chars_ocr": 0,
    }
    if not boxes:
        return counts
    digest_of = {id(b): d for b, d in zip(boxes, digests or [])}
    sized = [b for b in boxes if (b[2] - b[0]) * (b[3] - b[1]) >= REGION_MIN_PAGE_SHARE * width * height]
    if ocr_wanted:
        large = sized
    else:
        # Images under a T6 share of the page are mostly logos and icons, counted and not read. A
        # region that holds lines of text is read all the same (a table drawn as a small image was
        # skipped and lost with no flag): the layer's own characters are masked out first, and the
        # rest must look like text rows (text_rows).
        large = []
        if sized:
            image, scale = _render(page, frame_of(page))
            for box in sized:
                crop = [int(box[0] * scale), int(box[1] * scale), int(box[2] * scale + 0.999), int(box[3] * scale + 0.999)]
                if crop[2] - crop[0] < MIN_REGION_PX or crop[3] - crop[1] < MIN_REGION_PX:
                    continue
                inside = [d for d in drawn_boxes if d[0] < box[2] and d[2] > box[0] and d[1] < box[3] and d[3] > box[1]]
                region, _ = mask_layer_text(image.crop(crop), (crop[0] / scale, crop[1] / scale), scale, inside)
                if text_rows(region) or any(regiontext.text_bands(region)):
                    large.append(box)
            if large:
                counts["image_regions_text_below_figure_share"] = len(large)
    counts["image_regions_small"] = len(boxes) - len(large)
    rest_read: list[list[float]] = []  # the scans read around a partial layer: every image inside them was read too
    if layer_is_ocr:
        scans = [b for b in large if (b[2] - b[0]) * (b[3] - b[1]) >= PAGE_IMAGE * width * height]
        counts["image_regions_no_ocr_needed"] += len(scans)
        counts["image_regions_layer_scan"] = len(scans)
        large = [b for b in large if b not in scans]
        if scans:
            # The skip assumes the layer covers its scan. A sandwich layer is often partial (the
            # OCR software skipped a table, a stamp, a faint paragraph): the scan's ink outside the
            # layer's characters is measured as on an OCR page, and reported when OCR would be.
            image, scale = _render(page, frame_of(page))
            grey = image.convert("L")
            lines = _layer_line_boxes(drawn_boxes)
            heights = sorted(b[3] - b[1] for b in lines) or [0.0]
            pad = max(2, int(LAYER_SCAN_PAD * heights[len(heights) // 2] * scale))
            # Rulings are ink with no text on them: they count as covered.
            horizontal, vertical = image_rulings(image, scale)
            covered = lines + [[r.start, r.pos - RULE_PAD_PT, r.end, r.pos + RULE_PAD_PT] for r in horizontal]
            covered += [[r.pos - RULE_PAD_PT, r.start, r.pos + RULE_PAD_PT, r.end] for r in vertical]
            total, outside = dense_ink_outside(grey, [[b[0] * scale, b[1] * scale, b[2] * scale, b[3] * scale] for b in covered], pad=pad,
                                               tile_px=max(8, int(LAYER_SCAN_TILE_PT * scale)), density=LAYER_SCAN_DENSITY)
            share = round(outside / total, 4) if total else 0.0
            counts["layer_scan_ink_outside_share"] = share
            # A sparse body can fall below the page-wide ink threshold. A visually
            # separate row between the layer's lines still needs its own warning.
            missed = regiontext.uncovered_bands(
                grey, [[x0 * scale - pad, y0 * scale - pad, x1 * scale + pad, y1 * scale + pad]
                       for x0, y0, x1, y1 in covered]
            )
            dense_loss = outside >= SHORT_INK_MIN_PX and share >= LAYER_SCAN_SHORT_SHARE
            extra = regiontext.uncovered_extra_bands(  # the layer's lines only: a bar's edge is a ruling too
                grey, [[x0 * scale - pad, y0 * scale - pad, x1 * scale + pad, y1 * scale + pad]
                       for x0, y0, x1, y1 in lines], missed
            )
            first = len(doc.blocks)
            recovered = {}
            unconfirmed = []
            if (missed or extra) and not time_up(doc) and (engine := engine_for(doc)) is not None:
                missed, recovered, unconfirmed = _read_layer_scan_bands(doc, index, engine, grey, scale, scans, covered, missed,
                                                                        extra, lines)
                counts["image_regions_no_ocr_needed"] -= len(recovered)
                counts["image_regions_ocr"] += len(recovered)
                counts["chars_ocr"] += sum(recovered.values())
            if dense_loss and not time_up(doc) and (engine := engine_for(doc)) is not None:
                # A layer short for its scan's ink (a table, a paragraph the OCR software skipped) loses more than the
                # rows read one by one above: the rest of the scan is read as an image region, around the layer.
                rest = _read_layer_scan_rest(doc, index, engine, grey, scale, scans, lines, pad, first)
                for region in rest["read"]:
                    if region not in recovered:
                        counts["image_regions_no_ocr_needed"] -= 1
                        counts["image_regions_ocr"] += 1
                counts["chars_ocr"] += rest["chars"]
                if rest["redactions"]:
                    counts["redaction_boxes"] = len(rest["redactions"])
                rest_read = [scans[region] for region in rest["read"]]
                if rest["tables"]:
                    counts["image_region_tables"] = counts.get("image_region_tables", 0) + rest["tables"]
                if rest["read"]:
                    counts["layer_scan_rest_read"] = len(rest["read"])
                if rest["read"] or rest["redactions"]:
                    # What the reading leaves outside every line decides the warning, measured as before; a blacked-out
                    # box counts as covered: there is nothing in it to read.
                    after = covered + rest["boxes"]
                    total, outside = dense_ink_outside(grey, [[b[0] * scale, b[1] * scale, b[2] * scale, b[3] * scale] for b in after],
                                                       pad=pad, tile_px=max(8, int(LAYER_SCAN_TILE_PT * scale)), density=LAYER_SCAN_DENSITY)
                    counts["layer_scan_ink_outside_after_ocr"] = round(outside / total, 4) if total else 0.0
                    dense_loss = outside >= SHORT_INK_MIN_PX and counts["layer_scan_ink_outside_after_ocr"] >= LAYER_SCAN_SHORT_SHARE
                    missed = regiontext.uncovered_bands(
                        grey, [[x0 * scale - pad, y0 * scale - pad, x1 * scale + pad, y1 * scale + pad] for x0, y0, x1, y1 in after]
                    )
                    # A row no line read confirmed is read after all where the rest's text covers it: nothing is unread.
                    unconfirmed = [row for row in unconfirmed if not _box_covered(row[1], rest["boxes"])]
            for _, box, detail in unconfirmed:
                doc.unread.append(Unread(scope="line", reason="layer_scan_line_unconfirmed", page=index, bbox=box,
                                         detail=detail))
            if unconfirmed:  # an uncertain raster line: its scan is partial
                counts["image_regions_partial"] = max(counts.get("image_regions_partial", 0),
                                                      len({region for region, _, _ in unconfirmed}))
            if missed or dense_loss:
                counts["layer_scan_short_for_ink"] = 1
                counts["image_regions_partial"] = max(counts.get("image_regions_partial", 0), len(scans))
                for box in scans if dense_loss else ([v / scale for v in b] for b in missed):
                    doc.unread.append(Unread(scope="page", reason="ocr_short_for_ink", page=index, bbox=box,
                                             detail="Visible body ink outside the OCR text layer"))
    # The same image drawn again in the document (a letterhead, a logo, a stamp on every page) is read
    # once, where it first appears. Each later occurrence gets a copy of that reading, placed in its own
    # box and flagged repeated_image_text, with no OCR: every page keeps its text, as running headers do.
    # Any unresolved region evidence is carried to its new page coordinates too.
    # A repeat is copied only where it shows what the first occurrence showed: the same image drawn
    # over (a chart's figures as paths, another picture) or clipped differently is read on its own.
    if rest_read:
        # An image drawn over the scan (a pasted-in part of the page) is in the rendering the rest of the scan was
        # read from: read again, its text came out twice.
        inside = [b for b in large if any(_box_covered(b, [scan], share=SCAN_SEEN_SHARE) for scan in rest_read)]
        if inside:
            counts["image_regions_no_ocr_needed"] += len(inside)
            counts["image_regions_in_layer_scan_rest"] = len(inside)
            large = [b for b in large if not any(b is i for i in inside)]
    rendered = None
    repeated = []
    for box in large:
        record = doc._regions_read.get(digest_of.get(id(box)) or "")
        if record is None:
            continue
        rendered = rendered or _render(page, frame_of(page))
        if _same_visible(record.get("print"), _visible_print(rendered, box, drawn_boxes)):
            repeated.append(box)
        else:
            counts["image_regions_repeat_differs"] = counts.get("image_regions_repeat_differs", 0) + 1
    if repeated:
        counts["image_regions_repeated"] = len(repeated)
        counts["image_regions_no_ocr_needed"] += len(repeated)
        for box in repeated:
            record = doc._regions_read[digest_of[id(box)]]
            if record.get("unread"):
                counts["image_regions_partial"] = counts.get("image_regions_partial", 0) + 1
            copied = _repeat_region(doc, index, box, record, digest_of[id(box)])
            counts["chars_repeated_image"] = counts.get("chars_repeated_image", 0) + copied
        large = [b for b in large if not any(b is r for r in repeated)]
    for box in large:
        if digest_of.get(id(box)):
            doc._regions_read.setdefault(digest_of[id(box)], {"page": index, "box": box, "blocks": []})
    if not large:
        return counts

    def unread(reason: str, box, detail: str | None = None) -> None:
        doc.unread.append(Unread(scope="page", reason=reason, page=index, bbox=box, detail=detail))
        counts["image_regions_unread"] += 1

    engine = engine_for(doc)
    image, scale = rendered or _render(page, frame_of(page))

    def read_region(box) -> None:
        crop = [int(box[0] * scale), int(box[1] * scale), int(box[2] * scale + 0.999), int(box[3] * scale + 0.999)]
        if crop[2] - crop[0] < MIN_REGION_PX or crop[3] - crop[1] < MIN_REGION_PX:
            unread("image_region_too_small", box)
            return
        inside = [b for b in drawn_boxes if b[0] < box[2] and b[2] > box[0] and b[1] < box[3] and b[3] > box[1]]
        region, masked = mask_layer_text(image.crop(crop), (crop[0] / scale, crop[1] / scale), scale, inside)
        if not has_ink(region) and not text_marks(region) and not any(regiontext.text_bands(region)):
            # Not a loss: the layer holds this region's text, or it holds none. Counted in coverage
            # (within image_regions_no_ocr_needed), never as unread: unread is what was not read.
            key = "image_regions_text_in_layer" if masked else "image_regions_blank"
            counts[key] = counts.get(key, 0) + 1
            counts["image_regions_no_ocr_needed"] += 1
            return
        offset = (crop[0] / scale, crop[1] / scale)
        if engine is None or time_up(doc):
            reason = unavailable_reason(doc) if engine is None else "document time limit reached"
            unread("image_region_not_read", box, reason)
            return
        tables, in_cells = _region_tables(doc, index, engine, region, scale, offset)
        if tables:
            # The region's tables are read cell by cell; the rest of the region once, without them.
            doc.blocks.extend(tables)
            counts["chars_ocr"] += in_cells
            counts["image_region_tables"] = counts.get("image_region_tables", 0) + len(tables)
            region = _without(region, scale, [[b.bbox[0] - offset[0], b.bbox[1] - offset[1], b.bbox[2] - offset[0], b.bbox[3] - offset[1]] for b in tables])
            if not has_ink(region) and not any(regiontext.text_bands(region)):
                counts["image_regions_ocr"] += 1
                return
        try:
            result = engine.recognize(region, dpi=round(scale * 72))
        except OcrUnavailable as exc:
            unread("ocr_failed", box, str(exc))
            return
        incomplete_rows = []
        confidence = result.mean_confidence
        if confidence is None or confidence >= REGION_MIN_CONFIDENCE:
            result, incomplete_rows = regiontext.check_lines(
                region, result, engine, round(scale * 72), lambda: time_up(doc)
            )
        if not result.lines:
            if tables:
                counts["image_regions_ocr"] += 1
                if any(regiontext.text_bands(region)) or text_marks(region):
                    counts["image_regions_partial"] = counts.get("image_regions_partial", 0) + 1
                    doc.unread.append(Unread(scope="page", reason="image_region_no_text_found", page=index, bbox=box,
                                             detail="Text-like ink remains outside the table"))
                return
            unread("image_region_no_text_found", box)
            return
        confidence = result.mean_confidence
        if confidence is not None and confidence < REGION_MIN_CONFIDENCE:
            # Logos and drawings yield stray marks at low confidence; they are reported, not emitted.
            unread("image_region_ocr_low_confidence", box, f"mean confidence {confidence}")
            return
        # Region text is placed among the page's text-layer blocks by its top edge (_place_region); where it
        # cannot be, it follows them, flagged.
        flags = ("from_image_region", "reading_order_region_appended") + (("layer_text_masked",) if masked else ())
        short, share = short_for_ink(region, result)
        if short:
            # In a region, ink beyond the text is often the drawing itself: flagged on the block, for review.
            flags += ("ocr_short_for_ink",)
        if incomplete_rows:
            counts["image_regions_partial"] = counts.get("image_regions_partial", 0) + 1
            for left, top, right, bottom in incomplete_rows:
                doc.unread.append(Unread(
                    scope="line", reason="image_region_line_incomplete", page=index,
                    bbox=[left / scale + offset[0], top / scale + offset[1],
                          right / scale + offset[0], bottom / scale + offset[1]],
                    detail="Raster line ink or its word ending could not be confirmed",
                ))
        first = len(doc.blocks)
        numbers = _ocr_number_engine(doc)
        if numbers is not None and numbers is not engine:
            if doc._deadline is None:
                _number_words_ahead(numbers, region, result, round(scale * 72))
            reread, replaced = _reread_number_words(numbers, region, result, round(scale * 72))
            forget_ahead(numbers)
            if reread:
                counts["number_words_reread"] = counts.get("number_words_reread", 0) + reread
                counts["number_words_replaced"] = counts.get("number_words_replaced", 0) + replaced
        counts["chars_ocr"] += _ocr_blocks(
            doc, index, engine, result, scale, offset=(crop[0] / scale, crop[1] / scale), flags=flags, min_confidence=REGION_MIN_CONFIDENCE
        )
        for block in doc.blocks[first:]:
            block.ocr["ink_outside_share"] = share
        paragraphs = len({line.paragraph for line in result.lines})
        if len(doc.blocks) - first < paragraphs:
            if not incomplete_rows:
                counts["image_regions_partial"] = counts.get("image_regions_partial", 0) + 1
            doc.unread.append(
                Unread(scope="page", reason="image_region_ocr_low_confidence", page=index, bbox=box,
                       detail=f"{paragraphs - (len(doc.blocks) - first)} of {paragraphs} paragraphs below confidence {REGION_MIN_CONFIDENCE:g}")
            )
        counts["image_regions_ocr"] += 1

    for box in large:
        mark = len(doc.blocks)
        first_unread = len(doc.unread)
        read_region(box)
        record = doc._regions_read.get(digest_of.get(id(box), ""))
        if record is not None and record["box"] is box:
            record["blocks"] = [copy.deepcopy(b) for b in doc.blocks[mark:]]
            record["unread"] = list(doc.unread[first_unread:])
            record["print"] = _visible_print((image, scale), box, drawn_boxes)
        if _place_region(doc, index, mark, box):
            counts["image_regions_placed"] = counts.get("image_regions_placed", 0) + 1
    return counts


def _place_region(doc: Document, index: int, mark: int, box) -> bool:
    """Move a region's blocks (``doc.blocks[mark:]``) from the page's end to its place in the reading
    order, by the box its text covers (the union of those blocks; the image's box only when they have
    none: a full-slide background image would put a bottom logo strip's text at the page top). They go
    before the first of the page's earlier blocks in their column (overlapping them across) whose top
    is below the text's top, and before any blocks of the page just before that one which start at or
    below the text's bottom; else after the last of them, and past any later block of the page whose
    bottom is above the text's top. Placed blocks are flagged ``reading_order_region_placed`` instead
    of ``reading_order_region_appended``. Text beside no block of the page (a figure in an empty
    column), or below all of them, stays at the end. Returns whether it moved."""
    new = doc.blocks[mark:]
    if not new:
        return False
    boxes = [b.bbox for b in new if b.bbox is not None]
    if boxes:
        box = [min(b[0] for b in boxes), min(b[1] for b in boxes), max(b[2] for b in boxes), max(b[3] for b in boxes)]
    column = [i for i in range(mark) if doc.blocks[i].page == index and doc.blocks[i].bbox is not None
              and min(doc.blocks[i].bbox[2], box[2]) > max(doc.blocks[i].bbox[0], box[0])]
    if not column:
        return False
    at = next((i for i in column if doc.blocks[i].bbox[1] > box[1]), None)
    if at is not None:
        # The text's column can start below an earlier block of another column: step back over the
        # page's blocks before it that start at or below the text's bottom (a top-of-page region).
        while at > 0 and doc.blocks[at - 1].page == index and doc.blocks[at - 1].bbox is not None and doc.blocks[at - 1].bbox[1] >= box[3]:
            at -= 1
    if at is None:
        at = column[-1] + 1
        while at < mark and doc.blocks[at].page == index and doc.blocks[at].bbox is not None and doc.blocks[at].bbox[3] <= box[1]:
            at += 1
    if at >= mark:
        return False
    del doc.blocks[mark:]
    doc.blocks[at:at] = new
    for block in new:
        block.flags = [("reading_order_region_placed" if f == "reading_order_region_appended" else f) for f in block.flags]
    return True


# A grid found in an image region is a table only when it holds records: charts, photos and
# diagrams have ruled lines too, but their "cells" hold bars, pictures, axis ticks or nothing.
REGION_TABLE_RECORD_ROWS = 2  # at least this many rows with REGION_TABLE_RECORD_CELLS cells of text
REGION_TABLE_RECORD_CELLS = 2
REGION_TABLE_MIN_ALNUM = 2  # a cell of text holds at least this many letters or digits (not "|", "1", ".")
REGION_TABLE_SOLID_LEVEL = 128  # pixels darker than this are solid ink (bars, photos), not light shading
REGION_TABLE_SOLID_SHARE = 0.5  # a cell more than this dark is solid
REGION_TABLE_MAX_SOLID_CELLS = 0.3  # a grid with more than this share of solid cells is a chart or a picture


def _solid_share(region, grid, scale: float) -> float:
    """The share of a grid's cells that are mostly solid ink: bars, photographs, filled shapes."""
    cells = [c for row in grid.rows for c in row if not c["placeholder"]]
    solid = 0
    for cell in cells:
        histogram = cell_crop(region, cell["box"], scale).convert("L").histogram()
        if sum(histogram[:REGION_TABLE_SOLID_LEVEL]) > REGION_TABLE_SOLID_SHARE * max(sum(histogram), 1):
            solid += 1
    return solid / max(len(cells), 1)


def _region_tables(doc: Document, index: int, engine, region, scale: float, offset) -> tuple[list[Block], int]:
    """Ruled tables inside an image region of a text-layer page (T6), read cell by cell (D3e).

    A grid is kept only as a table of **records**: at most ``REGION_TABLE_MAX_SOLID_CELLS`` of its
    cells solid (bars and photographs are not cells of text), at least ``REGION_TABLE_RECORD_ROWS``
    rows that each hold ``REGION_TABLE_RECORD_CELLS`` cells of text (``REGION_TABLE_MIN_ALNUM``
    letters or digits each: axis ticks and stray marks are not text), and a mean confidence of at
    least ``REGION_MIN_CONFIDENCE``. Otherwise the grid is dropped, with anything it recorded, and the
    region is read by region OCR as before.
    """
    grids = [g for g in tables_in(region, scale) if len(g.rows) >= REGION_TABLE_RECORD_ROWS and max(len(r) for r in g.rows) >= REGION_TABLE_RECORD_CELLS]
    grids = [g for g in grids if _solid_share(region, g, scale) <= REGION_TABLE_MAX_SOLID_CELLS]
    if not grids:
        return [], 0
    numbers = _ocr_number_engine(doc)
    kept: list[Block] = []
    total = 0
    for grid in grids:
        mark = len(doc.unread)
        blocks, read = _ocr_tables(doc, index, engine, region, scale, [grid], None if numbers is engine else numbers, offset=offset)
        block = blocks[0]
        records = sum(
            1 for row in block.cells
            if sum(1 for c in row if sum(ch.isalnum() for ch in c.text) >= REGION_TABLE_MIN_ALNUM) >= REGION_TABLE_RECORD_CELLS
        )
        confidence = (block.ocr or {}).get("mean_confidence")
        if records >= REGION_TABLE_RECORD_ROWS and (confidence is None or confidence >= REGION_MIN_CONFIDENCE):
            block.flags += ["from_image_region", "reading_order_region_appended"]
            kept.append(block)
            total += read
        else:
            del doc.unread[mark:]  # not a table: what it recorded goes with it
    return kept, total


# Classes read through the text layer. T2 (a visual-order stream) is read by the same geometric
# line building, since D2a. T6 image regions go to region OCR.
READ_CLASSES = ("T1", "T2", "T6")
# Classes read by OCR: a foreign OCR layer (ignored) and image-only pages. T2 pages whose words
# are drawn reversed join them.
OCR_CLASSES = ("T4", "T5")
_NO_ROUTE = {
    "T3": "broken font mapping; repairs and the T3 route arrive in D2c and D2d",
}
