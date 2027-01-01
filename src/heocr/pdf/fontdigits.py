"""Digits whose text map contradicts the font that draws them.

Some producers write a font's text map (ToUnicode) wrongly for its digit glyphs: the page draws "2012"
and the layer says "1161". Word 2007 and 2010 "Save as PDF" do this for TrueType subsets of David,
Arial, Calibri and others. Text extraction trusts the map, so the layer's digits are wrong while its
letters are right. The map is not one-to-one (several digit glyphs decode as the same digit), so the
layer's text alone cannot be undone. The font program embedded in the file still carries its own
character map (the TrueType ``cmap``) and outlines, and they say which digit each glyph is.

Two steps use them:

1. **Which fonts.** pdfium draws, for a code point U, the glyph the PDF's text map reaches for U
   (``FPDFFont_GetGlyphPath``). When that glyph's outline box is the box of the glyph the font's own
   ``cmap`` gives another digit, and not U's, the text map and the font disagree about U
   (``contradicted_digits``). Every digit the page draws in such a font is then in doubt.
2. **Which digit each glyph is.** For a digit in such a font, pdfium's box of the glyph actually drawn
   (``char_shape``) is compared with the font's ten digit glyphs (``DigitFont.digits_for``). When it
   matches exactly one, that is the digit the reader sees. When it matches none, it may be another
   character the map decodes as a digit (Word's maps send "/" to "8"): the one glyph of the font's
   ``cmap`` with that box names it (``DigitFont.char_for``). When it matches several (two digits of the
   same size) or none, the glyph is left to OCR: ``heocr.pdf.reader._settle_unsure_digits`` reads its
   numbers again from the page's image, and learns each such glyph's digit once for the document
   (``DigitFonts.learned``).

Only embedded TrueType programs (``glyf``) with a Unicode or symbol ``cmap`` are checked; any other font
passes unchecked. Standard library and pdfium only.
"""

from __future__ import annotations

import ctypes
import hashlib
import struct
from collections import Counter
from dataclasses import dataclass, field

# Boxes are compared in em units. pdfium's path and the glyf header box agree to 1/1000 em for the same
# glyph; two different digit glyphs differ by several hundredths.
BOX_TOLERANCE_EM = 0.01
# pdfium keeps a character's glyph box in whole thousandths of an em, so the glyph drawn and the font's
# own glyph of the same digit agree to 0.002 em. Digit glyphs of the fonts this was built on differ by
# 0.005 em or more where they differ at all; closer than that, the glyph is left to OCR.
GLYPH_TOLERANCE_EM = 0.003
# pdfium raises the top of a CID font's glyph box by 1/64 of itself (CPDF_CIDFont::GetCharBBox); a simple
# TrueType font's box is as the font has it. Both are tried.
CID_TOP_RAISE = 65 / 64
# A glyph its box does not settle is learned from OCR once this many readings agree on it and none
# disagrees; until then each of its numbers is read on its own.
LEARNED_AFTER = 3
DIGITS = range(0x30, 0x3A)


def _tables(data: bytes) -> dict[str, bytes] | None:
    if len(data) < 12 or data[:4] not in (b"\x00\x01\x00\x00", b"true"):
        return None
    count = struct.unpack(">H", data[4:6])[0]
    out = {}
    for i in range(count):
        start = 12 + 16 * i
        if start + 16 > len(data):
            return None
        tag, _, offset, length = struct.unpack(">4sIII", data[start : start + 16])
        out[tag.decode("latin1")] = data[offset : offset + length]
    return out


def _cmap(table: bytes) -> dict[int, int]:
    """Code point -> glyph from a Windows Unicode or symbol subtable."""
    try:
        count = struct.unpack(">H", table[2:4])[0]
        offsets = {}
        for i in range(count):
            platform, encoding, offset = struct.unpack(">HHI", table[4 + 8 * i : 12 + 8 * i])
            offsets.setdefault((platform, encoding), offset)
        # A Macintosh Roman byte table can index a subset's PDF encoding slots.
        # LibreOffice writes such tables next to a valid ToUnicode map. Their ASCII
        # slots may point to unrelated glyphs and cannot independently name digits.
        for key in ((3, 1), (3, 0)):
            if key not in offsets:
                continue
            sub = table[offsets[key] :]
            fmt = struct.unpack(">H", sub[:2])[0]
            out: dict[int, int] = {}
            if fmt == 4:
                seg2 = struct.unpack(">H", sub[6:8])[0]
                seg = seg2 // 2
                ends = struct.unpack(f">{seg}H", sub[14 : 14 + seg2])
                base = 16 + seg2
                starts = struct.unpack(f">{seg}H", sub[base : base + seg2])
                deltas = struct.unpack(f">{seg}h", sub[base + seg2 : base + 2 * seg2])
                ranges_at = base + 2 * seg2
                ranges = struct.unpack(f">{seg}H", sub[ranges_at : ranges_at + seg2])
                for k in range(seg):
                    for code in range(starts[k], ends[k] + 1):
                        if code == 0xFFFF:
                            continue
                        if ranges[k] == 0:
                            glyph = (code + deltas[k]) & 0xFFFF
                        else:
                            at = ranges_at + 2 * k + ranges[k] + 2 * (code - starts[k])
                            glyph = struct.unpack(">H", sub[at : at + 2])[0]
                            glyph = (glyph + deltas[k]) & 0xFFFF if glyph else 0
                        out[code] = glyph
            elif fmt == 6:
                first, n = struct.unpack(">HH", sub[6:10])
                out = {first + k: struct.unpack(">H", sub[10 + 2 * k : 12 + 2 * k])[0] for k in range(n)}
            elif fmt == 0:
                out = {k: sub[6 + k] for k in range(256)}
            else:
                continue
            if key == (3, 0):  # a symbol font keeps its codes at U+F000 + byte
                out.update({code & 0xFF: glyph for code, glyph in list(out.items()) if 0xF000 <= code <= 0xF0FF})
            return out
    except struct.error:
        return {}
    return {}


def _glyph_boxes(tables: dict[str, bytes]):
    head, loca, glyf = tables.get("head"), tables.get("loca"), tables.get("glyf")
    if not (head and loca and glyf) or len(head) < 54:
        return None
    units = struct.unpack(">H", head[18:20])[0] or 1000
    if struct.unpack(">h", head[50:52])[0] == 1:
        offsets = struct.unpack(f">{len(loca) // 4}I", loca[: len(loca) // 4 * 4])
    else:
        offsets = [2 * v for v in struct.unpack(f">{len(loca) // 2}H", loca[: len(loca) // 2 * 2])]

    def box(glyph: int):
        if glyph + 1 >= len(offsets) or offsets[glyph + 1] <= offsets[glyph] or offsets[glyph] + 10 > len(glyf):
            return None
        return tuple(v / units for v in struct.unpack(">hhhh", glyf[offsets[glyph] + 2 : offsets[glyph] + 10]))

    return box


def _path_box(raw, font, code: int):
    path = raw.FPDFFont_GetGlyphPath(font, code, ctypes.c_float(1000.0))  # in em units at any size; a large size keeps hinting out
    if not path:
        return None
    xs, ys = [], []
    x, y = ctypes.c_float(), ctypes.c_float()
    for k in range(raw.FPDFGlyphPath_CountGlyphSegments(path)):
        segment = raw.FPDFGlyphPath_GetGlyphPathSegment(path, k)
        if segment and raw.FPDFPathSegment_GetPoint(segment, ctypes.byref(x), ctypes.byref(y)):
            xs.append(x.value)
            ys.append(y.value)
    return (min(xs), min(ys), max(xs), max(ys)) if xs else None


def font_program(raw, font) -> bytes | None:
    if raw.FPDFFont_GetIsEmbedded(font) != 1:
        return None
    size = ctypes.c_size_t()
    if not raw.FPDFFont_GetFontData(font, None, 0, ctypes.byref(size)) or not size.value:
        return None
    buffer = (ctypes.c_uint8 * size.value)()
    if not raw.FPDFFont_GetFontData(font, buffer, size.value, ctypes.byref(size)):
        return None
    return bytes(buffer)


def _shape(box) -> tuple[float, float, float]:
    # Width and vertical extent only: FreeType places an outline by the font's side bearing, which need not
    # be the glyph's own left edge.
    return (box[2] - box[0], box[1], box[3])


def _near(a, b, tolerance: float) -> bool:
    return max(abs(x - y) for x, y in zip(a, b)) <= tolerance


@dataclass
class DigitFont:
    """One embedded font's digits: the box of each digit glyph its own ``cmap`` names, and what was found."""

    name: str
    shapes: dict[str, tuple[float, float, float]]  # digit -> (width, bottom, top) of its glyph, in em
    others: list[tuple[tuple[float, float, float], str]] = field(default_factory=list)  # the other glyphs: (box, characters)
    checked: set[int] = field(default_factory=set)  # code points already checked against the text map
    contradicted: set[str] = field(default_factory=set)  # digits the text map sends to another digit's glyph
    by_glyph: Counter = field(default_factory=Counter)  # (layer digit, digit shown) settled by the glyph's box
    by_ocr: Counter = field(default_factory=Counter)  # (layer digit, digit read) settled by OCR
    unresolved: Counter = field(default_factory=Counter)  # layer digit -> left unmapped

    def check(self, raw, font, codes) -> None:
        """Compare the text map with the font for the digit code points ``codes`` not checked yet."""
        for code in sorted(set(codes) - self.checked):
            self.checked.add(code)
            want = self.shapes.get(chr(code))
            got = _path_box(raw, font, code) if want else None
            if not want or not got or _near(want, _shape(got), BOX_TOLERANCE_EM):
                continue
            # a swap of digits, not an alternate form of the same digit (a math or old-style variant has
            # its own outline, matching no other digit)
            if any(other != chr(code) and _near(shape, _shape(got), BOX_TOLERANCE_EM) and not _near(shape, want, BOX_TOLERANCE_EM)
                   for other, shape in self.shapes.items()):
                self.contradicted.add(chr(code))

    def digits_for(self, shape: tuple[float, float, float] | None) -> str:
        """The digits whose glyph has the box ``shape`` (from ``char_shape``), in order; "" when none or unknown."""
        if shape is None:
            return ""
        out = []
        for digit, (width, bottom, top) in sorted(self.shapes.items()):
            if any(_near(shape, (width, bottom, t), GLYPH_TOLERANCE_EM) for t in (top, top * CID_TOP_RAISE)):
                out.append(digit)
        return "".join(out)

    def char_for(self, shape: tuple[float, float, float] | None) -> str:
        """For a glyph that is no digit of the font: the one character whose glyph has the box ``shape``
        (a "/" the text map decodes as "8"); "" when none, several glyphs, or a glyph of several characters
        has it."""
        if shape is None:
            return ""
        found = [chars for box, chars in self.others
                 if any(_near(shape, (box[0], box[1], t), GLYPH_TOLERANCE_EM) for t in (box[2], box[2] * CID_TOP_RAISE))]
        return found[0] if len(found) == 1 and len(found[0]) == 1 else ""

    def record(self) -> dict:
        """The document-level log entry (``Document.font_maps``): counts only, no text."""

        def table(pairs: Counter) -> dict:
            out: dict[str, dict[str, int]] = {}
            for (layer, shown), n in sorted(pairs.items()):
                out.setdefault(layer, {})[shown] = n
            return out

        return {
            "rule": "font_digit_glyphs",
            "font": self.name,
            "map": table(self.by_glyph),
            "by_ocr": table(self.by_ocr),
            "unresolved": dict(sorted(self.unresolved.items())),
        }


def _base_name(raw, font) -> str:
    buffer = ctypes.create_string_buffer(256)
    length = raw.FPDFFont_GetBaseFontName(font, buffer, 256)
    return buffer.value.decode("latin1", "replace") if length > 0 else ""


@dataclass
class DigitFonts:
    """The digit fonts of one document: each embedded program checked once, and the glyphs learned by OCR."""

    fonts: dict[tuple[str, str], DigitFont | None] = field(default_factory=dict)
    votes: dict[tuple, Counter] = field(default_factory=dict)  # (font key, glyph shape) -> digits OCR read for it

    def font(self, raw, font, codes) -> tuple[tuple[str, str], DigitFont] | None:
        """The font's key and digits when its text map contradicts it for one of ``codes`` (digit code
        points it draws) or did on an earlier page; None otherwise or when it cannot be checked."""
        data = font_program(raw, font)
        if not data:
            return None
        key = (_base_name(raw, font), hashlib.blake2b(data, digest_size=16).hexdigest())
        if key not in self.fonts:
            self.fonts[key] = _digit_font(key[0], data)
        found = self.fonts[key]
        if found is None:
            return None
        found.check(raw, font, codes)
        return (key, found) if found.contradicted else None

    def learned(self, glyph) -> str | None:
        """The digit OCR settled for ``glyph`` ((font key, shape)): LEARNED_AFTER readings, all the same.
        A glyph whose shape is not known is never learned."""
        votes = self.votes.get(glyph) if glyph[1] is not None else None
        if not votes or len(votes) != 1:
            return None
        digit, n = next(iter(votes.items()))
        return digit if n >= LEARNED_AFTER else None

    def vote(self, glyph, digit: str) -> None:
        if glyph[1] is not None:
            self.votes.setdefault(glyph, Counter())[digit] += 1

    def records(self) -> list[dict]:
        return [font.record() for font in self.fonts.values() if font is not None and font.contradicted]


def _digit_font(name: str, data: bytes, *, require_digits: bool = True) -> DigitFont | None:
    tables = _tables(data)
    if not tables or "cmap" not in tables:
        return None
    cmap = _cmap(tables["cmap"])
    box = _glyph_boxes(tables)
    if not cmap or box is None:
        return None
    shapes = {}
    for code in DIGITS:
        glyph_box = box(cmap[code]) if cmap.get(code) else None
        if glyph_box:
            shapes[chr(code)] = _shape(glyph_box)
    if require_digits and not shapes:
        return None
    # the font's other characters, by glyph: printable ones outside the private-use and symbol ranges
    chars: dict[int, str] = {}
    for code, glyph in sorted(cmap.items()):
        if glyph and code not in DIGITS and 0x20 < code < 0xE000 and chr(code).isprintable():
            chars[glyph] = chars.get(glyph, "") + chr(code)
    others = [(_shape(glyph_box), text) for glyph, text in chars.items() if (glyph_box := box(glyph))]
    return DigitFont(name, shapes, others)


# A space can have a box. Require different letter outlines in the same font before
# calling its mapping broken, and ignore the hairline boxes PDFium gives genuine blanks.
MIN_SPACE_LETTERS = 3
MIN_SPACE_HEIGHT_EM = 0.25


def letters_mapped_to_spaces(raw, textpage, indices: list[int]) -> int:
    """Lower bound on Hebrew letters decoded as spaces in one visible font on a page.

    PDFium collapses adjacent spaces. Even when the font names each surviving glyph,
    substituting its letter would leave holes. Use the evidence to question the layer.
    """
    if len(indices) < MIN_SPACE_LETTERS:
        return 0
    shapes = Counter()
    for index in indices:
        shape = char_shape(raw, textpage, index)
        if shape and shape[2] - shape[1] >= MIN_SPACE_HEIGHT_EM:
            shapes[shape] += 1
    if len(shapes) < MIN_SPACE_LETTERS:
        return 0
    obj = raw.FPDFText_GetTextObject(textpage, indices[0])
    data = font_program(raw, raw.FPDFTextObj_GetFont(obj))
    font = _digit_font("", data, require_digits=False) if data else None
    if font is None:
        return 0
    letters = Counter()
    for shape, count in shapes.items():
        letter = font.char_for(shape)
        if "א" <= letter <= "ת" and not font.digits_for(shape):
            letters[letter] += count
    return sum(letters.values()) if len(letters) >= MIN_SPACE_LETTERS else 0


def contradicted_digits(raw, font, digits=DIGITS) -> set[str]:
    """The digits among ``digits`` (code points) that the PDF's text map sends to the glyph the embedded
    font's own ``cmap`` gives another digit. Empty when the font cannot be checked."""
    data = font_program(raw, font)
    found = _digit_font("", data) if data else None
    if found is None:
        return set()
    found.check(raw, font, digits)
    return found.contradicted


def char_shape(raw, textpage, index: int) -> tuple[float, float, float] | None:
    """The box of the glyph drawn for character ``index``, as (width, bottom, top) in em from its origin;
    None for text that is not upright or has no size."""
    matrix = raw.FS_MATRIX()
    size = raw.FPDFText_GetFontSize(textpage, index)
    if not raw.FPDFText_GetMatrix(textpage, index, ctypes.byref(matrix)) or size <= 0:
        return None
    if matrix.b or matrix.c or matrix.a <= 0 or matrix.d <= 0:
        return None
    left, right, bottom, top = (ctypes.c_double() for _ in range(4))
    x, y = ctypes.c_double(), ctypes.c_double()
    if not (raw.FPDFText_GetCharBox(textpage, index, ctypes.byref(left), ctypes.byref(right), ctypes.byref(bottom), ctypes.byref(top))
            and raw.FPDFText_GetCharOrigin(textpage, index, ctypes.byref(x), ctypes.byref(y))):
        return None
    # pdfium's font size leaves out the text matrix, whose scale is the matrix's own
    across, up = size * matrix.a, size * matrix.d
    return ((right.value - left.value) / across, (bottom.value - y.value) / up, (top.value - y.value) / up)
