"""A tiny TrueType font of rectangle digits, and a one-page PDF that draws digits in it as a Type0 font
(Identity-H, CIDToGIDMap Identity) with a ToUnicode map of our choice. For ``fontdigits`` tests.

Glyph 0 is .notdef, glyphs 1-10 are the digits 0-9 (each a rectangle of its own size, so their outline
boxes differ), glyph 11 is a space, glyph 12 an alternate form of the digit 2 (its own box, in no cmap
entry), glyph 13 a slash. The font's cmap maps U+0030-U+0039 to glyphs 1-10, U+0020 to glyph 11 and
U+002F to glyph 13. ``same_size`` gives
some digits the rectangle of another, as tabular digits of one size are.
"""

from __future__ import annotations

import struct

UNITS = 1000
DIGIT_GLYPH = {str(d): d + 1 for d in range(10)}
SPACE_GLYPH = 11
ALT_TWO_GLYPH = 12
SLASH_GLYPH = 13


def _rect(x0: int, y0: int, x1: int, y1: int, *, diamond=False) -> bytes:
    header = struct.pack(">hhhhh", 1, x0, y0, x1, y1)
    points = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
    if diamond:
        x, y = (x0 + x1) // 2, (y0 + y1) // 2
        points = [(x, y0), (x1, y), (x, y1), (x0, y)]
    xs, ys, last = [], [], (0, 0)
    for x, y in points:
        xs.append(x - last[0]); ys.append(y - last[1]); last = (x, y)
    body = struct.pack(">H", 3) + struct.pack(">H", 0) + bytes([0x01] * 4)
    body += b"".join(struct.pack(">h", v) for v in xs) + b"".join(struct.pack(">h", v) for v in ys)
    data = header + body
    return data + b"\x00" * (len(data) % 2)


def _glyphs(same_size: dict[str, str] | None = None) -> list[bytes]:
    glyphs = [b""]  # .notdef
    for d in range(10):
        e = int((same_size or {}).get(str(d), d))
        glyphs.append(_rect(40, 0, 340 + 30 * e, 500 + 20 * e))
    glyphs.append(b"")  # space
    glyphs.append(_rect(60, -40, 420, 640))  # an alternate two
    glyphs.append(_rect(20, -60, 280, 720))  # a slash
    return glyphs


def _cmap(mac_slots: bool, hebrew: bool) -> bytes:
    if mac_slots:
        slots = bytearray(256)
        for digit, glyph in DIGIT_GLYPH.items():
            slots[ord(digit)] = glyph
        slots[ord("0")], slots[ord("4")] = slots[ord("4")], slots[ord("0")]
        return struct.pack(">HHHHIHHH", 0, 1, 1, 0, 12, 0, 262, 0) + slots
    segments = [(0x20, 0x20, SPACE_GLYPH - 0x20), (0x2F, 0x2F, SLASH_GLYPH - 0x2F), (0x30, 0x39, 1 - 0x30), (0xFFFF, 0xFFFF, 1)]
    if hebrew:  # Use the first four glyphs for letters instead of digits.
        segments[2:3] = [(0x34, 0x39, 5 - 0x34), (0x5D0, 0x5D3, 1 - 0x5D0)]
    n = len(segments)
    sub = struct.pack(">HHHHHHH", 4, 0, 0, 2 * n, 8, 2, 2 * n - 8)
    sub += b"".join(struct.pack(">H", e) for _, e, _ in segments) + b"\x00\x00"
    sub += b"".join(struct.pack(">H", s) for s, _, _ in segments)
    sub += b"".join(struct.pack(">h", d) for _, _, d in segments)
    sub += b"".join(struct.pack(">H", 0) for _ in segments)
    sub = sub[:2] + struct.pack(">H", len(sub)) + sub[4:]
    return struct.pack(">HHHHI", 0, 1, 3, 1, 12) + sub


def font_program(same_size: dict[str, str] | None = None, *, mac_slots: bool = False, symbol: bytes | None = None, hebrew: bool = False) -> bytes:
    glyphs = _glyphs(same_size)
    if symbol:
        glyphs[ALT_TWO_GLYPH] = symbol
    glyf, offsets = b"", []
    for g in glyphs:
        offsets.append(len(glyf)); glyf += g
    offsets.append(len(glyf))
    loca = b"".join(struct.pack(">I", o) for o in offsets)
    n = len(glyphs)
    tables = {
        "cmap": _cmap(mac_slots, hebrew),
        "glyf": glyf,
        "head": struct.pack(">IIIIHHQQhhhhHHhhh", 0x10000, 0x10000, 0, 0x5F0F3CF5, 0, UNITS, 0, 0, 0, -100, 700, 800, 0, 8, 2, 1, 0),
        "hhea": struct.pack(">IhhhHhhhhhhhhhhhH", 0x10000, 800, -200, 0, 600, 0, 0, 600, 1, 0, 0, 0, 0, 0, 0, 0, n),
        "hmtx": b"".join(struct.pack(">Hh", 250 if i == SPACE_GLYPH else 600, struct.unpack(">h", g[2:4])[0] if g else 0)
                         for i, g in enumerate(glyphs)),
        "loca": loca,
        "maxp": struct.pack(">IHHHHHHHHHHHHHH", 0x10000, n, 4, 1, 0, 0, 2, 0, 0, 0, 0, 0, 0, 0, 0),
        "post": struct.pack(">IIhhIIIII", 0x30000, 0, -100, 50, 0, 0, 0, 0, 0),
    }
    tags = sorted(tables)
    out = struct.pack(">IHHHH", 0x10000, len(tags), 128, 3, len(tags) * 16 - 128)
    offset = 12 + 16 * len(tags)
    directory, body = b"", b""
    for tag in tags:
        data = tables[tag]
        directory += struct.pack(">4sIII", tag.encode(), 0, offset + len(body), len(data))
        body += data + b"\x00" * (-len(data) % 4)
    return out + directory + body


def digit_pdf(lines: list[str], tounicode: dict[int, str] | None = None, glyphs: dict[str, int] | None = None,
              same_size: dict[str, str] | None = None, *, mac_slots: bool = False, symbol: bytes | None = None, hebrew: bool = False, invisible: bool = False) -> bytes:
    """One A4 page drawing each line (digits and spaces) in the rectangle font. ``glyphs`` overrides the
    glyph drawn for a character; ``tounicode`` (glyph -> text) overrides the ToUnicode map, which is
    otherwise right; ``same_size`` (digit -> digit) draws a digit with another's rectangle.
    ``mac_slots`` embeds only a Macintosh byte table with arbitrary subset slots.
    ``hebrew`` assigns the first four rectangles Hebrew letters in the font cmap.
    ``invisible`` sets text rendering mode 3."""
    glyph_of = {**DIGIT_GLYPH, " ": SPACE_GLYPH, "/": SLASH_GLYPH, **(glyphs or {})}
    used = sorted({glyph_of[ch] for line in lines for ch in line})
    to_text = {g: ch for ch, g in {**DIGIT_GLYPH, " ": SPACE_GLYPH, "/": SLASH_GLYPH}.items()}
    to_text.update(tounicode or {})
    cmap_lines = "".join(f"<{g:04X}> <{''.join(f'{ord(c):04X}' for c in to_text[g])}>\n" for g in used if g in to_text)
    cmap = ("/CIDInit /ProcSet findresource begin 12 dict begin begincmap /CIDSystemInfo << /Registry (Adobe) /Ordering (UCS) "
            "/Supplement 0 >> def /CMapName /Adobe-Identity-UCS def /CMapType 2 def 1 begincodespacerange <0000> <FFFF> "
            f"endcodespacerange {len([g for g in used if g in to_text])} beginbfchar\n{cmap_lines}endbfchar endcmap "
            "CMapName currentdict /CMap defineresource pop end end").encode()
    mode = "3 Tr " if invisible else ""
    content = "".join(
        f"BT /F1 12 Tf {mode}1 0 0 1 72 {760 - 20 * i} Tm <{''.join(f'{glyph_of[ch]:04X}' for ch in line)}> Tj ET\n"
        for i, line in enumerate(lines)
    ).encode()
    program = font_program(same_size, mac_slots=mac_slots, symbol=symbol, hebrew=hebrew)
    widths = " ".join(f"{g} [{250 if g == SPACE_GLYPH else 600}]" for g in used)

    def stream(data: bytes, extra: str = "") -> bytes:
        return f"<< /Length {len(data)} {extra}>>\nstream\n".encode() + data + b"\nendstream"

    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 595 842] /Resources << /Font << /F1 5 0 R >> >> /Contents 4 0 R >>",
        stream(content),
        b"<< /Type /Font /Subtype /Type0 /BaseFont /ABCDEE+Rects /Encoding /Identity-H /DescendantFonts [6 0 R] /ToUnicode 9 0 R >>",
        f"<< /Type /Font /Subtype /CIDFontType2 /BaseFont /ABCDEE+Rects /CIDSystemInfo << /Registry (Adobe) /Ordering (Identity) /Supplement 0 >> /FontDescriptor 7 0 R /CIDToGIDMap /Identity /W [{widths}] >>".encode(),
        b"<< /Type /FontDescriptor /FontName /ABCDEE+Rects /Flags 32 /FontBBox [0 -100 700 800] /ItalicAngle 0 /Ascent 800 /Descent -200 /CapHeight 700 /StemV 80 /FontFile2 8 0 R >>",
        stream(program, f"/Length1 {len(program)} "),
        stream(cmap),
    ]
    if symbol:
        objects = [o.replace(b"ABCDEE+Rects", b"Wingdings") if i in (4, 5, 6) else o for i, o in enumerate(objects)]
    out = b"%PDF-1.7\n"
    offsets = []
    for i, obj in enumerate(objects, 1):
        offsets.append(len(out))
        out += f"{i} 0 obj\n".encode() + obj + b"\nendobj\n"
    xref = len(out)
    out += f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode()
    out += b"".join(f"{o:010d} 00000 n \n".encode() for o in offsets)
    out += f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode()
    return out


def symbol_pdf(*, diamond=False, narrow=False, mapped=False, count=1):
    """A made-up symbol font with no Unicode entry for its mark unless requested."""
    shape = _rect(50, 100, 250 if narrow else 550, 600, diamond=diamond)
    return digit_pdf(["* 12345"] * count, {ALT_TWO_GLYPH: "X"} if mapped else None,
                     glyphs={"*": ALT_TWO_GLYPH}, symbol=shape)
