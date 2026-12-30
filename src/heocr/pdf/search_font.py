"""Original HeOCRBlank TrueType font for invisible selection, built in memory.

Spaces and direction marks have no outline. A letter is a line retraced to its
start (zero fill area), so viewers have a selection box even with no ink.
No system font, external font data or font-building package is required.
"""

from __future__ import annotations

from ctypes import c_ubyte
from struct import iter_unpack, pack


# OCR line boxes often touch or overlap. Keep the invisible selection
# centered on the print, with a gap so viewers can distinguish adjacent lines.
LINE_FRACTION = .6

# A CID identifies both a Unicode sequence and a glyph metric. Two
# different advances can therefore map to the same ordinary space.
LETTER, SPACE, SMALL_SPACE, DIRECTION = 1, 2, 3, 4
WIDTHS = (500, 500, 210, 80, 0)


def _checksum(data):
    return sum(v for v, in iter_unpack(">I", data)) & 0xffffffff


def _font():
    name = "HeOCRBlank".encode("utf-16-be")
    records = b"".join(pack(">6H", 3, 1, 1033, key, len(name), 0) for key in (1, 4, 6))
    tables = {
        "name": pack(">3H", 0, 3, 6 + len(records)) + records + name,
        "head": pack(">4I2H2Q4h5H", 65536, 65536, 0, 0x5F0F3CF5, 3, 1000, 3700000000, 3700000000,
                     0, -200, 500, 800, 0, 8, 2, 0, 0),
        "hhea": pack(">I16h", 65536, 800, -200, 0, 500, 0, 0, 500, 1, 0, 0, 0, 0, 0, 0, 0, len(WIDTHS)),
        "hmtx": b"".join(pack(">HH", width, 0) for width in WIDTHS),
        "maxp": pack(">I6H16x", 65536, len(WIDTHS), 2, 1, 0, 0, 2),
        "post": pack(">I28x", 3 << 16),
        "OS/2": pack(">5H48x4s3H3h2H", 0, 403, 400, 5, 0, b"NONE", 64, 32, 65, 800, -200, 0, 800, 200),
        "loca": pack(">6H", 0, 0, 11, 11, 11, 11),
        "glyf": pack(">7hBBhBhx", 1, 0, -200, 500, 800, 1, 0, 21, 1, 500, 200, 1000),
        # A format 4 cmap. The PDF's CIDToGIDMap and ToUnicode supply the actual alphabet.
        "cmap": pack(">4HI20H", 0, 1, 3, 1, 12, 4, 40, 0, 6, 4, 1, 2, 32, 65, 65535, 0,
                     32, 65, 65535, 65506, 65472, 1, 0, 0, 0),
    }
    directory = pack(">I4H", 65536, 10, 128, 3, 32)
    body = b""
    for tag, value in sorted(tables.items()):
        offset = 172 + len(body)
        padded = value + bytes(-len(value) % 4)
        directory += pack(">4sIII", tag.encode(), _checksum(padded), offset, len(value))
        if tag == "head":
            adjust = offset + 8
        body += padded
    data = directory + body
    return data[:adjust] + pack(">I", (0xB1B0AFBA - _checksum(data)) & 0xffffffff) + data[adjust + 4:]


def _buffer(data):
    return (c_ubyte * len(data)).from_buffer_copy(data)


def load(pdf, codes):
    import pypdfium2.raw as raw

    if len(codes) > 65535:
        raise ValueError("Too many distinct characters for the PDF search font")
    cmap = ["/CIDInit /ProcSet findresource begin 12 dict begin begincmap",
            "/CIDSystemInfo << /Registry (Adobe) /Ordering (UCS) /Supplement 0 >> def",
            "/CMapName /HeOCR-UCS def /CMapType 2 def",
            "1 begincodespacerange <0000> <FFFF> endcodespacerange"]
    pairs = [f"<{code:04X}> <{ch.encode('utf-16-be').hex()}>" for (ch, _), code in codes.items()]
    for start in range(0, len(pairs), 100):
        group = pairs[start:start + 100]
        cmap.extend([f"{len(group)} beginbfchar", *group, "endbfchar"])
    cmap.append("endcmap CMapName currentdict /CMap defineresource pop end end")
    mapping = b"\0\0" + b"".join(pack(">H", gid) for _, gid in codes)
    data = _font()
    font = raw.FPDFText_LoadCidType2Font(pdf, _buffer(data), len(data), "\n".join(cmap).encode(),
                                        _buffer(mapping), len(mapping))
    if not font:
        raise ValueError("PDFium could not embed the search font")
    return font
