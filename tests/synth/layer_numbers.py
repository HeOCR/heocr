"""Invented rows of figures painted behind the page or over a background."""

import math
import zlib

from PIL import Image, ImageDraw


def sheet(*, angle=0, rules=True, foreground=False, vertical=None, offset=0, invisible=False, boxed=False, split=False):
    gray = Image.new("L", (900, 1200), 255)
    draw = ImageDraw.Draw(gray)
    if boxed:
        draw.rectangle((90, 195, 810, 825), outline=0, width=3)
    elif rules:
        for y in (195, 825):
            draw.line((90, y, 810, y), fill=0, width=3)
        if vertical:
            draw.line((vertical * 3, 195, vertical * 3, 825), fill=0, width=3)
    a = math.radians(angle)
    ca, sa = math.cos(a), math.sin(a)
    layer = bytearray()

    def line(x, y, text):
        u = 150 + ca * (x - 150) + sa * (y - 200)
        v = 200 - sa * (x - 150) + ca * (y - 200)
        draw.text((3 * x, 3 * y - 10), text, fill=0)
        layer.extend(f"BT /F 10 Tf {3 if invisible else 0} Tr {u:.3f} {400-v:.3f} Td ({text}) Tj ET\n".encode())

    line(40, 40, "Orders")
    for r in range(8):
        if boxed:
            line(38, 85 + 24 * r, f"Send {r + 11} items using form 712")
        else:
            for c in range(6):
                text = "2 13" if split and r == 3 and c == 2 else str(1000 + 10 * r + c)
                line(38 + 39 * c + offset, 85 + 24 * r, text)
    line(40, 310, "End")
    pixels = zlib.compress(gray.rotate(angle, resample=Image.Resampling.BICUBIC, fillcolor=255).tobytes())
    scan = b"q 300 0 0 400 0 0 cm /I Do Q\n"
    stream = scan + layer if foreground or invisible else layer + scan
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 300 400] /Contents 5 0 R "
        b"/Resources << /XObject << /I 4 0 R >> /Font << /F 6 0 R >> >> >>",
        b"<< /Type /XObject /Subtype /Image /Width 900 /Height 1200 /BitsPerComponent 8 "
        b"/ColorSpace /DeviceGray /Filter /FlateDecode /Length %d >>\nstream\n" % len(pixels) + pixels + b"\nendstream",
        b"<< /Length %d >>\nstream\n" % len(stream) + stream + b"\nendstream",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Courier >>",
    ]
    data = bytearray(b"%PDF-1.4\n")
    offsets = []
    for index, item in enumerate(objects, 1):
        offsets.append(len(data))
        data.extend(b"%d 0 obj\n" % index + item + b"\nendobj\n")
    start = len(data)
    data.extend(b"xref\n0 7\n0000000000 65535 f \n")
    for offset in offsets:
        data.extend(b"%010d 00000 n \n" % offset)
    data.extend(b"trailer << /Size 7 /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n" % start)
    return bytes(data)
