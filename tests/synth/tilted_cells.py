"""Invented searchable scan. The layer names a heading, a number and a possible tick."""
import zlib

from PIL import Image, ImageDraw


def form(*, angle=2.5, grid=True, visible=False, contents=None):
    page = Image.new("L", (900, 1200), 255)
    draw = ImageDraw.Draw(page)
    for y in range(90, 360, 45):
        for x in range(90, 780, 42):
            draw.rectangle((x, y, x + 25, y + 19), fill=0)
    if grid:
        for x in (90, 330, 570, 810):
            draw.line((x, 480, x, 960), fill=0, width=2)
        for y in (480, 640, 800, 960):
            draw.line((90, y, 810, y), fill=0, width=2)
        # An isolated printed divider crosses a blank cell.
        draw.line((330, 719, 570, 719), fill=0, width=2)
        for y in (560, 720, 880):
            for x in (210, 450, 690):
                if contents is not None:
                    contents(draw, x, y)
                elif y == 560:
                    draw.line((x - 30, 550, x, 585, x + 30, 525), fill=0, width=7)
    page = page.rotate(angle, resample=Image.Resampling.BICUBIC, fillcolor=255)
    pixels = zlib.compress(page.tobytes())
    layer = (b"q 300 0 0 400 0 0 cm /I Do Q\nBT /F 12 Tf " + (b"0" if visible else b"3")
             + b" Tr 14 370 Td (1234 5678 9012 3456 7890 1234 5678 9012) Tj ET\n"
             b"BT /F 12 Tf 148 210 Td (+) Tj ET\nBT /F 12 Tf 227 210 Td (7) Tj ET")
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 300 400] /Contents 5 0 R "
        b"/Resources << /XObject << /I 4 0 R >> /Font << /F 6 0 R >> >> >>",
        b"<< /Type /XObject /Subtype /Image /Width 900 /Height 1200 /BitsPerComponent 8 "
        b"/ColorSpace /DeviceGray /Filter /FlateDecode /Length %d >>\nstream\n" % len(pixels) + pixels + b"\nendstream",
        b"<< /Length %d >>\nstream\n" % len(layer) + layer + b"\nendstream",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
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
