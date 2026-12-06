"""Invented RTL report shapes from an outside retest, with exact expected text."""

import json
from pathlib import Path

import pypdfium2

from tests.synth.pdf import PdfPage, TextLine, make_pdf

EXPECTED = json.loads(Path(__file__).with_name("inspection_expected.json").read_text(encoding="utf-8"))


def _rasters(pages):
    with pypdfium2.PdfDocument(make_pdf(pages)) as pdf:
        result = []
        for page in pdf:
            bitmap = page.render(scale=3)
            result.append(bitmap.to_pil().convert("L"))
            bitmap.close()
            page.close()
        return result


def continuation(*, scan=False):
    name = "rtl-blank-scan.pdf" if scan else "rtl-blank-continuation.pdf"
    expected = EXPECTED[name]
    split = expected["continued_after_row"]
    first = PdfPage(lines=[TextLine("דוח דוגמה סינתטי", 550, 803),
                           TextLine(expected["subtopic"], 550, 230)])
    second = PdfPage(lines=[TextLine("בדיקה תקופתית", 550, 659),
                            TextLine("לא נבדק במועד זה", 550, 614)])
    for page, rows, top in ((first, expected["rows"][:split], 220), (second, expected["rows"][split:], 820)):
        left, notes, response, right = 40, 220, 320, 555
        bottom = top - 51 * len(rows)
        page.rules = [(x, top, x, bottom) for x in (left, notes, response, right)]
        page.rules += [(left, top - 51 * n, right, top - 51 * n) for n in range(len(rows) + 1)]
        for n, cells in enumerate(rows):
            for x, cell in zip((right, response, notes), cells):
                for k, line in enumerate(cell.splitlines()):
                    page.lines.append(TextLine(line, x - 10, top - 18 - 51 * n - 18 * k))
    if scan:
        return make_pdf([PdfPage(rasters=[(0, 0, 595, 842, image)]) for image in _rasters([first, second])])
    return make_pdf([first, second])


def mixed_body(*, blank=False):
    from PIL import Image, ImageDraw

    image = Image.new("L", (1545, 600), 255)
    draw = ImageDraw.Draw(image)
    if not blank:
        for i, line in enumerate(EXPECTED["mixed-image-body.pdf"]["body"]):
            y = 125 + 165 * i
            for j, character in enumerate(line):
                if character != " ":
                    x = 1450 - 30 * j
                    draw.rectangle((x, y, x + 12, y + 33), fill=0)
    return make_pdf([PdfPage(
        lines=[TextLine("דוח דוגמה סינתטי", 550, 798), TextLine("עמוד 1 מתוך 1", 550, 42)],
        rasters=[(40, 512, 515, 200, image)],
    )])
