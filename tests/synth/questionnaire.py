"""A faint questionnaire on a searchable scan, with a dark banner elsewhere on the page."""

from tests.synth.pdf import PdfPage, TextLine

FAINT = 222

HEADER = ("שאלה", "תשובה", "הערה")
QUESTION = ("האם הארון סגור?", "כן", "דלת תקינה")
OTHER = ("האם הברז סגור?", "לא", "דרוש תיקון")


def questionnaire(rows=(QUESTION,), *, peer=False, top=210, before="", crossing=False):
    from PIL import Image, ImageDraw

    def px(v):
        return round(v * 150 / 72)

    image = Image.new("L", (px(595), px(842)), 255)
    draw = ImageDraw.Draw(image)
    banner = 0 if top > 500 else 640
    draw.rectangle((0, px(banner), image.width, px(banner + 106)), fill=150)
    lines = []
    if before:
        lines.append(TextLine(before, 530, 842 - top + 23, size=10))

    def grid(values, y, step):
        for i in range(len(values) + 1):
            draw.line((px(60), px(y + i * step), px(540), px(y + i * step)), fill=FAINT)
        for x in (60, 200, 380, 540):
            gap = 1 if step < 40 and x in (200, 380) else 0
            for i in range(len(values)):
                draw.line((px(x), px(y + i * step + gap), px(x), px(y + (i + 1) * step - gap)), fill=FAINT)
        for i, row in enumerate(values):
            for text, right in zip(row, (540, 380, 200)):
                if text:
                    x = right - 10 + (21 if crossing and right == 380 else 0)
                    base = y + (i + .6) * step
                    lines.append(TextLine(text, x, 842 - base, size=10))
                    draw.rectangle((px(x - 20), px(base - 8), px(x), px(base)), fill=60)

    grid(rows, top, 28 if len(rows) <= 2 else 40)
    if peer:
        grid((HEADER, OTHER, QUESTION), top + 145, 40)
    return PdfPage(lines=lines, invisible=True, rasters=[(0, 0, 595, 842, image)])
