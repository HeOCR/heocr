"""Synthetic line boxes and ink for checking what remains after OCR."""

from PIL import Image, ImageDraw

from heocr.contract import Block, Document, Line, Page


def section(title="הקמת הגינה", *, left=360, y=240, underline=True, joined=False):
    image = Image.new("L", (1000, 1200), 255)
    ink = ImageDraw.Draw(image)
    opening = Line(title, [left, y, left + 280, y + 24], _words=(("הקמת", 90), ("הגינה", 80)))
    prose = Line("עצי הפרי ניטעו בשורות ליד השער.", [130, y + 47, 890, y + 69], _words=(("עצי", 55),))
    for line in (opening, prose):
        x, t, r, b = line.bbox
        for col in range(x, r - 10, 16):
            ink.rectangle((col, t, col + 6, b - 2), fill=30)
    if underline:
        ink.line((left, y + 26, left + 280, y + 26), fill=30, width=2)

    def block(lines):
        return Block("text", "\n".join(line.text for line in lines), lines=lines, page=0, source="ocr",
                     direction="rtl", ocr={"engine": "crnn", "layout_words": sum(len(line._words) for line in lines)})

    blocks = [block([opening, prose])] if joined else [block([opening]), block([prose])]
    doc = Document("0" * 64, 100, "pdf", "magic", page_count=1, blocks=blocks, pages=[Page(0, 1000, 1200, "T5", "ocr")])
    return image, doc
