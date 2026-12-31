"""An invented page with short, separately boxed labels beside printed text."""

from PIL import Image, ImageDraw

from heocr.ocr.tesseract import OcrLine, OcrWord


def page(labels, *, side="left", body="פרטי ההצעה", gap=10, indent=None):
    image = Image.new("L", (560, 70 * len(labels) + 30), 255)
    ink = ImageDraw.Draw(image)
    rows = []

    def reading(text, box):
        return OcrLine(text, box, [96], words=[OcrWord(text, box.copy(), 96)])

    for i, label in enumerate(labels):
        x, y = (480 if i != indent else 355), 20 + 70 * i
        ink.rectangle((x + 15, y + 4, x + 27, y + 29), fill=0)
        if side != "none":
            dot = x + (6 if side == "left" else 31)
            ink.rectangle((dot, y + 25, dot + 4, y + 29), fill=0)
        ink.rectangle((60, y + 2, x - gap, y + 29), fill=0)
        number = reading(label, [x, y, x + 40, y + 32])
        line = reading(body, [60, y, x - gap, y + 32])
        rows.append([number, line] if label else [line])
    return image, rows
