"""Invented scan with a closed header and rows of printed Hebrew below it."""

from PIL import Image, ImageDraw

from heocr.ocr.tesseract import OcrLine, OcrWord


def header_scan(columns=3):
    """Use fixed word footprints so the ruling search needs no installed fonts."""
    page = Image.new("L", (1200, 1640), 255)
    pen = ImageDraw.Draw(page)
    pitch = 990 // columns
    for col in range(columns + 1):
        x = 110 + col * pitch
        pen.line((x, 280, x, 350), fill=0, width=3)
    for y in (280, 350):
        pen.line((110, y, 1100, y), fill=0, width=3)

    lines = []
    for row in range(16):
        y = 375 + row * 70
        for col, label in enumerate(("מקום המפגש", "שעת הכניסה", "שעת הסיום")[:columns]):
            right = 1080 - col * pitch
            words = []
            for word in label.split():
                left = right - 15 * len(word)
                for x in range(left, right, 15):
                    pen.rectangle((x, y, x + 9, y + 18), fill=0)
                words.append(OcrWord(word, [left, y, right, y + 18], 95))
                right = left - 8
            lines.append(OcrLine(label, [left, y, words[0].bbox[2], y + 18], words=words))
    return page, lines
