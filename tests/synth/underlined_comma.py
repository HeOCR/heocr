"""Invented Hebrew workshop list with punctuation just above a rule."""

from PIL import Image, ImageDraw

from heocr.ocr.tesseract import OcrLine, OcrWord


READING = "נביא חוטים. צבעים, ונייר"
PRINTED = "נביא חוטים, צבעים, ונייר"


def workshop(*, dot=False, underline=True, separate=False, faint=False, shift=0, broken=False):
    page = Image.new("L", (720, 900), 255)
    draw = ImageDraw.Draw(page)
    ink = 180 if faint else 25
    words = []
    for i, token in enumerate(READING.split()):
        x = 500 - i * 138
        y = 90 + (shift if i == 2 else 0)
        for start in range(x + 15, x + 100, 18):
            draw.rectangle((start, y, start + 11, y + 25), fill=ink)
        if i in (1, 2):
            if dot and i == 1:
                draw.ellipse((x, y + 20, x + 6, y + 26), fill=ink)
            else:
                draw.ellipse((x, y + 19, x + 6, y + 25), fill=ink)
                draw.polygon([(x + 2, y + 24), (x + 6, y + 23), (x + 2, y + 30), (x, y + 30)], fill=ink)
                if broken and i == 1:
                    draw.line((x, y + 25, x + 6, y + 25), fill=255)
        if underline and (not separate or i != 2):
            draw.rectangle((x - 5, y + 33, x + 109, y + 36), fill=ink)
        words.append(OcrWord(token, [x, y, x + 100, y + 31], 60 if i == 1 else 96))
    return page, OcrLine(READING, [86, 90, 600, 121], [w.confidence for w in words], words=words)
