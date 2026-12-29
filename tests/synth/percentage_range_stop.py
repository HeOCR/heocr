"""Invented lines for a punctuation disagreement on a Hebrew scan."""

from PIL import Image, ImageDraw

from heocr.ocr.tesseract import OcrLine, OcrWord


def sample():
    image = Image.new("L", (720, 900), 255)
    pen = ImageDraw.Draw(image)
    lines = []
    for i, text in enumerate(("המדידות הצביעו על טווח של", ".35%-42%")):
        y = 90 + 58 * i
        right = 640 - 0 * i
        words = []
        for token in text.split():
            x = right - (176 if "%" in token else 90)
            for start in range(x + 12, right - 8, 15):
                pen.rectangle((start, y, start + 8, y + 27), fill=25)
            if token.endswith(":") or token.startswith("."):
                pen.rectangle((x, y + 23, x + 4, y + 27), fill=25)
            if token.endswith(":"):
                pen.rectangle((x, y + 3, x + 4, y + 7), fill=25)
            words.append(OcrWord(token, [x, y, right, y + 28], 96))
            right = x - 15
        lines.append(OcrLine(text, [x, y, words[0].bbox[2], y + 28], [96] * len(words), words=words))
    return image, lines
