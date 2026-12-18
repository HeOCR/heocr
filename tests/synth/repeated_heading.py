"""Invented Hebrew game schedule with two repetitions of its heading."""

from heocr.ocr.tesseract import OcrLine, OcrWord


HEADING = "פינת לוח המטז קים"
INTACT = "פינת לוח המשחקים"


def row(text, y, *, split=False):
    words = []
    for i, token in enumerate(text.split()):
        x = 510 - i * 86
        words.append(OcrWord(token, [x - 80, y, x, y + 22], 5 if split and i >= 2 else 96))
    return OcrLine(text, [words[-1].bbox[0], y, 510, y + 22], [w.confidence for w in words],
                   paragraph=(str(y), "1"), words=words)


def schedule():
    return [row(HEADING, 40, split=True), row(INTACT + " נפתחת היום", 320), row(INTACT, 740)]
