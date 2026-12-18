"""Invented word boxes for a single mixed-direction contact line."""

from heocr.ocr.tesseract import OcrLine, OcrWord


def fields(left, mark, right, *, width=None, gap=4, dy=0):
    if width is None:
        width = 2 if mark == "|" else 12
    x = 125 + gap
    y = 12 + dy
    words = [
        OcrWord(left, [10, 12, 125, 28], 96),
        OcrWord(mark, [x, y, x + width, y + 16], 92),
        OcrWord(right, [x + width + gap, 12, 290, 28], 90),
        OcrWord("דואר", [305, 12, 350, 28], 99),
    ]
    # Return the OCR records in descending x. Geometry must decide the order.
    words.reverse()
    return OcrLine(" ".join(w.text for w in words), [10, 12, 350, 28], [w.confidence for w in words], words=words)
