"""Invented text and geometry for the column-order tests."""

from heocr.ocr.tesseract import OcrLine, OcrWord


def line(*spans, y):
    words = [OcrWord(text, [left, y, right, y + 20], 95.0) for text, left, right in spans]
    return OcrLine(" ".join(w.text for w in words), [words[-1].bbox[0], y, words[0].bbox[2], y + 20], words=words)


def prose(x, y):
    return line(*[(word, x - 80 * i - 74, x - 80 * i)
                  for i, word in enumerate(("מילים", "רבות", "נכתבו", "כאן", "בספר"))], y=y)


def agenda(gap=14):
    # Right column below the title, left column above it. The original OCR
    # order has the title between them, but the network split it at a space.
    earlier = [prose(480, y) for y in (30, 60, 90)]
    title = line(("ב.", 650, 680), ("סדר", 500 + gap, 645),
                 ("הדיון", 405, 500), ("הבא", 320, 400), y=140)
    later = [prose(920, y) for y in (190, 220, 250)]
    return earlier + [title] + later


def short_columns():
    """An intact heading between two pairs of RTL columns."""
    title = line(("ב.", 592, 622), ("שאלות", 493, 585), ("ותשובות", 378, 486), y=140)
    return ([prose(920, y) for y in (30, 60, 90)] + [prose(480, y) for y in (30, 60, 90)]
            + [title] + [prose(920, y) for y in (190, 220, 250)] + [prose(480, y) for y in (190, 220, 250)])
