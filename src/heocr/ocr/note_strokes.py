"""Find broken digits where a Hebrew scan left a stray sign before a closing bracket."""

import re

from heocr.ocr.tesseract import OcrLine

# Never retry a letter, an existing number or a mark following a figure.
_PLACEHOLDER = re.compile(r"""['"*׳״‘-”?]{1,2}\)[.,:;]?""")


def _contains(box, part):
    x, y = (part[0] + part[2]) / 2, (part[1] + part[3]) / 2
    return box[0] <= x < box[2] and box[1] <= y < box[3]


def _places(line: OcrLine):
    return [word.bbox for before, word in zip(line.words, line.words[1:])
            if _PLACEHOLDER.fullmatch(word.text) and re.search(r"[א-ת]$", before.text)
            and word.bbox[2] <= before.bbox[0]]


def rejoined(line: OcrLine, window, detect, known):
    """Retry bracketed references on a copy, with narrow gaps in the ink closed.

    The detector returns page coordinates. Keep the original page for all
    readings, including the digit crops. Never compete with an existing mark.
    """
    places = _places(line)
    if not places:
        return []

    from PIL import ImageFilter

    joined = window.filter(ImageFilter.MinFilter(3)).filter(ImageFilter.MaxFilter(3))
    result = []
    for mark in detect(joined):
        if not mark.bracket or mark.digits != 1:
            continue
        if not any(_contains(box, mark.box) and _contains(box, mark.bracket) for box in places):
            continue
        a, b, c, d = mark.box
        if any(left < c and a < right and top < d and b < bottom for left, top, right, bottom in known):
            continue
        result.append(mark)
    return result


def confirmed(number: str, readings, minimum: float) -> bool:
    """A rejoined stroke needs the very same digit at every size."""
    return len(readings) == 3 and len(number) == 1 and number in "123456789" and all(
        text.strip() == number and confidence >= minimum for text, confidence in readings
    )
