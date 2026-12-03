"""Boxes printed as "[X]" and "[ ]" in the pieces of a photo: where to look for them, and what goes into the text.

A recognizer makes "]xX(", "1 ]" or nothing of them, and an empty box with a letter in it looks like a ticked one.
``bracketboxes`` tells by the ink between the brackets. It is asked where the text has a bracket or a short odd end, and then
for the pieces above and below in the same place: a form has its boxes in a column, and some are missing from the text.
"""
from __future__ import annotations

import re

_HINT = re.compile(r"[\[\](){}]")
_ODD = re.compile(r"[xX1|Iו\W_]{1,3}")  # a last word like this can be what is left of a box
SIDE = 1.5  # heights by which the boxes of one column lie apart sideways, at most
NEXT = 4.0  # heights from one to the next
_LOOSE = re.compile(r"^[\[\](){}|]+|[\[\](){}|]+$")
_MARKS = "‎‏"


def _bare(text: str) -> str:
    return text.strip(_MARKS)


def settle(read, found, crop, boxes_in) -> int:
    """Put the boxes of the pieces into their lines. ``read``: the page's ``(line, piece's index)``; ``crop(i)``: a piece's image
    and ``back(x, y)``, its place on the page; ``boxes_in``: ``bracketboxes.bracket_boxes``. Returns how many were written."""
    lines = {i: line for line, i in read if line.words}
    asked: set[int] = set()
    sure: dict[int, list] = {}

    def ask(i):
        asked.add(i)
        image, back = crop(i)
        places = []
        for x0, x1, sign in boxes_in(image):
            if sign in ("[X]", "[ ]"):
                ends = [back(x, image.height / 2) for x in (x0, x1)]
                places.append((min(x for x, _ in ends), max(x for x, _ in ends), sign))
        if places:
            sure[i] = places
        return bool(places)

    last = {i: _bare(line.words[-1].text) for i, line in lines.items()}
    news = [i for i, line in lines.items() if _HINT.search(line.text) or _ODD.fullmatch(last[i])]
    news = [i for i in news if ask(i)]
    while news:
        around = []
        for i in lines:
            if i in asked:
                continue
            left = found[i].centre[0] - found[i].width / 2
            for j in news:
                height = found[j].height
                if abs(found[i].centre[1] - found[j].centre[1]) <= NEXT * height and any(abs(left - x0) <= SIDE * height for x0, _, _ in sure[j]):
                    around.append(i)
                    break
        news = [i for i in around if ask(i)]
    return sum(_write(lines[i], place) for i, places in sure.items() for place in places)


def _write(line, place) -> int:
    """The words standing in a box's place give way to it; where there are none it is put in. 1 when the line changed."""
    from heocr.ocr.tesseract import OcrWord

    x0, x1, sign = place
    inside = [word for word in line.words if x0 - 0.1 * (x1 - x0) <= (word.bbox[0] + word.bbox[2]) / 2 <= x1 + 0.1 * (x1 - x0)]
    if any(sum(ch.isalnum() for ch in word.text) > 3 for word in inside):
        return 0  # a word that is read is no box
    if [word.text for word in inside] == [sign]:
        return 0
    box = [x0, min(w.bbox[1] for w in line.words), x1, max(w.bbox[3] for w in line.words)]
    new = OcrWord(sign, box, max((w.confidence for w in inside), default=min(w.confidence for w in line.words)))
    if inside:
        at = next(k for k, word in enumerate(line.words) if word is inside[0])
    else:  # right to left: after every word that stands to its right
        at = sum((word.bbox[0] + word.bbox[2]) / 2 > (x0 + x1) / 2 for word in line.words)
    kept = [word for word in line.words if not any(word is gone for gone in inside)]
    kept.insert(min(at, len(kept)), new)
    for word in kept:
        if word is not new:
            word.text = _bare(word.text)  # a mark that held a turned bracket in its place
            if word.bbox[0] < x1 and x0 < word.bbox[2]:
                word.text = _LOOSE.sub("", word.text) or word.text  # the box's bracket, read with the word beside it
    line.words[:] = kept
    line.confidences[:] = [word.confidence for word in kept]
    line.text = " ".join(word.text for word in kept)
    return 1
