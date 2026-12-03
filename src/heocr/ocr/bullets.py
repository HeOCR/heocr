"""Restore list markers from compact ink shapes at the right edge of a line."""

from __future__ import annotations

import re

_HEBREW = re.compile(r"[א-ת]")
_DIRECTION = "\u200e\u200f"
_MARKERS = "■●•₪@"
_MISREAD = re.compile(r"[&@₪]{1,3}\Z")


def _filled_mark(gray, box) -> bool:
    """Is the word box a filled disc or square rather than an outlined glyph?"""
    from PIL import Image

    x0, y0, x1, y1 = map(round, box)
    if min(x1 - x0, y1 - y0) < 4:
        return False
    if not 0 <= x0 < x1 <= gray.width or not 0 <= y0 < y1 <= gray.height:
        return False
    rim = gray.crop((max(0, x0 - 2), max(0, y0 - 2), min(gray.width, x1 + 2), min(gray.height, y1 + 2)))
    paper = rim.getextrema()[1]
    crop = gray.crop((x0, y0, x1, y1))
    ink = crop.getextrema()[0]
    if paper - ink < 55:
        return False
    cut = ink + (paper - ink) * .5
    mask = crop.point(lambda value: 255 if value < cut else 0)
    if not (bounds := mask.getbbox()):
        return False
    mask = mask.crop(bounds)
    w, h = mask.size
    if min(w, h) < 4 or max(w, h) > 1.38 * min(w, h):
        return False
    if sum(mask.histogram()[1:]) < .62 * w * h:
        return False
    # A solid mark has ink through its centre and contiguous strokes from
    # left to right and top to bottom. The real @ and ₪ have interior gaps.
    pixels = mask.resize((12, 12), Image.Resampling.BOX).tobytes()
    if min(pixels[y * 12 + x] for x in range(4, 8) for y in range(4, 8)) < 190:
        return False

    def contiguous(stroke):
        marked = [i for i, value in enumerate(stroke) if value > 143]
        return not marked or (len(marked) == marked[-1] - marked[0] + 1
                              and abs(marked[0] + marked[-1] - 11) <= 3)

    return (all(contiguous(pixels[y * 12:(y + 1) * 12]) for y in range(2, 10))
            and all(contiguous(pixels[x::12]) for x in range(2, 10)))


def _wider_box(box, following, gray):
    """The original page can show ink clipped by a single-line OCR crop."""
    x0, y0, x1, y1 = box
    height = min(y1 - y0, following[3] - following[1])
    # OCR word boxes can overlap when the crop has been padded or bent.
    # Keep the expansion on the marker side of the two word centres.
    middle = (x0 + x1 + following[0] + following[2]) / 4
    return (max(middle, x0 - .42 * height, 0), max(y0 - .2 * height, 0),
            min(x1 + .75 * height, gray.width), min(y1 + .2 * height, gray.height))


def restore(image, lines, *, original_page=False) -> None:
    """Normalize printed square and disc list markers to a single bullet."""
    candidates = [line for line in lines if len(line.words) >= 2 and any(c in line.text for c in _MARKERS)
                  and line.text == " ".join(w.text for w in line.words)]
    if not candidates:
        return
    gray = image if image.mode == "L" else image.convert("L")
    for line in candidates:
        words = sorted(line.words, key=lambda word: word.bbox[0] + word.bbox[2], reverse=True)
        for i, (word, following) in enumerate(zip(words, words[1:])):
            mark = word.text.strip(_DIRECTION)
            neighbors = words[max(0, i - 1):i] + [following]
            if not _HEBREW.search(following.text) or any(c.isdigit() for neighbor in neighbors for c in neighbor.text):
                continue
            separated = word.bbox[0] > following.bbox[2]
            if mark in ("■", "●"):
                if not separated:
                    continue
            elif (not _MISREAD.fullmatch(mark) or not any(c in mark for c in "₪@")
                  or not ((separated and _filled_mark(gray, word.bbox))
                          or (original_page and _filled_mark(gray, _wider_box(word.bbox, following.bbox, gray))))):
                continue
            word.text = word.text.replace(mark, "•")
            line.marks_turned[mark, "•"] += 1
        line.text = " ".join(w.text for w in line.words)
