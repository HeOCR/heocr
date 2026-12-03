"""Restore list markers from compact ink shapes at the right edge of a line."""

from __future__ import annotations

import re

_HEBREW = re.compile(r"[א-ת]")
_DIRECTION = "\u200e\u200f"
_MARKERS = "■●•₪@"
_MISREAD = re.compile(r"[&@₪]{1,3}\Z")


def _mask(gray, box):
    x0, y0, x1, y1 = map(round, box)
    if min(x1 - x0, y1 - y0) < 4:
        return None
    if not 0 <= x0 < x1 <= gray.width or not 0 <= y0 < y1 <= gray.height:
        return None
    rim = gray.crop((max(0, x0 - 2), max(0, y0 - 2), min(gray.width, x1 + 2), min(gray.height, y1 + 2)))
    paper = rim.getextrema()[1]
    crop = gray.crop((x0, y0, x1, y1))
    ink = crop.getextrema()[0]
    if paper - ink < 55:
        return None
    cut = ink + (paper - ink) * .5
    return crop.point(lambda value: 255 if value < cut else 0)


def _solid(mask) -> bool:
    """Is the ink a filled disc or square rather than an outlined glyph?"""
    from PIL import Image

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


def _filled_mark(gray, box) -> bool:
    return (mask := _mask(gray, box)) is not None and _solid(mask)


def _wider_box(box, following, gray):
    """The original page can show ink clipped by a single-line OCR crop."""
    x0, y0, x1, y1 = box
    height = min(y1 - y0, following[3] - following[1])
    # OCR word boxes can overlap when the crop has been padded or bent.
    # Keep the expansion on the marker side of the two word centres.
    middle = (x0 + x1 + following[0] + following[2]) / 4
    return (max(middle, x0 - .42 * height, 0), max(y0 - .2 * height, 0),
            min(x1 + .75 * height, gray.width), min(y1 + .2 * height, gray.height))


def _nearby_mark(gray, box, following):
    """Find a solid component if the word box covers neighbouring strokes."""
    import numpy as np

    from heocr.ocr.signs import _parts

    area = _wider_box(box, following, gray)
    mask = _mask(gray, area)
    if mask is None or mask.width * mask.height > 4096:
        return False
    if _solid(mask):
        return True
    x, y = map(round, area[:2])
    height = min(box[3] - box[1], following[3] - following[1])
    for points in _parts(np.asarray(mask)):
        ys, xs = zip(*points)
        l, r, t, b = min(xs), max(xs) + 1, min(ys), max(ys) + 1
        if (min(r - l, b - t) >= .5 * height and max(r - l, b - t) <= 1.45 * height
                and min(x + r, box[2]) - max(x + l, box[0]) >= (r - l) * .35
                and min(y + b, box[3]) - max(y + t, box[1]) >= (b - t) * .65
                and _solid(mask.crop((l, t, r, b)))):
            return True
    return False


def restore(image, lines, *, original_page=False) -> None:
    """Normalize printed square and disc list markers to a single bullet."""
    candidates = [line for line in lines if line.words and any(c in line.text for c in _MARKERS)
                  and line.text == " ".join(w.text for w in line.words)]
    if not candidates:
        return
    gray = image if image.mode == "L" else image.convert("L")
    for line in candidates:
        words = sorted(line.words, key=lambda word: word.bbox[0] + word.bbox[2], reverse=True)
        neighbors = words
        if len(words) == 1 and original_page:
            x0, y0, x1, y1 = words[0].bbox
            h = y1 - y0
            aligned = [word for other in lines if other is not line for word in other.words
                       if min(y1, word.bbox[3]) - max(y0, word.bbox[1]) >= .45 * h]
            nearby = [word for word in aligned if x0 - 2.8 * h <= word.bbox[2] <= x1]
            amount_on_right = any(x1 <= word.bbox[0] <= x1 + 2 * h and any(c.isdigit() for c in word.text)
                                  for word in aligned)
            if nearby and not amount_on_right:
                neighbors = [*words, max(nearby, key=lambda word: word.bbox[2])]
        for i, (word, following) in enumerate(zip(neighbors, neighbors[1:])):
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
                          or (original_page and _nearby_mark(gray, word.bbox, following.bbox)))):
                continue
            word.text = word.text.replace(mark, "•")
            line.marks_turned[mark, "•"] += 1
        line.text = " ".join(w.text for w in line.words)
