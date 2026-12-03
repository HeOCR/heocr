"""Restore list markers from compact ink shapes at the right edge of a line."""

from __future__ import annotations

import re

_HEBREW = re.compile(r"[א-ת]")
_DIRECTION = "\u200e\u200f"
_MARKERS = "■●•₪@"


def _filled_mark(gray, box) -> bool:
    """Is the word box a filled disc or square rather than an outlined glyph?"""
    from PIL import Image

    x0, y0, x1, y1 = map(round, box)
    w, h = x1 - x0, y1 - y0
    if not 4 <= min(w, h) or max(w, h) > 1.32 * min(w, h):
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


def restore(image, lines) -> None:
    """Normalize printed square and disc list markers to a single bullet."""
    candidates = [line for line in lines if len(line.words) >= 2 and any(c in line.text for c in _MARKERS)
                  and line.text == " ".join(w.text for w in line.words)]
    if not candidates:
        return
    gray = image if image.mode == "L" else image.convert("L")
    for line in candidates:
        words = sorted(line.words, key=lambda word: word.bbox[2], reverse=True)
        first, following = words[:2]
        mark = first.text.strip(_DIRECTION)
        if (len(mark) != 1 or mark not in _MARKERS or mark == "•"
                or first.bbox[0] <= following.bbox[2] or not _HEBREW.search(following.text)
                or any(c.isdigit() for c in following.text)):
            continue
        if mark in "₪@" and not _filled_mark(gray, first.bbox):
            continue
        first.text = first.text.replace(mark, "•")
        if line.words[0] is not first:
            line.words[:] = [first, *(word for word in line.words if word is not first)]
            line.confidences[:] = [w.confidence for w in line.words]
        line.text = " ".join(w.text for w in line.words)
        line.marks_turned[mark, "•"] += 1
