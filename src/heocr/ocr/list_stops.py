"""Closing stops on the separate number pieces of a printed list."""

from __future__ import annotations

import re
from dataclasses import replace

from heocr.ocr.strokes import low_dot_at_left

_ITEM = re.compile(r"(?:([1-9][0-9]{0,2})\.|\.([1-9][0-9]{0,2})) +[א-ת]{2}[^ ]* +[א-ת]")


def _close(row, line, n, image):
    label = row[0]
    if len(row) < 2 or label.text != f".{n}" or len(label.words) != 1 or label.words[0].text != label.text:
        return
    x0, y0, x1, y1 = label.bbox
    left, top, right, bottom = row[1].bbox
    height = y1 - y0
    if not (left < x0 and -0.3 * height <= x0 - right <= 1.5 * height
            and min(bottom, y1) - max(top, y0) >= 0.5 * height):
        return
    if height < 10 or x1 - x0 < 4 or not low_dot_at_left(image.crop(tuple(round(v) for v in label.bbox))):
        return
    marker = label.text[1:] + "."
    line.text = marker + line.text[len(marker):]
    line.words[0] = replace(label.words[0], text=marker)


def close_stops(group, joined, image) -> None:
    """A low dot on the left could also be a leading decimal. Require a sequence from '1.',
    Hebrew prose beside the numbers, and the hanging indent of a wrapped item above the label.
    Only change interior labels. A decimal after the list could look like the next item.
    """
    last = prev_i = 0
    prev_x = prev_y = 0.0
    pending = None
    for i, ((row, _), line) in enumerate(zip(group, joined, strict=True)):
        item = _ITEM.match(line.text)
        if not item:
            continue
        n = int(item[1] or item[2])
        _, y, x, bottom = row[0].bbox
        height = bottom - y
        if last and n == last + 1 and 0 < y - prev_y <= 12 * height and abs(prev_x - x) <= height:
            if pending:
                _close(*pending, image)
            # The previous item continues under its text, leaving the marker's column empty.
            prev = joined[i - 1]
            wrapped = (i > prev_i + 1 and 0.6 * height < x - prev.bbox[2] < 3 * height
                       and re.match(r"[א-ת]", prev.text))
            pending = (row, line, n) if wrapped else None
        else:
            pending = None
            if item[1] != "1":
                last = 0
                continue
        last, prev_x, prev_y, prev_i = n, x, y, i
