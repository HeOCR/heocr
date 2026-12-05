"""The plus or minus before or after a figure, told by its ink, for a table cell whose readings disagree on it.

A cell of a ruled table on a scan is read by Tesseract, by the line reader of scans and by the number model. On a faint
or soft scan they can disagree on the sign of a figure: in an eye prescription the line reader read every "+2.25" as
"-2.25", and Tesseract saw no sign at all in one of them. The sign decides the meaning, so it is not left to whichever
reading wins the cell. The mark itself is looked at:

- the figure's digits are the marks of about the same height that stand in one row;
- the sign is a smaller mark beside them, at their middle, no farther than a digit's height away, and the only such mark
  on its side (a run of dashes or dots is a leader, not a sign);
- a minus is a bar, at most half as tall as it is wide; a plus is about as tall as wide, with ink across its middle
  column from top to bottom.

Anything else (no such mark, two candidates, a mark of another shape) is no answer, and the cell is named in the record
with its readings. Marks touching the edge of the crop are its rulings, not text.
"""

from __future__ import annotations

import re

_SIGNED = re.compile(r"^(?P<lead>[+\-−]?)\s*(?P<figure>\d[\d.,:/]*)\s*(?P<trail>[+\-−]?)$")
MIN_INK = 4  # pixels: smaller marks are dust


def figure_sign(text: str) -> tuple[str, str, str] | None:
    """``(sign, figure, side)`` of a cell that holds one figure with or without a sign; ``side`` is "lead", "trail" or "".

    None for a cell holding anything else (words, two figures), where no sign is checked."""
    match = _SIGNED.match(text.strip())
    if match is None:
        return None
    lead, trail = match["lead"].replace("−", "-"), match["trail"].replace("−", "-")
    if lead and trail:
        return None
    return (lead or trail), match["figure"], ("lead" if lead else "trail" if trail else "")


def with_sign(text: str, sign: str, side: str) -> str:
    """The cell's figure with ``sign`` on ``side`` ("lead" when the text had none and no reading says otherwise)."""
    parsed = figure_sign(text)
    if parsed is None:
        return text
    _, figure, own = parsed
    side = own or side or "lead"
    return figure + sign if side == "trail" else sign + figure


def _components(mask):
    from heocr.ocr.pieces import _components as runs

    for rows, first, last in runs(mask):
        yield int(rows.min()), int(first.min()), int(rows.max()) + 1, int(last.max()) + 1, int((last - first + 1).sum())


def sign_shape(image) -> str | None:
    """"+", "-" or None: the shape of the mark before or after the one figure in a one-line crop of a cell."""
    import numpy as np

    gray = np.asarray(image.convert("L"), dtype=np.float32)
    if gray.size == 0:
        return None
    paper, darkest = np.percentile(gray, 90), np.percentile(gray, 1)
    if paper - darkest < 40:
        return None
    ink = gray < paper - 0.45 * (paper - darkest)
    height, width = ink.shape
    marks = [c for c in _components(ink) if c[4] >= MIN_INK and c[0] > 0 and c[1] > 0 and c[2] < height and c[3] < width]
    if marks:  # a ruling inside the crop is far taller, or far wider, than any letter
        tallest = max(c[2] - c[0] for c in marks)  # dots and dashes of a leader don't set the letters' height
        usual = float(np.median([c[2] - c[0] for c in marks if c[2] - c[0] >= 0.25 * tallest]))
        marks = [c for c in marks if c[2] - c[0] <= 1.6 * usual and c[3] - c[1] <= 3 * usual]
    if len(marks) < 2:
        return None
    tallest = max(c[2] - c[0] for c in marks)
    digit = float(np.median([c[2] - c[0] for c in marks if c[2] - c[0] >= 0.5 * tallest]))
    digits = [c for c in marks if c[2] - c[0] >= 0.85 * digit]
    top, bottom = min(c[0] for c in digits), max(c[2] for c in digits)
    left, right = min(c[1] for c in digits), max(c[3] for c in digits)
    middle = (top + bottom) / 2
    near, beside = [], {"lead": 0, "trail": 0}
    for y0, x0, y1, x1, _ in marks:
        tall, wide = y1 - y0, x1 - x0
        if tall >= 0.8 * digit or wide < 0.25 * digit or wide > 1.2 * digit or abs((y0 + y1) / 2 - middle) > 0.3 * digit:
            continue
        if x1 <= left + 1:
            gap, side = left - x1, "lead"
        elif x0 >= right - 1:
            gap, side = x0 - right, "trail"
        else:
            continue
        beside[side] += 1
        if gap <= 1.2 * digit:
            near.append((y0, x0, y1, x1, side))
    if len(near) != 1 or beside[near[0][4]] > 1:  # a sign stands alone; a run of dashes is a leader
        return None
    y0, x0, y1, x1, _ = near[0]
    tall, wide = y1 - y0, x1 - x0
    if tall <= 0.5 * wide:
        return "-"
    if 0.7 * wide <= tall <= 1.4 * wide:
        band = max(1, wide // 8)
        column = ink[y0:y1, x0 + wide // 2 - band: x0 + wide // 2 + band + 1].any(axis=1)
        return "+" if column.mean() > 0.8 else None
    return None
