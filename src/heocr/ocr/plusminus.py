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
import unicodedata

_SIGNED = re.compile(r"^(?P<lead>[+\-−]?)\s*(?P<figure>\d[\d.,:/]*)\s*(?P<trail>[+\-−]?)$")
_AMOUNT = r"(?P<prefix>[₪$€£]?)(?P<digits>\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d{1,3}(?:\.\d{3})+(?:,\d+)?|\d+(?:[.,]\d+)?)(?P<suffix>[%‰₪$€£]|°[CF]?)?"
_VALUE = re.compile(rf"(?P<lead>[+\-−]?){_AMOUNT}(?P<trail>[+\-−]?)")
_POSTFIX = re.compile(
    rf"(?<![^\s(\[]) (?<!\S[(\[]) {_AMOUNT}(?P<sign>[+\-−])"
    r"(?=$|[\s)\],.;:!?])(?![.,:/]\d|[ \t]+[\dA-Za-z])",
    re.VERBOSE,
)
_DECIMAL = re.compile(r"\d+[.,]\d{1,2}$")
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


def number_value(text: str) -> dict[str, str] | None:
    """A single number, separating its sign and printed unit from its magnitude."""
    m = _VALUE.fullmatch(text.strip())
    if m is None or (m["lead"] and m["trail"]) or (m["prefix"] and m["suffix"]):
        return None
    return {"sign": (m["lead"] or m["trail"]).replace("−", "-"),
            "digits": m["digits"], "unit": m["prefix"] or m["suffix"] or ""}


def with_sign(text: str, sign: str) -> str:
    """Keep the magnitude and unit and write the sign before them in logical order."""
    if number_value(text) is None:
        return text
    return sign + text.strip().strip("+−-")


def logical_order(text: str, rtl: bool) -> str:
    """Move a sign that OCR emitted after an isolated number in an RTL line."""
    if not rtl:
        return text
    def reorder(match: re.Match) -> str:
        raw = match[0]
        value = number_value(raw)
        if value is None or not (value["unit"] or _DECIMAL.search(value["digits"])):
            return raw
        strong = next((ch for ch in reversed(text[:match.start()]) if unicodedata.bidirectional(ch) in ("L", "R", "AL")), "")
        if strong and unicodedata.bidirectional(strong) == "L":
            return raw  # after a Latin word the number runs left to right with it (bidi W7): the sign stands where it was printed
        return match["sign"] + raw[:-1]

    return _POSTFIX.sub(reorder, text)


def checked_reading(text: str, other: str) -> str:
    """Keep a witnessed sign when another reading agrees on the unsigned value."""
    original, reread = number_value(text), number_value(other)
    if original and reread and original["sign"] and not reread["sign"]:
        printed = text.strip()
        trailing = printed[-1] in "+-−"
        # A trailing sign on a bare integer can be punctuation. A reader
        # that drops it may have corrected the reading.
        if trailing and not (original["unit"] or _DECIMAL.search(original["digits"])):
            return other
        if (original["digits"], original["unit"]) == (reread["digits"], reread["unit"]):
            return with_sign(other, printed[-1] if trailing else printed[0])
        return text  # a reading of different digits cannot verify or remove a sign
    return other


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
        return "+" if column.mean() > 0.8 and not _bar_below(ink[y0:y1, x0:x1]) else None
    return None


def _bar_below(mark) -> bool:
    """Whether a cross stands on a bar: "±", with ink from side to side at its foot."""
    foot = mark[-max(1, round(mark.shape[0] / 5)):]
    return bool(foot.any(axis=0).mean() > 0.8)


def leading_sign(image) -> tuple[str, int, bool] | None:
    """``(sign, end, apart)`` of a one-line crop that begins with a plus, a minus or a "±" close to a digit: the sign, the
    column where its ink ends, and whether a space follows it. None where the first mark has another shape, stands far from the next one or touches the
    edge, and where a second sign follows it."""
    import numpy as np

    gray = np.asarray(image.convert("L"), dtype=np.float32)
    if gray.size == 0:
        return None
    paper, darkest = np.percentile(gray, 90), np.percentile(gray, 1)
    if paper - darkest < 40:
        return None
    ink = gray < paper - 0.45 * (paper - darkest)
    marks = sorted((c for c in _components(ink) if c[4] >= MIN_INK), key=lambda c: c[1])
    if len(marks) < 2:
        return None
    y0, x0, y1, x1, _ = marks[0]
    rest = marks[1:]
    while rest and rest[0][1] < x1 and rest[0][3] <= x1 + 2:  # the bar of a "±" can stand apart from its cross
        y0, y1, x1 = min(y0, rest[0][0]), max(y1, rest[0][2]), max(x1, rest[0][3])
        rest = rest[1:]
    if not rest or x0 == 0 or y0 == 0 or y1 == ink.shape[0]:
        return None
    top, left, bottom, _, _ = rest[0]
    digit, tall, wide = bottom - top, y1 - y0, x1 - x0
    if digit < 8 or not 0.2 * digit <= wide <= 1.1 * digit or tall > digit or abs((y0 + y1) / 2 - (top + bottom) / 2) > 0.25 * digit:
        return None  # a star stands higher
    following = ink[top:bottom, left:rest[0][3]]
    if digit < 0.6 * max(c[2] - c[0] for c in rest) or _cross(following) is not None:  # another sign, and no digit
        return None
    mark, gap = ink[y0:y1, x0:x1], left - x1
    if tall <= 0.5 * wide:
        return ("-", x1, False) if mark.mean() > 0.8 and 0 <= gap <= 0.35 * digit else None
    sign = _cross(mark) if 0 <= gap <= 0.8 * digit else None
    return (sign, x1, gap > 0.4 * digit) if sign else None


def _cross(mark) -> str | None:
    """"+" or "±" where the ink of one mark is a cross, alone or on a bar. The "4" and the star are none: a "4" has strokes at
    its corners, and a star has two wide places with its narrower middle between them."""
    tall, wide = mark.shape
    if not 0.7 * wide <= tall <= 1.5 * wide:
        return None
    barred = _bar_below(mark)
    band, middle = max(1, wide // 8), wide // 2
    if mark[:, max(0, middle - band): middle + band + 1].any(axis=1).mean() < (0.6 if barred else 0.9):
        return None
    rows = mark.mean(axis=1)
    arm = int(rows[: round(0.75 * tall)].argmax())
    if rows[arm] < 0.8 or not 0.25 * tall <= arm <= 0.7 * tall:
        return None
    broad = [y for y, share in enumerate(rows) if share > 0.65]
    if not barred and broad[-1] - broad[0] + 1 != len(broad):
        return None
    side, clear = max(1, round(0.3 * wide)), max(1, round(0.2 * tall))
    corners = [mark[:clear, :side], mark[:clear, -side:]]
    if not barred:
        corners += [mark[-clear:, :side], mark[-clear:, -side:]]
    if any(corner.mean() > 0.1 for corner in corners):
        return None
    return "±" if barred else "+"
