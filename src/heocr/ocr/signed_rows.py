"""A separated sign can become a digit even when the readers agree on a decimal."""

from __future__ import annotations

import re

from heocr.contract import Unread, time_up
from heocr.ocr.plusminus import _components, _cross

_FLAG = "table_cell_sign_unconfirmed"
_DECIMAL = re.compile(r"([+−-]?) *[0-9]+\.[0-9]{1,2} *([+−-]{0,2})")


def _printed_sign(crop):
    """Look for a cross or bar alongside one line of digits, allowing a wide gap after the sign."""
    import numpy as np

    gray = np.asarray(crop.convert("L"))
    ink = gray < 160
    height, width = ink.shape
    marks = sorted((x, y, r, b) for y, x, b, r, area in _components(ink)
                   if area >= 8 and 0 < x < r < width and 0 < y < b < height)
    if len(marks) < 3:
        return None
    tall = max(b - y for x, y, r, b in marks)
    if tall < 10:
        return None
    # A point or fleck near the left edge is too small to be a sign.
    marks = [(x, y, r, b) for x, y, r, b in marks if max(r - x, b - y) >= .55 * tall]
    if len(marks) < 3:
        return None
    x, y, r, b = marks[0]
    digits = marks[1:]
    if not .15 * tall <= digits[0][0] - r <= 1.25 * tall or not .6 * tall <= r - x <= 1.5 * tall:
        return None
    if any(not 0 <= right[0] - left[2] <= tall for left, right in zip(digits, digits[1:])):
        return None
    if any(v - t < .7 * tall or u - l > tall or abs(t + v - y - b) > .55 * tall for l, t, u, v in digits):
        return None
    patch = ink[y:b, x:r]
    if b - y <= .35 * (r - x) and patch.mean() >= .65:
        return "-"
    return "+" if _cross(patch) == "+" else None


def check(doc, block, image, scale):
    """Use neighbouring signed decimals only to select rows. The cell's own ink must contradict it."""
    for i, row in enumerate(block.cells or ()):
        if time_up(doc):
            return
        matches = [_DECIMAL.fullmatch(c.text.strip()) for c in row]
        if sum(1 for m in matches if m and (m[1], m[2]) in (("+", ""), ("", "+"))) < 2:
            continue
        for j, (cell, match) in enumerate(zip(row, matches, strict=True)):
            if time_up(doc):
                return
            if not match or not cell.bbox or cell.colspan != 1 or cell.rowspan != 1:
                continue
            if any(f != "crnn_cell_read" for f in cell.flags) or (match[1] and match[2]):
                continue
            # Loss of a vertical stroke alone cannot disprove a plus in the reading.
            if "+" in cell.text:
                continue
            x, y, r, b = (round(v * scale) for v in cell.bbox)
            if not (0 <= x < r <= image.width and 0 <= y < b <= image.height and (r - x) * (b - y) <= 250_000):
                continue
            sign = _printed_sign(image.crop((x, y, r, b)))
            if sign and sign not in (match[1] + match[2]).replace("−", "-"):
                cell.flags.append(_FLAG)
                doc.unread.append(Unread(scope="block", reason=_FLAG, page=block.page, bbox=cell.bbox.copy(),
                                         detail=f"row {i}, column {j}: check the leading sign against the scan"))
