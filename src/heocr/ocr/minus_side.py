"""Locate the one minus next to an isolated scanned amount, before bidi repair."""

from __future__ import annotations

import re

from heocr.ocr.plusminus import _components

_SIGNED = re.compile(r"(?P<left>[-−–—] *)?"
                     r"(?P<number>(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)(?:[.][0-9]+)?(?: *%)?)"
                     r"(?P<right> *[-−–—])?")
FLAG = "table_cell_sign_unconfirmed"


def printed(image, match):
    """Require one separate mid-height bar and a single run of intact digits."""
    import numpy as np

    number = match["number"].strip()
    if "%" in number or re.fullmatch(r"(?:19|20)[0-9]{2}", number):
        return None  # a percent has its own strokes, a year may end a range
    gray = np.asarray(image.convert("L"))
    paper, dark = np.percentile(gray, [90, 1])
    if paper - dark < 55:
        return None
    ink = gray < paper - 0.42 * (paper - dark)
    height, width = ink.shape
    marks = []
    for y, x, b, r, area in _components(ink):
        if area < 4:
            continue
        if not x or r == width:
            if y and b < height and b - y <= r - x < width / 2:
                return None  # another sign may be clipped by the cell boundary
        elif y and b < height:
            marks.append((x, y, r, b))
    marks.sort()
    if not marks:
        return None
    h = max(b - y for x, y, r, b in marks)
    digits = [m for m in marks if m[3] - m[1] >= 0.75 * h]
    if h < 9 or len(digits) != sum(c.isdigit() for c in number):
        return None
    top, base = min(m[1] for m in digits), max(m[3] for m in digits)
    if base - top > 1.25 * h or any(r - x > h for x, y, r, b in digits):
        return None
    if any(not 0 <= q[0] - p[2] <= h for p, q in zip(digits, digits[1:])):
        return None
    left, right = digits[0][0], digits[-1][2]
    outside = [m for m in marks if m[0] < left or m[2] > right]
    if len(outside) != 1:
        return None
    x, y, r, b = outside[0]
    # A range can have one bar *between* digits even when OCR lost it.
    if any(left <= u < v <= right and v - u >= 0.25 * h and d - t <= 0.52 * (v - u)
           and abs(t + d - top - base) <= 0.45 * h for u, t, v, d in marks):
        return None
    if not (0.25 * h <= r - x <= 1.65 * h and b - y <= 0.52 * (r - x)
            and abs(y + b - top - base) <= 0.45 * h and ink[y:b, x:r].mean() >= 0.65
            and 0 <= max(left - r, x - right) <= 0.8 * h):
        return None
    sign = (match["left"] or match["right"]).strip()
    gap = " " * (len(match[0]) - len(number) - 1)
    return sign + gap + number if r <= left else number + gap + sign


def check(doc, block, cell, i, j, image, scale) -> bool:
    """Remember ink evidence only for the reading that produced this crop."""
    from heocr.contract import Unread

    if not cell.bbox or "redaction_box" in cell.flags or "table_cell_garbled" in cell.flags:
        return False
    text = cell.text.strip()
    match = _SIGNED.fullmatch(text)
    if not match or bool(match["left"]) == bool(match["right"]):
        return False
    x, y, r, b = (round(v * scale) for v in cell.bbox)
    target = None
    if (not cell.number_boxes and 0 <= x < r <= image.width and 0 <= y < b <= image.height
            and (r - x) * (b - y) <= 250_000):
        target = printed(image.crop((x, y, r, b)), match)
    if target is not None:
        cell._scan_minus = (cell.text, cell.text.replace(text, target, 1))
        return False
    if FLAG in cell.flags or "table_cell_amount_unsure" in cell.flags:
        return False
    cell.flags.append(FLAG)
    doc.unread.append(Unread(scope="block", reason=FLAG, page=block.page, bbox=cell.bbox.copy(),
                             detail=f"row {i}, column {j}: check the side of the minus against the scan"))
    return True
