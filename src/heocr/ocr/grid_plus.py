"""Check a minus on a whole amount between the side rules of a scanned grid."""
from __future__ import annotations

import re
from collections import Counter

from heocr import repairs
from heocr.contract import time_up
from heocr.ocr.plusminus import _components, _cross

_NEGATIVE = re.compile(r"[0-9]{1,3}(?:,[0-9]{3}){1,2} *[-−]")


def _printed_plus(crop, digits):
    """Require two side rules, a free-standing cross and exactly the printed run of digits."""
    import numpy as np

    gray = np.asarray(crop.convert("L"))
    paper, dark = np.percentile(gray, [90, 1])
    if paper - dark < 80:
        return False
    ink = gray < (paper + dark) / 2
    # The grid box can extend into an adjacent cell. Ignore everything beyond the rules.
    rules = list(re.finditer(b"\x01+", (ink.mean(axis=0) >= .85).tobytes()))
    if len(rules) != 2:
        return False
    # Omit the one-pixel fringe of a sloping rule, keeping clear paper on both sides.
    inside = ink[:, rules[0].end() + 1:rules[1].start() - 1]
    if inside.shape[1] < 2:
        return False
    marks = sorted((x, y, r, b) for y, x, b, r, area in _components(inside) if area >= 4)
    if len(marks) != len(digits) + 1:
        return False
    x, y, r, b = marks[0]
    if x < 2 or y < 2 or b > len(ink) - 2 or r + 2 > marks[1][0] or _cross(inside[y:b, x:r]) != "+":
        return False
    # Refuse a high footnote, a separate bar (±), a second sign or an extra digit.
    figures = [m for m, char in zip(marks[1:], digits) if char.isdigit()]
    top, base = min(m[1] for m in figures), max(m[3] for m in figures)
    height = base - top
    if (height < 12 or not .55 * height <= r - x <= 1.5 * height or
            abs(y + b - top - base) > .5 * height or marks[1][0] - r > 1.5 * height):
        return False
    for char, (left, t, right, bottom) in zip(digits, marks[1:]):
        if not 0 <= left - r <= 1.5 * height or right - left > height:
            return False
        if char == ",":
            if t < top + .6 * height or bottom - t > .55 * height:
                return False
        elif bottom - t < .75 * height or _cross(inside[t:bottom, left:right]):
            return False
        r = right
    return r + 2 <= inside.shape[1]


def review(doc, blocks, image, scale):
    """In a dense scan the line reader can leave a minus after the digits for a printed plus."""
    if not doc.options.get("repairs", True):
        return
    for block in blocks:
        if block.source != "ocr" or "ocr_numeric_grid" not in block.flags:
            continue
        edits = Counter()
        for row in block.cells or ():
            if time_up(doc):
                break
            for cell in row:
                if (not cell.bbox or cell.flags != ["crnn_cell_read"] or cell.readings or cell.number_boxes
                        or not _NEGATIVE.fullmatch(cell.text)):
                    continue
                x, y, r, b = (round(v * scale) for v in cell.bbox)
                if not (0 <= x < r <= image.width and 0 <= y < b <= image.height and (r - x) * (b - y) <= 250_000):
                    continue
                if _printed_plus(image.crop((x, y, r, b)), cell.text[:-1].rstrip()):
                    edits[cell.text[-1], "+"] += 1
                    cell.text = cell.text[:-1] + "+"
                    cell.flags.append("table_cell_sign_checked")
        if edits:
            block.repairs.extend(repairs.record(repairs.OCR_GRID_PLUS, edits))
