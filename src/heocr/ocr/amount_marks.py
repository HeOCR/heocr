"""Check isolated amounts against the ink even when OCR readers agree.

Only an extra mark counts. A faint or broken mark can vanish from the mask,
so absence of ink never contradicts a reading. Leave the text untouched.
"""

from __future__ import annotations

import re

from heocr.contract import Unread, time_up
from heocr.ocr import minus_side
from heocr.ocr.plusminus import _components, _cross

_AMOUNT = re.compile(r"(?P<lead>[+−-]?) *[0-9]+(?:(?P<separator>[. ])[0-9]{1,2})? *(?P<trail>[+−-]?)")
FLAG = "table_cell_amount_unsure"
PAGE = "ocr_table_amount_marks"


def conflict(image, text: str) -> str | None:
    """Identify a separate sign or a baseline point missing from a single amount."""
    import numpy as np

    match = _AMOUNT.fullmatch(text.strip())
    if not match or (match["lead"] and match["trail"]):
        return None
    count = sum(c.isdigit() for c in text)
    if not 2 <= count <= 8:
        return None
    gray = np.asarray(image.convert("L"))
    if not gray.size:
        return None
    paper, dark = np.percentile(gray, [90, 1])
    if paper - dark < 60:
        return None
    # A light stroke may be much paler than any digit. Keep it for the
    # shape test, but discard specks and rules spanning the crop.
    ink = gray < paper - max(25, 0.15 * (paper - dark))
    height, width = ink.shape
    marks = sorted(((x, y, end, bottom) for y, x, bottom, end, area in _components(ink)
                    if area >= 4 and y > 0 and bottom < height and end - x < 0.9 * width))
    if len(marks) < count + 1:
        return None

    # The cross can be as tall as a digit. Separate it before measuring
    # digit height. Accept a bar only if it stands clear of both edges.
    sign = None
    x, y, end, bottom = marks[0]
    patch = ink[y:bottom, x:end]
    if _cross(patch) == "+":
        sign = "+"
    elif x > 0 and bottom - y <= 0.4 * (end - x) and patch.mean() >= 0.65:
        sign = "-"
    if sign:
        marks.pop(0)
    tallest = max(b - t for _, t, _, b in marks)
    digits = [m for m in marks if m[3] - m[1] >= 0.75 * tallest]
    if tallest < 10 or len(digits) != count:
        return None
    top, base = min(m[1] for m in digits), max(m[3] for m in digits)
    if base - top > 1.25 * tallest or any(r - l > 1.1 * tallest for l, _, r, _ in digits):
        return None
    if any(not 0 <= b[0] - a[2] <= tallest for a, b in zip(digits, digits[1:])):
        return None

    doubts = []
    if (sign and match["separator"] != " " and sign != (match["lead"] or match["trail"]).replace("−", "-")
            and 0.3 * tallest <= end - x <= 1.6 * tallest
            and abs(y + bottom - top - base) <= 0.6 * tallest
            and 0 <= digits[0][0] - end <= 1.3 * tallest and marks[0] == digits[0]):
        doubts.append("sign")
    # Avoid thousands separators and points outside the digit run.
    if match["separator"] != "." and len(marks) == count + 1:
        for l, t, r, b in marks:
            if not (abs(b - base) <= 0.12 * tallest and 0.08 * tallest <= b - t <= 0.32 * tallest
                    and 0.65 <= (r - l) / (b - t) <= 1.5 and ink[t:b, l:r].mean() >= 0.6):
                continue
            if any(digits[k - 1][2] <= l < r <= digits[k][0] for k in range(max(1, count - 2), count)):
                doubts.append("decimal point")
                break
    return " and ".join(doubts) or None


def check(doc, blocks, image, scale, flags, signals):
    """Use cell boxes while they are still in the deskewed scan's coordinates."""
    count = 0
    for block in blocks:
        if block.source != "ocr" or not {"ocr_numeric_grid", "ruled_table"}.intersection(block.flags):
            continue
        for i, row in enumerate(block.cells or ()):
            if time_up(doc):
                break
            for j, cell in enumerate(row):
                if _warn_conflict(doc, block, cell, i, j, image, scale):
                    count += 1
                if doc.options.get("repairs", True) and minus_side.check(doc, block, cell, i, j, image, scale):
                    count += 1
    if count:
        flags.append(PAGE)
        signals[PAGE] = count


def _warn_conflict(doc, block, cell, i, j, image, scale):
    if not cell.bbox or not _AMOUNT.fullmatch(cell.text.strip()) or any(
            f in cell.flags for f in (FLAG, "table_cell_unconfirmed", "table_cell_sign_unconfirmed",
                                      "table_cell_garbled", "redaction_box")):
        return False
    x, y, r, b = (round(v * scale) for v in cell.bbox)
    if not (0 <= x < r <= image.width and 0 <= y < b <= image.height and (r - x) * (b - y) <= 250_000):
        return False
    why = conflict(image.crop((x, y, r, b)), cell.text)
    if why:
        cell.flags.append(FLAG)
        doc.unread.append(Unread(scope="block", reason=FLAG, page=block.page, bbox=cell.bbox.copy(),
                                 detail=f"row {i}, column {j}: check the {why} against the scan"))
        return True
    return False
