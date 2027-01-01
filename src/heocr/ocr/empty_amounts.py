"""Locate unread print in empty positions of a reconstructed number sheet."""

from __future__ import annotations

import re
from collections import Counter

from heocr.contract import Unread, time_up

_NUMBER = re.compile(r"[+−-]?[0-9]+(?:[,.][0-9]+)*%?")
_PAGE = "ocr_grid_unread_ink"


def _runs(active):
    """Half-open runs of occupied rows or columns."""
    import numpy as np

    return np.flatnonzero(np.diff(np.r_[False, active, False])).reshape(-1, 2).tolist()


def _strokes(ink):
    """Require distinct character-sized strokes well inside the cell."""
    h, w = ink.shape
    mask = ink.copy()
    mask[:, ink.mean(axis=0) > .85] = False
    mask[ink.mean(axis=1) > .90, :] = False
    y, x = max(1, h // 6), max(1, w // 25)
    interior = mask[y:-y, x:-x]
    count = 0
    for left, right in _runs(interior.any(axis=0)):
        rows, _ = interior[:, left:right].nonzero()
        height = int(rows.max() - rows.min()) + 1
        centre = (rows.max() + rows.min()) / 2 + y
        if (max(5, .22 * h) <= height <= .81 * h and .28 * h <= centre <= .75 * h
                and .18 * height <= right - left <= 2 * height and len(rows) >= 8):
            count += 1
            if count == 2:
                return True
    return False


def printed(crop):
    """Require a single, centred band after suppressing rules, dirt and edge fragments."""
    import numpy as np

    w, h = crop.size
    if min(h, w) < 4 or w >= 8 * h:
        return False
    gray = np.asarray(crop.convert("L"))
    ink = gray < min(190, float(np.percentile(gray, 80)) - 45)
    if not _strokes(ink):
        return False
    # Use a stronger rule mask to measure the band's clearance. A narrow
    # interrupted divider should neither widen the band nor count as a digit.
    rows = ink.mean(axis=1)
    ink[:, ink.mean(axis=0) > .75] = False
    ink[rows > .82, :] = False
    edge = max(1, round(h * .035))
    ink[:edge] = ink[-edge:] = False
    ink[:, :edge] = ink[:, -edge:] = False
    bands = []
    for top, bottom in _runs(ink.sum(axis=1) >= max(2, min(4, round(h * .07)))):
        if bands and top - bands[-1][1] <= max(1, h * .04):
            bands[-1][1] = bottom
        else:
            bands.append([top, bottom])
    bands = [(a, b) for a, b in bands if b - a >= max(4, .13 * h)]
    if len(bands) != 1:
        return False
    top, bottom = bands[0]
    height = bottom - top
    if not (.19 <= height / h <= .78 and min(top, h - bottom) >= .09 * h
            and .33 <= (top + bottom) / 2 / h <= .67):
        return False
    band = ink[top:bottom]
    letters = [(a, b) for a, b in _runs(band.any(axis=0))
               if b - a >= max(2, .12 * height) and band[:, a:b].any(axis=1).sum() >= max(4, .52 * height)]
    if len(letters) < 2:
        return False
    left, right = letters[0][0], letters[-1][1]
    return bool(.63 <= (right - left) / height <= 6.5 and .24 <= (left + right) / 2 / w <= .80
                and min(left, w - right) >= max(4, .12 * h) and band[:, left:right].mean() >= .16)


def check(doc, blocks, image, scale, flags, signals):
    """Check only empty positions with numeric neighbours in both directions."""
    count = 0
    for block in blocks:
        if block.source != "ocr" or "ocr_numeric_grid" not in block.flags or not block.cells:
            continue
        grid = block.cells
        numbers = [{k for k, cell in enumerate(row) if _NUMBER.fullmatch(cell.text.strip())} for row in grid]
        numeric = Counter((len(row), k) for row, cols in zip(grid, numbers) for k in cols)
        used = Counter((len(row), k) for row in grid for k, cell in enumerate(row) if cell.text.strip())
        for i, row in enumerate(grid):
            if time_up(doc):
                break
            if len(numbers[i]) < 2:
                continue
            for k, cell in enumerate(row):
                if (cell.text.strip() or not cell.bbox or cell.colspan != 1 or cell.rowspan != 1
                        or {"ocr_empty_with_ink", "table_cell_garbled", "redaction_box"}.intersection(cell.flags)):
                    continue
                column = len(row), k
                if numeric[column] < max(3, .65 * used[column]):
                    continue
                if sum(k in numbers[j] for j in range(max(0, i - 2), min(i + 3, len(grid))) if len(grid[j]) == len(row)) < 2:
                    continue
                x, y, r, b = (round(v * scale) for v in cell.bbox)
                if not (0 <= x < r <= image.width and 0 <= y < b <= image.height and (r - x) * (b - y) <= 250_000):
                    continue
                if printed(image.crop((x, y, r, b))):
                    cell.flags.append("ocr_empty_with_ink")
                    doc.unread.append(Unread(scope="block", reason="table_cell_ink_unread", page=block.page,
                                             bbox=list(cell.bbox), detail="something is printed here"))
                    count += 1
    if count:
        flags.append(_PAGE)
        signals[_PAGE] = count
