"""The row at the foot of a printed page, with its title or date and the page number, is read after all that stands above it.

On a page of two columns that row runs under both: its title lies under one column and its number under the other. An order made
from what follows what takes the title for the end of the first column and reads it before the second.
"""

from __future__ import annotations

import re
from statistics import median

_NUMBER = re.compile(r"[-\u2013\u2014(\[]? ?[0-9]{1,6} ?[-\u2013\u2014)\]]?")
APART = 2.0  # line heights between the page number and the text beside it
CLEAR = 1.0  # line heights of white between the row and everything above it
MOST_BESIDE = 3  # pieces of the row beside the number
FEWEST_ABOVE = 5  # lines
MOST_BELOW = 20  # letters and digits under the row, such as a printer's sign


def _worded(text: str) -> bool:
    return sum(c.isalpha() for c in text) >= 5


def last(items) -> tuple[list[int], list[int]] | None:
    """The new order of ``items`` and the items of the row that moved. Each item is ``(box, text, lines)`` on a level page, in
    reading order, with no lines for a table. None where there is no such row or it is in its place."""
    heights = [(box[3] - box[1]) / lines for box, _, lines in items if lines]
    height = median(heights) if heights else 0
    if height <= 0:
        return None
    for n, (_, text, lines) in enumerate(items):
        if lines == 1 and _NUMBER.fullmatch(text.strip()) and (found := _row(items, n, height)):
            row, above = found
            after = max(above)
            if after < min(row):
                return None
            kept = [i for i in range(len(items)) if i not in row]
            place = kept.index(after) + 1
            return kept[:place] + row + kept[place:], row
    return None


def _row(items, n: int, height: float) -> tuple[list[int], list[int]] | None:
    """The items of the row that ends the page with the number ``n`` and those above it, or None."""
    number = items[n][0]

    def level(box):
        return min(box[3], number[3]) - max(box[1], number[1]) > 0.3 * min(box[3] - box[1], number[3] - number[1])

    row = [i for i, (box, _, _) in enumerate(items) if level(box)]
    beside = [i for i in row if i != n]
    if (not 1 <= len(beside) <= MOST_BESIDE or any(items[i][2] != 1 for i in row)
            or not any(_worded(items[i][1]) for i in beside)
            or not (all(items[i][0][0] - number[2] >= APART * height for i in beside)
                    or all(number[0] - items[i][0][2] >= APART * height for i in beside))):
        return None
    top, bottom = min(items[i][0][1] for i in row), max(items[i][0][3] for i in row)
    above = [i for i, (box, _, _) in enumerate(items) if i not in row and box[3] <= top - CLEAR * height]
    below = [i for i, (box, _, _) in enumerate(items) if i not in row and box[1] >= bottom - 0.3 * height]
    if (len(row) + len(above) + len(below) != len(items) or sum(items[i][2] or FEWEST_ABOVE for i in above) < FEWEST_ABOVE
            or any(not items[i][2] for i in below) or sum(c.isalnum() for i in below for c in items[i][1]) > MOST_BELOW):
        return None

    def over(i, j):
        return min(items[i][0][2], items[j][0][2]) > max(items[i][0][0], items[j][0][0])

    # The number stands under a column that the text beside it isn't under. The number of a clause stands in the margin.
    if not any(over(i, n) and not any(over(i, j) for j in beside) and (not items[i][2] or _worded(items[i][1])) for i in above):
        return None
    return row, above


def order_blocks(blocks, first: int) -> bool:
    """``last`` for the blocks of a page from ``first`` on, while their boxes are still those of the level page."""
    page = blocks[first:]
    if any(not block.bbox for block in page):
        return False
    found = last([(block.bbox, block.text or "", 0 if block.kind == "table" else max(1, len(block.lines or ()))) for block in page])
    if found is None:
        return False
    blocks[first:] = [page[i] for i in found[0]]
    return True


def order_parts(parts):
    """``last`` for a page in parts: tables, which have a ``bbox``, and lists of ``(row of lines, paragraph)``. The parts in the
    new order, with the row at the foot as a part of its own; None where nothing moves."""
    units, items = [], []  # a unit: its part's number, the table or the row
    for number, part in enumerate(parts):
        for unit in part if isinstance(part, list) else [part]:
            units.append((number, unit))
            if unit is part:
                items.append((part.bbox, "", 0))
                continue
            boxes = [line.bbox for line in unit[0]]
            items.append(([min(b[0] for b in boxes), min(b[1] for b in boxes), max(b[2] for b in boxes), max(b[3] for b in boxes)],
                          " ".join(line.text for line in unit[0]), 1))
    found = last(items)
    if found is None:
        return None
    order, row = found
    out, before = [], None
    for i in order:
        number, unit = units[i]
        if not isinstance(parts[number], list):
            out.append(unit)
            before = None
            continue
        own = "foot" if i in row else number
        if own != before:
            out.append([])
            before = own
        out[-1].append(unit)
    return out
