"""A sign that a table without lines was read column by column (``columns_apart``).

Tesseract sometimes takes the columns of such a table for columns of text. Every cell is then a line of its own, the rows
are gone, and often so are cells. It shows in where the lines stand: several rows running, each of three or more short
pieces side by side that were read as separate lines. Text in columns has long lines, and a form's fields stand in twos.
"""
from __future__ import annotations

from statistics import median

SHORT_WORDS = 4  # a cell has at most this many words
MIN_LINES = 9  # short lines a page needs for the question to arise
IN_ROW = 3  # pieces side by side that make a row of cells
GAP_HEIGHTS = 1.0  # line heights of space between two of them, at least
SAME_ROW = 0.6  # line heights by which the middles of one row's pieces differ at most
NEXT_ROW = 4.5  # rows this many line heights apart still follow each other
ROWS = 2  # rows of cells that must follow each other


def _rows_inside(table, pieces) -> int:
    """How many rows the pieces make that stand inside a table's box: cells of columns that were left out of it."""
    x0, y0, x1, y1 = table
    within = [box for box in pieces if x0 < (box[0] + box[2]) / 2 < x1 and y0 < (box[1] + box[3]) / 2 < y1]
    if not within:
        return 0
    height = median(box[3] - box[1] for box in within)
    rows, last = 0, None
    for middle in sorted((box[1] + box[3]) / 2 for box in within):
        if last is None or middle - last > SAME_ROW * height:
            rows, last = rows + 1, middle
    return rows


def rows_apart(blocks) -> int:
    """The most rows whose cells were read as separate lines: rows one after another outside any table, or those inside the box of
    a table without ruling lines that does not hold them. Such a table was put together from some of its columns only. A line that
    a line model emptied counts by Tesseract's words: where the lines stand is Tesseract's finding."""
    blocks = list(blocks)
    pieces = [line.bbox for block in blocks if block.kind != "table" for line in block.lines or ()
              if line.bbox and 0 < len(line.text.split() or line._words) <= SHORT_WORDS]
    inside = max((_rows_inside(block.bbox, pieces) for block in blocks
                  if block.kind == "table" and block.bbox and "unruled_table" in block.flags), default=0)
    if len(pieces) < MIN_LINES:
        return inside
    height = median(box[3] - box[1] for box in pieces)
    rows: list[list] = []  # middle, boxes
    for box in sorted(pieces, key=lambda b: b[1] + b[3]):
        middle = (box[1] + box[3]) / 2
        if rows and abs(middle - rows[-1][0]) <= SAME_ROW * height:
            rows[-1][1].append(box)
            rows[-1][0] = sum((b[1] + b[3]) / 2 for b in rows[-1][1]) / len(rows[-1][1])
        else:
            rows.append([middle, [box]])
    best, run = inside, 0
    last = None
    for middle, boxes in rows:
        boxes.sort()
        if 1 + sum(b[0] - a[2] >= GAP_HEIGHTS * height for a, b in zip(boxes, boxes[1:])) < IN_ROW:
            continue
        run = run + 1 if last is not None and middle - last <= NEXT_ROW * height else 1
        best, last = max(best, run), middle
    return best


def columns_apart(blocks) -> bool:
    return rows_apart(blocks) >= ROWS
