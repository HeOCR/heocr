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
TABLE_OVERLAP = 0.85  # share of the wider fragment's width the two fragments have in common
ROW_SPAN = 0.5  # share of the common width that loose cells must span


def _short_boxes(blocks):
    # A line model may empty the text. Tesseract still found and boxed its words.
    # Turning a deskewed table back can put a caption inside its rectangular envelope.
    # The printed edge already established that these lines are not loose cells.
    return [line.bbox for block in blocks if block.kind != "table" and "outside_table_rule" not in getattr(block, "flags", ())
            for line in block.lines or ()
            if line.bbox and 0 < len(line.text.split() or line._words) <= SHORT_WORDS]


def _rows(pieces, height):
    rows: list[list] = []  # middle, boxes
    for box in sorted(pieces, key=lambda b: b[1] + b[3]):
        middle = (box[1] + box[3]) / 2
        if rows and abs(middle - rows[-1][0]) <= SAME_ROW * height:
            rows[-1][1].append(box)
            rows[-1][0] = sum((b[1] + b[3]) / 2 for b in rows[-1][1]) / len(rows[-1][1])
        else:
            rows.append([middle, [box]])
    return rows


def _loose_cells(boxes, height):
    boxes.sort()
    return 1 + sum(b[0] - a[2] >= GAP_HEIGHTS * height for a, b in zip(boxes, boxes[1:])) >= IN_ROW


def _apart_run(pieces) -> int:
    if len(pieces) < MIN_LINES:
        return 0
    height = median(box[3] - box[1] for box in pieces)
    best = run = 0
    last = None
    for middle, boxes in _rows(pieces, height):
        if not _loose_cells(boxes, height):
            continue
        run = run + 1 if last is not None and middle - last <= NEXT_ROW * height else 1
        best, last = max(best, run), middle
    return best


def _rows_inside(table, pieces) -> int:
    """How many rows the pieces make that stand inside a table's box: cells of columns that were left out of it."""
    x0, y0, x1, y1 = table
    within = [box for box in pieces if x0 < (box[0] + box[2]) / 2 < x1 and y0 < (box[1] + box[3]) / 2 < y1]
    return len(_rows(within, median(box[3] - box[1] for box in within))) if within else 0


def rows_apart(blocks) -> int:
    """The most rows whose cells were read as separate lines: consecutive ones outside tables, or those inside the box of a table
    without ruling lines that does not hold them. Such a table was put together from some of its columns only."""
    blocks = list(blocks)
    pieces = _short_boxes(blocks)
    inside = [_rows_inside(block.bbox, pieces) for block in blocks if block.kind == "table" and block.bbox and "unruled_table" in block.flags]
    return max([_apart_run(pieces), *inside])


def _between_table_fragments(blocks, pieces) -> bool:
    """A loose row can bridge two nearby fragments of the same unruled table."""
    tables = sorted((block for block in blocks if block.kind == "table" and block.bbox
                     and "unruled_table" in block.flags and len(block.cells or ()) >= ROWS),
                    key=lambda block: block.bbox[1])
    for upper, lower in zip(tables, tables[1:]):
        if len(upper.cells[0]) != len(lower.cells[0]) or len(upper.cells[0]) < IN_ROW:
            continue
        x0, _, x1, bottom = upper.bbox
        a, top, b, _ = lower.bbox
        left, right = max(x0, a), min(x1, b)
        if right - left < TABLE_OVERLAP * max(x1 - x0, b - a) or top <= bottom:
            continue
        between = [box for box in pieces if bottom <= box[1] <= box[3] <= top
                   and left <= (box[0] + box[2]) / 2 <= right]
        if len(between) < IN_ROW:
            continue
        height = median(box[3] - box[1] for box in between)
        if top - bottom > NEXT_ROW * height:
            continue
        if any(_loose_cells(boxes, height) and max(box[2] for box in boxes) - boxes[0][0] >= ROW_SPAN * (right - left)
               for _, boxes in _rows(between, height)):
            return True
    return False


def columns_apart(blocks) -> bool:
    blocks = list(blocks)
    pieces = _short_boxes(blocks)
    return rows_apart(blocks) >= ROWS or _between_table_fragments(blocks, pieces)
