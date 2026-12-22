"""A ruled grid whose body is one tall row becomes one row per text line.

A photographed or scanned table whose body has no horizontal rules (a header box over loose lines) is a closed
grid with one tall body row, so a whole column lands in one cell with its lines one under the other. This pass
gives such a row back its lines: the lines of all its cells are grouped by their vertical position (a cell
without a line there stays empty), and each group is a row. A row is touched only when every cell that has
lines holds at least ``TALL_LINES`` of them; any other grid is unchanged.
"""
import re
from collections import Counter

from heocr.pdf.ocrrows import Piece

TALL_LINES = 8  # lines in one cell: from this many, a cell is a column of rows
GAP = 0.6  # lines whose centres are closer than this fraction of the median line height share a row


def split_tall_rows(rows: list[list[list]]) -> list[tuple[int, int]]:
    """``rows``: row -> cell -> pieces (``.bbox`` in pixels). Splits in place; returns ``(first row, rows made)`` of each split."""
    split = []
    for index in range(len(rows) - 1, -1, -1):
        row = rows[index]
        filled = [cell for cell in row if cell]
        if not filled or any(len(cell) < TALL_LINES for cell in filled):
            continue
        boxes = [piece.bbox for cell in filled for piece in cell]
        heights = sorted(box[3] - box[1] for box in boxes)
        median = heights[len(heights) // 2]
        if median <= 0:
            continue
        centres = sorted((box[1] + box[3]) / 2 for box in boxes)
        cuts = [(a + b) / 2 for a, b in zip(centres, centres[1:]) if b - a > GAP * median]
        if len(cuts) + 1 < TALL_LINES:
            continue
        built = [[[] for _ in row] for _ in range(len(cuts) + 1)]
        for column, cell in enumerate(row):
            for piece in cell:
                box = piece.bbox
                centre = (box[1] + box[3]) / 2
                built[sum(1 for cut in cuts if cut < centre)][column].append(piece)
        rows[index:index + 1] = built
        split = [(at + len(built) - 1 if at > index else at, n) for at, n in split]
        split.append((index, len(built)))
    return sorted(split)


_FIGURE = re.compile(r"[\d.,%()+−–-]+")
AGREE = 0.9  # of a column's lines in the made rows, this share must hold the same number of figures
MIN_FIGURES = 2
MOSTLY_FIGURES = 0.7  # of a column's words, this share are figures for it to count as a column of figures


def widen_figure_columns(rows: list[list[list]], made: list[tuple[int, int]], rtl: bool) -> tuple[dict[tuple[int, int], int], bool]:
    """A column of the rows ``split_tall_rows`` made whose cells hold k figures each (k >= 2, on ``AGREE`` of them)
    becomes k columns in the made rows. A row outside them has one cell there that spans the k columns, and a made
    row whose cell holds another number of figures keeps its text in one cell that spans them. A column that does
    not agree is left alone. Rebuilds ``rows`` in place; returns the column spans ``{(row, column): k}`` and whether a column
    of figures was left with several to a cell (``ragged``): the caller then keeps the table as it was."""
    body = {r for first, n in made for r in range(first, first + n)}
    if not body:
        return {}, False
    ragged = False
    plans: dict[int, int] = {}
    for column in range(max(len(row) for row in rows)):
        cells = [rows[r][column] for r in sorted(body) if column < len(rows[r]) and rows[r][column]]
        if len(cells) < TALL_LINES:
            continue
        if any(len(cell) != 1 for cell in cells):  # a cell with two pieces on one line: not a column to widen
            every = [word for cell in cells for piece in cell for word in piece.words]
            if (sum(1 for word in every if _FIGURE.fullmatch(word.text) or word.text in ("..", "-")) >= MOSTLY_FIGURES * len(every)
                    and sorted(sum(len(piece.words) for piece in cell) for cell in cells)[len(cells) // 2] >= MIN_FIGURES):
                ragged = True
            continue
        words = [word for cell in cells for word in cell[0].words]
        figures = sum(1 for word in words if _FIGURE.fullmatch(word.text) or word.text in ("..", "-"))
        k, agreeing = Counter(len(cell[0].words) for cell in cells).most_common(1)[0]
        if figures < MOSTLY_FIGURES * len(words):
            continue
        if figures < len(words):  # a few strays among the figures: not a column to split by count
            ragged = ragged or k >= MIN_FIGURES
            continue
        if k >= MIN_FIGURES and agreeing >= AGREE * len(cells):
            plans[column] = k
        elif k >= MIN_FIGURES:
            ragged = True
    if ragged or not plans:
        return {}, ragged
    spans: dict[tuple[int, int], int] = {}
    for r, row in enumerate(rows):
        new: list[list] = []
        for column, cell in enumerate(row):
            k = plans.get(column)
            if k is None:
                new.append(cell)
            elif r in body and len(cell) == 1 and len(cell[0].words) == k:
                words = sorted(cell[0].words, key=lambda w: w.bbox[0], reverse=rtl)
                new.extend([Piece(cell[0].line, [word])] for word in words)
            else:
                spans[(r, len(new))] = k
                new.append(cell)
        row[:] = new
    return spans, False
