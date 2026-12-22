"""A ruled grid whose body is one tall row becomes one row per text line.

A photographed or scanned table whose body has no horizontal rules (a header box over loose lines) is a closed
grid with one tall body row, so a whole column lands in one cell with its lines one under the other. This pass
gives such a row back its lines: the lines of all its cells are grouped by their vertical position (a cell
without a line there stays empty), and each group is a row. A row is touched only when every cell that has
lines holds at least ``TALL_LINES`` of them; any other grid is unchanged.
"""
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


FIGURES = 0.7  # of a column's words, this share are figures for it to count as a column of figures
HEADING = 0.5  # a line with less than this share of figures is a heading over the columns, not values
INK = 0.04  # x where at most this share of the lines have a figure is space between two columns
GUTTER = 0.25  # the space between two columns is at least this wide, in line heights
HELD = 0.2  # a column has a figure on at least this share of the lines
SHARED = 0.05  # of the figures, at most this share stand in one column with another figure of their line


def _is_figure(text: str) -> bool:
    letters = sum(ch.isalpha() for ch in text)
    digits = sum(ch.isdigit() for ch in text)
    return digits > letters or "N/A" in text or not letters and any(ch in ".-–−" for ch in text)


def _columns(lines: list[list], height: float) -> list[tuple[float, float]] | None:
    """The x ranges that the figures of ``lines`` (words of each line) stand in, left to right; None when they do
    not stand in clear columns."""
    ends = sorted({x for line in lines for word in line for x in (word.bbox[0], word.bbox[2])})
    inked = []  # stretches of x with figures on more than INK of the lines, and the most lines on any part of each
    for left, right in zip(ends, ends[1:]):
        held = sum(any(word.bbox[0] < right and word.bbox[2] > left for word in line) for line in lines)
        if held <= INK * len(lines):
            continue
        if inked and left - inked[-1][1] < GUTTER * height:
            inked[-1] = (inked[-1][0], right, max(inked[-1][2], held))
        else:
            inked.append((left, right, held))
    if any(held < HELD * len(lines) for _, _, held in inked):
        return None
    return [(left, right) for left, right, _ in inked]


def _column_of(word, columns: list[tuple[float, float]]) -> int:
    left, _, right, _ = word.bbox
    return max(range(len(columns)), key=lambda c: min(right, columns[c][1]) - max(left, columns[c][0]))


def widen_figure_columns(rows: list[list[list]], made: list[tuple[int, int]], rtl: bool) -> tuple[dict[tuple[int, int], int], bool]:
    """A column of the rows ``split_tall_rows`` made that holds several figures to a line becomes one column for each
    x range its figures share. A line of words among them, and a row outside the made ones, keeps one cell that
    spans the new columns. Rebuilds ``rows`` in place. Returns the column spans ``{(row, column): k}`` and whether
    a column of figures has no such ranges (``ragged``): nothing is changed then, and the caller keeps the table
    as it was."""
    body = {r for first, n in made for r in range(first, first + n)}
    plans: dict[int, list[tuple[float, float]]] = {}
    for column in range(max((len(row) for row in rows), default=0)):
        lines = [[word for piece in rows[r][column] for word in piece.words] for r in sorted(body)
                 if column < len(rows[r]) and rows[r][column]]
        lines = [line for line in lines if line]
        words = [word for line in lines for word in line]
        if len(lines) < TALL_LINES or sum(_is_figure(word.text) for word in words) < FIGURES * len(words):
            continue
        values = [[word for word in line if _is_figure(word.text)] for line in lines if not _is_heading(line)]
        if sorted(len(line) for line in values)[len(values) // 2] < 2:
            continue
        heights = sorted(word.bbox[3] - word.bbox[1] for word in words)
        columns = _columns(values, heights[len(heights) // 2])
        if columns is None or len(columns) < 2:
            return {}, True
        crowded = sum(n for line in values for n in Counter(_column_of(word, columns) for word in line).values() if n > 1)
        if crowded > SHARED * sum(len(line) for line in values):
            return {}, True
        plans[column] = columns
    spans: dict[tuple[int, int], int] = {}
    for r, row in enumerate(rows if plans else []):
        new: list[list] = []
        for column, cell in enumerate(row):
            columns = plans.get(column)
            if columns is None:
                new.append(cell)
            elif r in body and not _is_heading([word for piece in cell for word in piece.words]):
                parts: list[list] = [[] for _ in columns]
                for piece in cell:
                    places: dict[int, list] = {}
                    for word in piece.words:
                        places.setdefault(_column_of(word, columns), []).append(word)
                    for place, words in places.items():
                        parts[place].append(Piece(piece.line, words))
                new.extend(reversed(parts) if rtl else parts)
            else:
                spans[(r, len(new))] = len(columns)
                new.append(cell)
        row[:] = new
    return spans, False


def _is_heading(words: list) -> bool:
    return sum(_is_figure(word.text) for word in words) < HEADING * len(words)
