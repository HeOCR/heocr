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


def _centre(piece) -> float:
    return (piece.bbox[1] + piece.bbox[3]) / 2


def _stacked(one, other) -> bool:
    """Whether two pieces of a cell stand one under the other: they share x, and hardly any y."""
    a, b = one.bbox, other.bbox
    across = min(a[2], b[2]) - max(a[0], b[0])
    down = min(a[3], b[3]) - max(a[1], b[1])
    return across > 0.5 * min(a[2] - a[0], b[2] - b[0]) and down < 0.5 * min(a[3] - a[1], b[3] - b[1])


def _apart(one, other) -> float:
    return max(one.bbox[0], other.bbox[0]) - min(one.bbox[2], other.bbox[2])


def _holds_stack(group: list) -> bool:
    return any(one[1] == other[1] and _stacked(one[2], other[2]) for i, one in enumerate(group) for other in group[i + 1:])


def _unstacked(group: list) -> list[list]:
    """``group``, (centre, column, piece) from top to bottom, in parts that hold no two lines of one cell standing one
    under the other: each piece goes with the nearest one beside it, which follows a line on a tilted page. A part that
    still holds two lines is cut at its widest step."""
    if not _holds_stack(group):
        return [group]
    part = list(range(len(group)))
    for i, (_, _, one) in enumerate(group):
        nearest = None
        for j, (_, _, other) in enumerate(group):
            a, b = one.bbox, other.bbox
            gap = b[0] - a[2]
            if (i != j and b[0] > a[0] and gap > -0.5 * min(a[2] - a[0], b[2] - b[0])
                    and min(a[3], b[3]) - max(a[1], b[1]) > 0.5 * min(a[3] - a[1], b[3] - b[1]) and (nearest is None or gap < nearest[0])):
                nearest = (gap, j)
        if nearest is not None:
            old, new = part[nearest[1]], part[i]
            part = [new if k == old else k for k in part]
    parts = [[item for item, k in zip(group, part) if k == key] for key in dict.fromkeys(part)]
    parts = [new for held in parts for new in ([held] if not _holds_stack(held) else _cut(held))]
    for lone in [held for held in parts if len(held) == 1]:  # a piece with no one beside it joins the line it is level with
        if not any(held is lone for held in parts):  # another lone piece has joined it
            continue
        centre, _, piece = lone[0]
        level = [(abs(centre - min(held, key=lambda item: _apart(item[2], piece))[0]), i) for i, held in enumerate(parts)
                 if held is not lone and not _holds_stack(held + lone)]
        if level and min(level)[0] <= GAP * (piece.bbox[3] - piece.bbox[1]):
            parts[min(level)[1]] = sorted(parts[min(level)[1]] + lone, key=lambda item: item[0])
            parts = [held for held in parts if held is not lone]
    return sorted(parts, key=lambda held: sum(item[0] for item in held) / len(held))


def _cut(group: list) -> list[list]:
    if not _holds_stack(group):
        return [group]
    at = max(range(1, len(group)), key=lambda i: group[i][0] - group[i - 1][0])
    return _cut(group[:at]) + _cut(group[at:])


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
        placed = sorted(((_centre(piece), column, piece) for column, cell in enumerate(row) for piece in cell), key=lambda item: item[0])
        groups = [[placed[0]]]
        for before, item in zip(placed, placed[1:]):
            if item[0] - before[0] > GAP * median:
                groups.append([])
            groups[-1].append(item)
        groups = [part for group in groups for part in _unstacked(group)]
        if len(groups) < TALL_LINES:
            continue
        built = [[[] for _ in row] for _ in groups]
        for group, new in zip(groups, built):
            for piece in (piece for cell in row for piece in cell):  # a cell keeps its pieces' own order
                for _, column, other in group:
                    if other is piece:
                        new[column].append(piece)
        rows[index:index + 1] = built
        split = [(at + len(built) - 1 if at > index else at, n) for at, n in split]
        split.append((index, len(built)))
    return sorted(split)


FIGURES = 0.7  # of a column's words, this share are figures for it to count as a column of figures
HEADING = 0.5  # a line with less than this share of figures is a heading over the columns, not values
INK = 0.04  # x where at most this share of the lines have a figure is space between two columns
BRIDGED = (0.08, 0.16)  # the same, for a range that has two figures on most lines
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
    ranges = _ranges(lines, height, INK * len(lines))
    for ink in BRIDGED:  # a range with two figures on most lines is two columns that a few wide figures bridge
        ranges = [part for left, right, held in ranges for part in _recut(lines, height, ink, left, right, held)]
    if any(held < HELD * len(lines) for _, _, held in ranges):
        return None
    return [(left, right) for left, right, _ in ranges]


def _ranges(lines: list[list], height: float, most: float) -> list[tuple[float, float, int]]:
    """Stretches of x with figures on more than ``most`` of the lines, and the most lines on any part of each."""
    ends = sorted({x for line in lines for word in line for x in (word.bbox[0], word.bbox[2])})
    inked: list[tuple[float, float, int]] = []
    for left, right in zip(ends, ends[1:]):
        held = sum(any(word.bbox[0] < right and word.bbox[2] > left for word in line) for line in lines)
        if held <= most:
            continue
        if inked and left - inked[-1][1] < GUTTER * height:
            inked[-1] = (inked[-1][0], right, max(inked[-1][2], held))
        else:
            inked.append((left, right, held))
    return inked


def _recut(lines: list[list], height: float, ink: float, left: float, right: float, held: int) -> list[tuple[float, float, int]]:
    inside = [[word for word in line if left <= (word.bbox[0] + word.bbox[2]) / 2 <= right] for line in lines]
    inside = [line for line in inside if line]
    if 2 * sum(len(line) > 1 for line in inside) <= len(inside):
        return [(left, right, held)]
    return _ranges(inside, height, ink * len(inside)) or [(left, right, held)]


def _column_of(word, columns: list[tuple[float, float]]) -> int:
    left, _, right, _ = word.bbox
    return max(range(len(columns)), key=lambda c: min(right, columns[c][1]) - max(left, columns[c][0]))


def widen_figure_columns(rows: list[list[list]], made: list[tuple[int, int]], rtl: bool) -> tuple[dict[tuple[int, int], int], bool]:
    """A column of the rows ``split_tall_rows`` made that holds several figures to a line becomes one column for each
    x range its figures share. When it stands among columns that only the header fills, the figures take the place of
    those columns too, and with fewer of them than ranges the header's words go to the range they stand over; else a
    row outside the made ones keeps one cell that spans the new columns. A line
    of words among the figures spans them too. Rebuilds ``rows`` in place. Returns the column spans
    ``{(row, column): k}`` and whether a column of figures has no such ranges (``ragged``): nothing is changed then,
    and the caller keeps the table as it was."""
    body = {r for first, n in made for r in range(first, first + n)}
    width = max((len(row) for row in rows), default=0)
    plans: dict[int, tuple[int, int, list[tuple[float, float]]]] = {}  # first column -> (columns taken, the one with the figures, ranges)
    for column in range(width):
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
        first, end = _header_only(rows, body, column, width)
        if end - first > len(columns):
            first, end = column, column + 1
        plans[first] = (end - first, column, columns)
    spans: dict[tuple[int, int], int] = {}
    for r, row in enumerate(rows if plans else []):
        new: list[list] = []
        at = 0
        while at < len(row):
            if at not in plans:
                new.append(row[at])
                at += 1
                continue
            taken, column, columns = plans[at]
            cell = row[column] if column < len(row) else []
            if r in body and not _is_heading([word for piece in cell for word in piece.words]):
                parts: list[list] = [[] for _ in columns]
                for piece in cell:
                    places: dict[int, list] = {}
                    for word in piece.words:
                        places.setdefault(_column_of(word, columns), []).append(word)
                    for place, words in places.items():
                        parts[place].append(Piece(piece.line, words))
                new.extend(reversed(parts) if rtl else parts)
            elif r in body or taken == 1:
                spans[(r, len(new))] = len(columns)
                new.append(cell)
            elif taken == len(columns):
                new.extend(row[at:at + taken])
            else:
                for held, k in _over(row[at:at + taken], columns, rtl):
                    if k > 1:
                        spans[(r, len(new))] = k
                    new.append(held)
            at += taken
        row[:] = new
    return spans, False


def _header_only(rows: list[list[list]], body: set[int], column: int, width: int) -> tuple[int, int]:
    """The columns around ``column``, as (first, end), that no made row fills and a row outside them does."""
    def empty(c: int) -> bool:
        return (all(len(row) == width for row in rows) and not any(rows[r][c] for r in body)
                and any(row[c] for r, row in enumerate(rows) if r not in body))

    first, end = column, column + 1
    while first > 0 and empty(first - 1):
        first -= 1
    while end < width and empty(end):
        end += 1
    return first, end


def _over(cells: list[list], columns: list[tuple[float, float]], rtl: bool) -> list[tuple[list, int]]:
    """The cells of a header row laid out over ``columns``, as (pieces, columns spanned): a run of words goes to the
    column it stands over, and one that stands over several joins them into one cell."""
    centres = [(left + right) / 2 for left, right in columns]
    runs: list[tuple[int, int, object, list]] = []  # first and last column, the line, the words
    for piece in (piece for cell in cells for piece in cell):
        part: list = []
        for word in [*sorted(piece.words, key=lambda word: word.bbox[0]), None]:
            if part and (word is None or word.bbox[0] - max(w.bbox[2] for w in part) > word.bbox[3] - word.bbox[1]):
                left, right = part[0].bbox[0], max(w.bbox[2] for w in part)
                under = [c for c, x in enumerate(centres) if left <= x <= right]
                near = min(range(len(centres)), key=lambda c: abs(centres[c] - (left + right) / 2))
                kept = {id(w) for w in part}
                runs.append((min(under, default=near), max(under, default=near), piece.line, [w for w in piece.words if id(w) in kept]))
                part = []
            if word is not None:
                part.append(word)
    joined = [c for c in range(len(columns)) if any(first < c <= last for first, last, _, _ in runs)]  # c shares a cell with c - 1
    starts = [c for c in range(len(columns)) if c not in joined]
    out = []
    for start, end in zip(starts, [*starts[1:], len(columns)]):
        out.append(([Piece(line, words) for first, _, line, words in runs if start <= first < end], end - start))
    return out[::-1] if rtl else out


def _is_heading(words: list) -> bool:
    return sum(_is_figure(word.text) for word in words) < HEADING * len(words)
