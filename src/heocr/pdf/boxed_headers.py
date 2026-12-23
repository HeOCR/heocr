"""The header of a dense scanned number table: from the boxes its column names are printed in, or from the lines above it.

The number columns are known by now (``numeric_lattice``). The boxes on the page say which words are one name and over which
of those columns it stands: no guess from distances is needed. Without such boxes ``recover`` returns ``None``, and
``with_lines_above`` looks for wrapped names that were left above the table.
"""

from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass, field, replace
import re
from statistics import median

from heocr.pdf.numeric_headers import _body, _number, _pieces, _x
from heocr.pdf.ocrrows import TableRows

FIGURE = 20.0  # pixels: how high a figure is in the image the boxes are looked for in, at most
DARKER = 0.08  # than the paper around it a ruling line is
RULE = 5.0  # figure heights: connected dark pixels that reach this far are ruling lines, not letters
SOLID = 0.8  # of its frame: how much of it a box fills
COLUMNS = 0.6  # of the number columns have a box of their own over them, at least
GAPS = 0.3  # of the places over those columns lie in no box, at most: a broken ruling lets a box run out
HIGHEST = 40.0  # figure heights: a header is no higher than this
CLOSE = 1.6  # figure heights: lines of one header are no further apart than this
PHRASES = 2.0  # figure heights: words of a title line further apart than this are two titles
NEAR = 0.7  # figure heights: edges this near are one line


@dataclass(eq=False)
class _Box:
    left: float
    top: float
    right: float
    bottom: float
    first: int = 0  # the columns it stands over
    end: int = 0  # exclusive
    words: list = field(default_factory=list)


def _y(word):
    return (word.bbox[1] + word.bbox[3]) / 2


def _boxes(gray, h, bottom, wider=1) -> list[_Box]:
    """The patches of paper above ``bottom`` that ruling lines close off on all sides. ``wider``: pixels added around a line."""
    import numpy as np
    from PIL import ImageFilter

    from heocr.ocr.pieces import _components
    from heocr.ocr.ruledcells import _wider

    scale = min(1.0, FIGURE / h)
    crop = gray.convert("L").crop((0, 0, gray.width, int(bottom)))
    small = crop.resize((max(1, round(crop.width * scale)), max(1, round(crop.height * scale))))
    tall = h * scale
    paper = np.asarray(small.filter(ImageFilter.BoxBlur(max(2, round(1.5 * tall)))), np.float32)
    dark = np.asarray(small, np.float32) < paper * (1 - DARKER)
    lines = np.zeros(dark.shape, bool)
    for rows, first, last in _components(dark):
        if max(int(rows.max() - rows.min()), int(last.max() - first.min())) >= RULE * tall:
            for y, a, b in zip(rows, first, last):
                lines[y, a : b + 1] = True
    for _ in range(wider):
        lines = _wider(lines)
    found = []
    for rows, first, last in _components(~lines):
        top, end, left, right = int(rows.min()), int(rows.max()), int(first.min()), int(last.max())
        if top == 0 or left == 0 or end == lines.shape[0] - 1 or right == lines.shape[1] - 1:
            continue
        size = (end - top + 1) * (right - left + 1)
        if end - top < 0.8 * tall or right - left < tall or int((last - first + 1).sum()) < SOLID * size:
            continue
        found.append(_Box(left / scale, top / scale, (right + 1) / scale, (end + 1) / scale))
    return found


def _value(text):
    """A figure of the table's body, surely: three digits or more, or a decimal, and no year and no share."""
    return (_number(text) and "%" not in text and not re.fullmatch(r"\D*(19|20)\d\d\D*((19|20)?\d\d\D*)?", text)
            and (len(re.sub(r"\D", "", text)) >= 3 or bool(re.search(r"\d[.,]\d", text))))


def _lines(words, h):
    """A cell's words as text lines, from the top."""
    lines = []
    for word in sorted(words, key=_y):
        if lines and _y(word) - _y(lines[-1][-1]) <= 0.5 * h:
            lines[-1].append(word)
        else:
            lines.append([word])
    return lines


def _two_languages(names, h) -> bool:
    """Whether column names are given in Hebrew and again in English, on lines of their own. ``names``: the words of each."""
    def languages(words):
        found = set()
        for one in _lines(words, h):
            text = " ".join(w.text for w in one)
            hebrew, latin = bool(re.search("[א-ת]", text)), bool(re.search("[A-Za-z]{2}", text))
            if hebrew != latin:
                found.add(hebrew)
        return len(found) == 2

    return sum(map(languages, names)) >= 2


def _printed_lines(boxes, h):
    """The header of a table in two languages, one row for each printed line, as such tables are made: ``(y, cells)``
    from the top, a cell for each box the line goes through. None for a table in one language, whose names wrap in their
    boxes, or when the lines of the boxes do not stand side by side."""
    if not _two_languages([box.words for box in boxes], h):
        return None
    owner = {id(w): box for box in boxes for w in box.words}
    out = []
    for words in _lines([w for box in boxes for w in box.words], h):
        if out and not any(c.isalnum() for w in words for c in w.text):  # a speck is no line: it stays with the one above
            for box, ws in out[-1][1]:
                ws.extend(w for w in words if owner[id(w)] is box)
            words = [w for w in words if not any(owner[id(w)] is box for box, _ in out[-1][1])]
            if not words:
                continue
        y = median(map(_y, words))
        cells = [(box, [w for w in words if owner[id(w)] is box]) for box in boxes]
        if any(len(_lines(ws, h)) > 1 for _, ws in cells) or out and y - out[-1][0] < NEAR * h:
            return None
        named = [k for box, ws in cells if ws for k in range(box.first, box.end)]
        if len(named) != len(set(named)):
            return None  # words of one line in two boxes of one column, one above the other
        # Beside a ruling the line's middle can lie in the box above the words: the box that holds them has the column.
        out.append((y, [(box, ws) for box, ws in cells
                        if ws or box.top < y < box.bottom and not set(named) & set(range(box.first, box.end))]))
    return out


def _title(words, edges, h):
    """A line above the header, as (first, end, words). One phrase is the table's title and stands over all its columns.
    Of several, the outer two are captions at the table's edges (the title in each of two languages), each in the cell it
    stands at; what is printed between them stands over the columns in between."""
    n = len(edges) - 1
    phrases: list[list] = []
    reach = 0.0
    for w in sorted(words, key=lambda w: w.bbox[0]):
        if phrases and w.bbox[0] - reach <= PHRASES * h:
            phrases[-1].append(w)
        else:
            phrases.append([w])
        reach = max(reach, w.bbox[2])
    if len(phrases) == 1:
        return [(0, n, words)]
    inner = [w for phrase in phrases[1:-1] for w in phrase]
    between = [(1, n - 1, inner)] if inner else [(k, k + 1, []) for k in range(1, n - 1)]
    return [(0, 1, phrases[0]), *between, (n - 1, n, phrases[-1])]


def recover(table: TableRows, gray, rtl: bool, others=()) -> TableRows | None:
    """The table with the header its printed boxes give, or None. Fine rulings can have gaps: a second look makes them wider."""
    return next((found for wider in (1, 2) if (found := _recover(table, gray, rtl, others, wider)) is not None), None)


def with_lines_above(table: TableRows, others, rtl: bool) -> TableRows | None:
    """The table with the lines of its header that were left above it, where no box says so: lines close above one another,
    each phrase over one column only, and names for most columns between them. A title runs over several columns."""
    places = table.cell_boxes
    n = len(places[0])
    bounds = sorted(places[0])
    edges = [b[0] for b in bounds] + [bounds[-1][2]]
    cut = _body(table.rows)
    figures: list[list] = [[] for _ in range(n)]
    for row in table.rows[cut:]:
        for k, cell in enumerate(row):
            figures[n - 1 - k if rtl else k].extend(w for piece in cell for w in piece.words if _number(w.text))
    if cut > 3 or sum(len(column) >= 3 for column in figures) < 3:
        return None
    h = median(w.bbox[3] - w.bbox[1] for column in figures for w in column)
    centres = [median(map(_x, f)) if len(f) >= 3 else (a + b) / 2 for f, a, b in zip(figures, edges, edges[1:])]
    inside = [w for row in table.rows[: cut + 1] for cell in row for piece in cell for w in piece.words]
    top = min(w.bbox[1] for w in inside)
    sources = {id(w): line for line in others for w in line.words}
    above = _lines([w for line in others for w in line.words if _y(w) < top and edges[0] - 2 * h <= _x(w) <= edges[-1] + 2 * h], h)
    taken = []
    for words in reversed(above):
        if top - max(w.bbox[3] for w in words) > CLOSE * h:
            break
        phrases: list[list] = []
        for w in sorted(words, key=lambda w: w.bbox[0]):
            if phrases and w.bbox[0] - max(x.bbox[2] for x in phrases[-1]) <= NEAR * h:
                phrases[-1].append(w)
            else:
                phrases.append([w])
        cells: list[list] = [[] for _ in range(n)]
        for phrase in phrases:
            left, right = phrase[0].bbox[0], max(w.bbox[2] for w in phrase)
            if sum(left < x < right for x in centres) > 1:
                break
            k = min(range(n), key=lambda i: abs(centres[i] - (left + right) / 2))
            cells[k].extend(phrase)
        else:
            top = min(w.bbox[1] for w in words)
            taken.append((words, cells))
            continue
        break
    while taken and sum(map(bool, taken[-1][1])) < 2:  # one phrase on top can be a short title
        taken.pop()
    if not taken or len({k for _, cells in taken for k in range(n) if cells[k]}) < max(3, n / 2):
        return None
    # The names are wrapped, each at its own heights: one cell for each column, down to the first figures.
    names: list[list] = [[] for _ in range(n)]
    for _, cells in taken:
        for k, words in enumerate(cells):
            names[k].extend(words)
    for row in table.rows[:cut]:
        for k, cell in enumerate(row):
            for piece in cell:
                names[n - 1 - k if rtl else k].extend(piece.words)
                sources.update((id(w), piece.line) for w in piece.words)
    top, low = min(w.bbox[1] for words, _ in taken for w in words), places[cut][0][1]
    order = range(n - 1, -1, -1) if rtl else range(n)
    if _two_languages(names, h):  # each printed line is a row, as in ``_printed_lines``
        tops = [min(w.bbox[1] for w in words) for words, _ in reversed(taken)] + [places[0][0][1]]
        rows = [[_pieces([cells[k]] if cells[k] else [], sources) for k in order] for _, cells in reversed(taken)] + table.rows
        boxes = [[[edges[k], a, edges[k + 1], b] for k in order] for a, b in zip(tops, tops[1:])] + places
    else:
        rows = [[_pieces(_lines(names[k], h), sources) for k in order], *table.rows[cut:]]
        boxes = [[[edges[k], top, edges[k + 1], low] for k in order], *places[cut:]]
    placed = {id(w) for words, _ in taken for w in words}
    # A line that also holds a note beside the table is not the table's: the reader keeps the rest of it (``ocrrows.lines_left``).
    used = {id(line) for line in others if line.words and all(id(w) in placed for w in line.words)}
    return replace(table, rows=rows, cell_boxes=boxes, lines=[*(line for line in others if id(line) in used), *table.lines])


def _first_figures(rows):
    """The first row of the body. Column names can be small numbers ("1", "2", "3"): a row of surer figures just below wins."""
    cut = _body(rows)
    sure = [sum(_value(w.text) for cell in row for piece in cell for w in piece.words) for row in rows[cut : cut + 5]]
    return cut + next((k for k, count in enumerate(sure) if count >= max(sure) / 2), 0)


def _recover(table, gray, rtl, others, wider) -> TableRows | None:
    places = table.cell_boxes
    n = len(places[0])
    bounds = sorted(places[0])
    edges = [b[0] for b in bounds] + [bounds[-1][2]]
    cut = _first_figures(table.rows)
    figures: list[list] = [[] for _ in range(n)]
    for row in table.rows[cut:]:
        for k, cell in enumerate(row):
            figures[n - 1 - k if rtl else k].extend(w for piece in cell for w in piece.words if _number(w.text))
    every = [w for column in figures for w in column]
    counted = {k for k, column in enumerate(figures) if len(column) >= 3}
    first = [w for cell in table.rows[cut] for piece in cell for w in piece.words if _number(w.text)]
    if len(counted) < 3 or not first:
        return None
    h = median(w.bbox[3] - w.bbox[1] for w in every)
    if h < 3:
        return None
    centres = [median(map(_x, f)) if len(f) >= 3 else (a + b) / 2 for f, a, b in zip(figures, edges, edges[1:])]

    boxes = []
    for box in _boxes(gray, h, median(map(_y, first)), wider):
        over = [k for k, x in enumerate(centres) if box.left < x < box.right]
        if over:
            box.first, box.end = over[0], over[-1] + 1
            boxes.append(box)
    above = [[w for cell in row for piece in cell for w in piece.words] for row in table.rows]
    sources = {id(w): piece.line for row in table.rows for cell in row for piece in cell for w in piece.words}
    sources.update((id(w), line) for line in others for w in line.words)

    # A table ruled all through has boxes around its figures too: the header ends above the first row of them. Single small
    # numbers, years and shares can be column names. An empty box over several columns is a gap below the header.
    texts = [w for row in above for w in row] + [w for line in others for w in line.words]
    filled, rows_of = [], []
    for box in sorted(boxes, key=lambda box: box.top):
        ws = [w.text.strip() for w in texts if box.left < _x(w) < box.right and box.top < _y(w) < box.bottom]
        if ws or box.end - box.first == 1:
            filled.append(box)
        if ws:
            if not rows_of or box.top - rows_of[-1][0] > NEAR * h:
                rows_of.append((box.top, []))
            rows_of[-1][1].append(all(map(_value, ws)))
    end = next((top for top, values in rows_of if sum(values) >= max(2, 0.6 * len(values))), None)
    boxes = [box for box in filled if end is None or box.top < end - NEAR * h]

    # The lowest boxes over most columns end at one line, the header's foot.
    lowest: dict[int, float] = {}
    for box in boxes:
        for k in range(box.first, box.end):
            lowest[k] = max(lowest.get(k, 0.0), box.bottom)
    if not lowest:
        return None
    foot = median(lowest.values())
    boxes = [box for box in boxes if all(abs(lowest[k] - foot) <= NEAR * h for k in range(box.first, box.end))]
    # Each stands on another one, down to the foot; a box apart from them is a page number or a stamp.
    kept = [box for box in boxes if abs(box.bottom - foot) <= NEAR * h]
    for box in kept:
        kept += [x for x in boxes if x not in kept and abs(x.bottom - box.top) <= NEAR * h and x.first < box.end and box.first < x.end]
    boxes = kept
    named = {box.first for box in boxes if box.end - box.first == 1 and abs(box.bottom - foot) <= NEAR * h}
    if len(named & counted) < max(3, COLUMNS * len(counted)):
        return None
    levels: list[float] = []
    for top in sorted(box.top for box in boxes):
        if not levels or top - levels[-1] > NEAR * h:
            levels.append(top)
    head = levels[0]
    if foot - head > HIGHEST * h:
        return None

    grid: list[list[_Box | None]] = [[None] * n for _ in levels]
    starts = []
    for box in boxes:
        a = sum(box.top > v - NEAR * h for v in levels) - 1
        b = max(a + 1, sum(box.bottom > v + NEAR * h for v in levels))
        starts.append((a, b, box))
        for r in range(a, b):
            for k in range(box.first, box.end):
                if grid[r][k] is not None:
                    return None
                grid[r][k] = box
    held = {k for box in boxes for k in range(box.first, box.end)}
    if sum(grid[r][k] is None for r in range(len(levels)) for k in held) > GAPS * len(levels) * len(held):
        return None  # some of the rulings were missed
    # A column whose name has no box around it takes what stands there.
    loose: list[tuple[int, int, _Box]] = []
    for k in range(n):
        r = 0
        while r < len(levels):
            b = r
            while b < len(levels) and grid[b][k] is None:
                b += 1
            if b > r:
                # It reaches to the printed boxes beside it, not only to the middle between two columns' figures.
                before = [x.right for q in range(r, b) if k and (x := grid[q][k - 1]) in boxes]
                after = [x.left for q in range(r, b) if k + 1 < n and (x := grid[q][k + 1]) in boxes]
                box = _Box(max(before, default=edges[k]) if k else float("-inf"), levels[r],
                           min(after, default=edges[k + 1]) if k + 1 < n else float("inf"),
                           levels[b] if b < len(levels) else foot, k, k + 1)
                starts.append((r, b, box))
                loose.append((r, b, box))
                for q in range(r, b):
                    grid[q][k] = box
            r = b + 1 if b == r else b

    keep = next((r for r in range(cut) if above[r] and median(map(_y, above[r])) > foot), cut)
    titles = [row for row in above[:keep] if row and median(map(_y, row)) < head]
    spare = [line for line in others if line.words and edges[0] - h <= (line.bbox[0] + line.bbox[2]) / 2 <= edges[-1] + h]
    came = [line for line in spare if head <= (line.bbox[1] + line.bbox[3]) / 2 < foot]
    for w in [w for row in above[:keep] if row and median(map(_y, row)) >= head for w in row] + [w for line in came for w in line.words]:
        x, y = _x(w), _y(w)
        box = next((box for _, _, box in starts if box.left <= x < box.right and box.top <= y < box.bottom), None)
        if box is None:
            r = max(0, sum(y >= v for v in levels) - 1)
            box = grid[r][min(n - 1, max(0, bisect_right(edges, x) - 1))]
        box.words.append(w)

    # One line of words with no gap between them, over several such columns, is one name.
    loose.sort(key=lambda item: (item[0], item[1], item[2].first))
    for (a, b, box), (a2, b2, after) in zip(loose, loose[1:]):
        if (a, b) == (a2, b2) and box.end == after.first and box.words and after.words and len(_lines(box.words + after.words, h)) == 1:
            left, right = max(box.words, key=lambda w: w.bbox[2]), min(after.words, key=lambda w: w.bbox[0])
            if right.bbox[0] - left.bbox[2] <= NEAR * h and not _number(left.text) and not _number(right.text):
                after.words, after.first, after.left = box.words + after.words, box.first, box.left
                starts.remove((a, b, box))

    # Rows between the header and the first figures, left outside because only their names are printed.
    low = places[keep][0][1] if keep < len(places) else foot
    between = [line for line in spare if foot <= (line.bbox[1] + line.bbox[3]) / 2 < low]

    rows, boxes_out, spans, rowspans = [], [], {}, {}

    def put(items, top, bottom):
        """One row: (first column, end, rowspan, lines, bottom)."""
        row, points = [], []
        for a, b, down, lines, low_edge in sorted(items, key=lambda item: item[0], reverse=rtl):
            if b - a > 1:
                spans[len(rows), len(row)] = b - a
            if down > 1:
                rowspans[len(rows), len(row)] = down
            points.append([edges[a], top, edges[b], bottom if low_edge is None else low_edge])
            row.append(_pieces(lines, sources))
        rows.append(row)
        boxes_out.append(points)

    for row in titles:
        put([(a, b, 1, _lines(ws, h), None) for a, b, ws in _title(row, edges, h)],
            min(w.bbox[1] for w in row), max(w.bbox[3] for w in row))
    printed = _printed_lines([box for _, _, box in starts], h) or []
    middles = [(a + b) / 2 for (a, _), (b, _) in zip(printed, printed[1:])]
    edge = [min(head, printed[0][0] - h / 2), *middles, max(foot, printed[-1][0] + h / 2)] if printed else []
    for (_, cells), top, bottom in zip(printed, edge, edge[1:]):
        items = [(box.first, box.end, 1, [ws] if ws else [], None) for box, ws in cells]
        covered = {k for first, last, *_ in items for k in range(first, last)}
        put(items + [(k, k + 1, 1, [], None) for k in range(n) if k not in covered], top, bottom)
    for r, top in enumerate([] if printed else levels):
        put([(box.first, box.end, b - a, _lines(box.words, h), box.bottom) for a, b, box in starts if a == r],
            top, levels[r + 1] if r + 1 < len(levels) else foot)
    for words in _lines([w for line in between for w in line.words], h):
        items = [(k, k + 1, 1, [[w for w in words if min(n - 1, max(0, bisect_right(edges, _x(w)) - 1)) == k]], None) for k in range(n)]
        put(items, min(w.bbox[1] for w in words), max(w.bbox[3] for w in words))
    rows.extend(table.rows[keep:])
    boxes_out.extend(places[keep:])
    return replace(table, rows=rows, cell_boxes=boxes_out, spans=spans, rowspans=rowspans, lines=[*table.lines, *came, *between])
