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

from heocr.pdf.headers_above import _lines, _two_languages, _y
from heocr.pdf.numeric_headers import _body, _number, _pieces, _x
from heocr.pdf.ocrrows import TableRows

FIGURE = 20.0  # pixels: how high a figure is in the image the boxes are looked for in, at most
DARKER = 0.08  # than the paper around it a ruling line is
RULE = 5.0  # figure heights: connected dark pixels that reach this far are ruling lines, not letters
SOLID = 0.8  # of its frame: how much of it a box fills
REACH = 0.6  # of a box's height: a ruling that comes this far into it parts it, though it stops short of its foot ...
LONG = 3.0  # ... and is this many figure heights long: a letter that touches a ruling is not
COLUMNS = 0.6  # of the number columns have a box of their own over them, at least
GAPS = 0.3  # of the places over those columns lie in no box, at most: a broken ruling lets a box run out
HIGHEST = 40.0  # figure heights: a header is no higher than this
PHRASES = 2.0  # figure heights: words of a title line further apart than this are two titles
NEAR = 0.7  # figure heights: edges this near are one line
WORDS = 0.2  # of a column's words below the header have letters, at least: it holds the names of the rows
APART = 1.5  # times the usual step between the lines of a name: a line in both languages further off is no part of it


@dataclass(eq=False)
class _Box:
    left: float
    top: float
    right: float
    bottom: float
    first: int = 0  # the columns it stands over
    end: int = 0  # exclusive
    words: list = field(default_factory=list)
    parted: float = float("inf")  # down to here rulings part it from the boxes beside it; what stands lower can run on under them
    levels: tuple = ()  # rulings of the boxes beside it that would part it: a column of figures without a box of its own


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
        # The paper runs around the end of a ruling that stops short of the box's foot.
        within = _wider(lines[top : end + 1, left : right + 1])
        at = np.flatnonzero(within.sum(axis=0) >= max(REACH * (end - top + 1), LONG * tall))
        sides = [(left, end + 1)]  # and where the ruling there ends
        for run in np.split(at, np.flatnonzero(np.diff(at) > 1) + 1):
            if len(run) and min(run.mean(), right - left - run.mean()) >= tall:
                sides.append((int(run.mean()) + left, top + int(np.flatnonzero(within[:, run].any(axis=1)).max()) + 1))
        sides.append((right + 1, end + 1))
        found.extend(_Box(a / scale, top / scale, b / scale, (end + 1) / scale, parted=min(y, z) / scale)
                     for (a, y), (b, z) in zip(sides, sides[1:]))
    return found


def _value(text):
    """A figure of the table's body, surely: three digits or more, or a decimal, and no year and no share."""
    return (_number(text) and "%" not in text and not re.fullmatch(r"\D*(19|20)\d\d\D*((19|20)?\d\d\D*)?", text)
            and (len(re.sub(r"\D", "", text)) >= 3 or bool(re.search(r"\d[.,]\d", text))))


def _printed_lines(boxes, h):
    """The header of a table in two languages, one row for each printed line, as such tables are made: ``(y, cells)``
    from the top, a cell for each box the line goes through. None when the lines of the boxes do not stand side by side."""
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


def _across(cells, h) -> set[int]:
    """The boxes (their ids) of one printed line that share a word: a ruling between them goes through it, not past its end."""
    out: set[int] = set()
    cells = sorted(cells, key=lambda cell: cell[0].left)
    for (box, before), (after, ws) in zip(cells, cells[1:]):
        left, right = max(w.bbox[2] for w in before), min(w.bbox[0] for w in ws)
        if right - left <= NEAR * h and max(left - box.right, after.left - right) > NEAR * h:
            out |= {id(box), id(after)}
    return out


def _joined(rows, h):
    """``rows`` of ``_printed_lines`` as ``(first y, last y, cells)``, a cell with its lines. The lines one language has in a
    box are one name and so one cell, with its unit or year: the header has a row for each language, not for each line. Cells
    of their own are the numbers or signs of a line of such, a line in both languages that stands apart, one that runs on
    into the box beside it, through the ruling or under its end, and one across a ruling from the line above it, which only a
    column without a box of its own can have."""
    steps = []
    for (y, before), (z, cells) in zip(rows, rows[1:]):
        above = {id(box): ws for box, ws in before}
        steps += [z - y for box, ws in cells if _language(ws) * _language(above.get(id(box), [])) > 0]
    near = APART * median(steps) if steps else 0.0
    joined: list[list] = []  # [first y, last y, cells], a cell as (box, its lines)
    closed: set[int] = set()  # cells (the ids of their lines) that no line goes on with
    for y, cells in rows:
        placed = len(joined)
        named = [(box, ws) for box, ws in cells if ws]
        across = _across(named, h)
        signs = {id(box) for box, ws in named if not any(len(re.findall(r"[^\W\d_]", w.text)) >= 3 for w in ws)}
        if len(named) < 3 or 2 * len(signs) <= len(named):
            signs = set()

        def room(box):
            """The first of the rows from which on nothing stands over the box's columns."""
            columns, free = set(range(box.first, box.end)), placed
            while free and not any(columns & set(range(b.first, b.end)) for b, lines in joined[free - 1][2] if lines):
                free -= 1
            return free

        level = max((room(box) for box, _ in named if id(box) in signs), default=0)
        for box, ws in named:
            free = room(box)
            above = next((lines for b, lines in joined[free - 1][2] if b is box and lines), None) if free else None
            if (above and id(above) not in closed and id(box) not in across | signs
                    and median(map(_y, ws)) < min(box.bottom, box.parted) and _language(ws) * _language(sum(above, [])) >= 0
                    and not any(median(map(_y, above[-1])) < v < y for v in box.levels)
                    and (_both(ws) == _both(above[-1]) or y - median(map(_y, above[-1])) <= near)):
                above.append(ws)  # the name goes on, whatever the names beside it do; what stands under the box's foot is no part of it
                continue
            same = [r for r in range(free, placed) if _language(ws) * sum(_language(sum(lines, [])) for _, lines in joined[r][2]) > 0]
            at = level if id(box) in signs else same[-1] if same else placed - 1 if free < placed else placed
            if at == len(joined):
                joined.append([y, y, []])
            joined[at][2].append((box, lines := [ws]))
            if id(box) in signs:
                closed.add(id(lines))
        if len(joined) == placed:
            joined[-1][1] = y
        joined[-1][2].extend((box, []) for box, ws in cells if not ws)
    out = []
    for y, z, cells in joined:
        taken = {k for box, lines in cells if lines for k in range(box.first, box.end)}
        empty = {id(box): (box, []) for box, lines in cells if not lines and not taken & set(range(box.first, box.end))}
        out.append((y, z, [(box, lines) for box, lines in cells if lines] + list(empty.values())))
    return out


def _mixed(words, printed, h, lowest) -> bool:
    """Whether the words of a cell are names of two columns: some stand in a printed box and others beside it, or two parts in
    one language stand far apart on a line. The latter only right over the figures (``lowest``): a group's name can be spread."""
    words = [w for w in words if any(c.isalnum() for c in w.text)]
    for box in printed:
        if any(box.left < _x(w) < box.right and box.top < _y(w) < box.bottom for w in words) and any(
            not box.left - NEAR * h <= _x(w) <= box.right + NEAR * h for w in words
        ):
            return True
    parts = [_phrases(line, h) for line in _lines(words, h)] if lowest else []
    return any(_language(a) * _language(b) > 0 for line in parts for a, b in zip(line, line[1:]))


def _phrases(words, h):
    """The words of a title line, cut where they stand far apart."""
    phrases: list[list] = []
    reach = 0.0
    for w in sorted(words, key=lambda w: w.bbox[0]):
        if phrases and w.bbox[0] - reach <= PHRASES * h:
            phrases[-1].append(w)
        else:
            phrases.append([w])
        reach = max(reach, w.bbox[2])
    return phrases


def _language(words) -> int:
    text = "".join(w.text for w in words)
    hebrew, latin = len(re.findall("[א-ת]", text)), len(re.findall("[A-Za-z]", text))
    return (hebrew > latin) - (latin > hebrew)


def _both(words) -> bool:
    """Whether the words are in two languages: a word of three letters or more in each."""
    text = " ".join(w.text for w in words)
    return bool(re.search("[א-ת]{3}", text) and re.search("[A-Za-z]{3}", text))


def _title(words, edges, h, both):
    """A line above the header, as (first, end, words). One phrase is the table's title and stands over all its columns;
    where the titles are given in two languages (``both``), it is one of a pair and keeps to the cell it stands at. Of several, the outer two are captions at the table's edges (the title in each of two languages), each in the cell it
    stands at; what is printed between them does so too where they are in two languages, or else stands over the columns in between."""
    n = len(edges) - 1
    phrases = _phrases(words, h)
    if len(phrases) == 1 and both:
        middle = (phrases[0][0].bbox[0] + max(w.bbox[2] for w in words)) / 2
        at = min(n - 1, max(0, bisect_right(edges, middle) - 1))
        return [(k, k + 1, words if k == at else []) for k in range(n)]
    if len(phrases) == 1:
        return [(0, n, words)]
    inner = [w for phrase in phrases[1:-1] for w in phrase]
    if inner and n > 2 and both:  # a number or a word between the two titles: the cell it stands at has it
        middle = (min(w.bbox[0] for w in inner) + max(w.bbox[2] for w in inner)) / 2
        at = min(n - 2, max(1, bisect_right(edges, middle) - 1))
        between = [(k, k + 1, inner if k == at else []) for k in range(1, n - 1)]
    else:
        between = [(1, n - 1, inner)] if inner else [(k, k + 1, []) for k in range(1, n - 1)]
    return [(0, 1, phrases[0]), *between, (n - 1, n, phrases[-1])]


def recover(table: TableRows, gray, rtl: bool, others=()) -> TableRows | None:
    """The table with the header its printed boxes give, or None. Fine rulings can have gaps: a second look makes them wider."""
    for wider in (1, 2):
        if (found := _recover(table, gray, rtl, others, wider)) is not None:
            return found
    return None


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
    below: list[list] = [[] for _ in range(n)]
    for row in table.rows[cut:]:
        for k, cell in enumerate(row):
            below[n - 1 - k if rtl else k].extend(w for piece in cell for w in piece.words)
    figures = [[w for w in column if _number(w.text)] for column in below]
    naming = {k for k, column in enumerate(below) if sum(bool(re.search(r"[^\W\d_]{2}", w.text)) for w in column) >= WORDS * len(column)}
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
    marked = _boxes(gray, h, median(map(_y, first)), wider)
    for box in marked:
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
    # Bands above them over every column, the rows' names too, hold the table's title: what stands outside the table stays there.
    inside = {id(w) for row in above for w in row}
    for box in sorted((box for box in boxes if (box.first, box.end) == (0, n) and box.bottom < foot - NEAR * h), key=lambda box: box.top):
        ws = [w for w in texts if box.left < _x(w) < box.right and box.top < _y(w) < box.bottom]
        if ws and not any(id(w) in inside for w in ws) and not any(x.top < box.top for x in boxes if x is not box):
            boxes.remove(box)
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
                           levels[b] if b < len(levels) else foot, k, k + 1, levels=tuple(levels[r + 1 : b]) if k in counted - naming else ())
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

    # A column was missed, or its box: with the names of two columns in one cell the header is no better. Codes and names of
    # rows that the table has in one column are parted later.
    column = {id(w): k for row in table.rows[:cut] for k, cell in enumerate(row) for piece in cell for w in piece.words}
    for _, _, box in starts:
        one = box.end - box.first == 1
        came_from = {column.get(id(w)) for w in box.words}
        if one and box.first in naming & {0, n - 1} and len(came_from) == 1 and None not in came_from:
            continue
        if _mixed(box.words, marked, h, one or abs(box.bottom - foot) <= NEAR * h):
            return None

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

    both = any(_language(ends[0]) * _language(ends[-1]) < 0 for ends in (_phrases(row, h) for row in titles))
    for row in titles:
        put([(a, b, 1, _lines(ws, h), None) for a, b, ws in _title(row, edges, h, both)],
            min(w.bbox[1] for w in row), max(w.bbox[3] for w in row))
    printed = []
    if _two_languages([box.words for _, _, box in starts], h):
        printed = _printed_lines([box for _, _, box in starts], h)
        if printed is None:
            return None  # the lines of the two languages would run together
        printed = _joined(printed, h)
    middles = [(a + b) / 2 for (_, a, _), (b, _, _) in zip(printed, printed[1:])]
    edge = [min(head, printed[0][0] - h / 2), *middles, max(foot, printed[-1][1] + h / 2)] if printed else []
    for (_, _, cells), top, bottom in zip(printed, edge, edge[1:]):
        items = [(box.first, box.end, 1, lines, None) for box, lines in cells]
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
