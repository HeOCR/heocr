"""Small lists inside a column of text, on scanned pages whose false table was dropped (``heocr.pdf.across_columns``).

Notices in two columns often hold a short list: a kind and a number on each line, two or four cells side by side. The
finder that boxed both columns as one table saw such a list, but took the text around it too. Here each text column is
looked at alone: lines that follow each other and leave the same white strip free are the rows of a list.

The page is read and put in order without the lists. Only then do a list's lines become a table, where they stand, so
the text around it and its order stay as they were.
"""

from __future__ import annotations

import re
from dataclasses import replace
from statistics import median

from heocr.pdf.ocrrows import Piece, TableRows

MIDDLE = (0.35, 0.65)  # the gap between the two text columns is looked for in this part of the page's width ...
CROSSING = 0.03  # ... and at most this share of the words may cross it
MIN_ROWS = 3
# The rest is in heights of a word.
SAME_ROW = 0.45  # words of one printed line have their middles this close
WIDE = 1.0  # a strip between two cells is wider than this ...
SHARED = 0.6  # ... and what of it is free in all rows is wider than this
NARROW = 0.45  # a long cell may leave less, if its row stands like the others (``_in_line``)
EDGE = 0.4  # cells that begin at one place differ by less
NEXT_ROW = 3.4  # the next row's middle is nearer than this
MARK_WIDTH = 1.3  # a first column narrower than this holds marks, not cells
PITCH = 1.6  # a row stands at most this many times the usual distance from the one before it ...
CLOSE_PITCH = 1.25  # ... and at most this many times, where only its place speaks for it
EVEN = 1.5  # the strip is this many times wider than the spaces between words, or the lines are justified text
MARKED = 0.6  # a list whose lines are numbered or lettered, at least this share of them, is no table
_LETTER = re.compile(r"[^\w]*(?:[א-ת]{1,2}|[a-z])[^\w]*|[^\w]+")
_NUMBER = re.compile(r"[^\w]*(\d{1,3})[^\w]*")
_DOTTED = re.compile(r"[(\[]?\w{1,2}[.)\]]+|[.)\]]+\w{1,2}[(\[]?")
_LEADERS = re.compile(r"[.…·]{4,}")


def _middle(word) -> float:
    return (word.bbox[1] + word.bbox[3]) / 2


def _center(word) -> float:
    return (word.bbox[0] + word.bbox[2]) / 2


class _Row:
    """One printed line of a text column: its words from left to right, and the white between them."""

    def __init__(self, words):
        self.words = sorted(words, key=lambda word: word.bbox[0])
        self.y = median(map(_middle, words))
        self.left, self.right = self.words[0].bbox[0], max(word.bbox[2] for word in words)
        self.leaders = bool(_LEADERS.search("".join(word.text for word in self.words)))
        self.gaps, reach = [], self.words[0].bbox[2]
        for word in self.words[1:]:
            if word.bbox[0] > reach:
                self.gaps.append((reach, word.bbox[0]))
            reach = max(reach, word.bbox[2])

    def crossed(self, x: float) -> bool:
        return any(word.bbox[0] < x < word.bbox[2] for word in self.words)

    def ends(self, x: float) -> tuple[float, float] | None:
        """Where the text left of ``x`` and the whole row begin (their right edges)."""
        beyond = [word.bbox[2] for word in self.words if _center(word) < x]
        return (max(beyond), self.right) if beyond else None


def _rows(words, height: float) -> list[_Row]:
    rows: list[list] = []
    for word in sorted(words, key=_middle):
        if rows and abs(_middle(word) - median(map(_middle, rows[-1]))) < SAME_ROW * height:
            rows[-1].append(word)
        else:
            rows.append([word])
    return [_Row(row) for row in rows]


def _width(strip) -> float:
    return strip[1] - strip[0]


def _shared(strip, row: _Row, least: float, height: float):
    """What the row leaves free of the strip, by a gap wider than ``least``; None when that is too little."""
    parts = [(max(strip[0], a), min(strip[1], b)) for a, b in row.gaps if b - a > least * height]
    best = max(parts, key=_width, default=None)
    return best if best is not None and _width(best) > min(SHARED, least) * height else None


def _pitch(run) -> float:
    return median(b.y - a.y for a, b in zip(run, run[1:]))


def _in_line(run, row: _Row, strip, height: float) -> bool:
    """Whether a row with a narrow gap goes with the run: it stands as near, and its cells begin where theirs do."""
    x = sum(strip) / 2
    ends, others = row.ends(x), [e for r in run if (e := r.ends(x)) is not None]
    return (ends is not None and bool(others) and row.y - run[-1].y < CLOSE_PITCH * _pitch(run)
            and all(abs(ends[i] - median(e[i] for e in others)) < EDGE * height for i in (0, 1)))


def _run(rows, start: int, height: float):
    """The rows from ``start`` on that leave one strip free: the row after them, and the strip."""
    strip, end = max(rows[start].gaps, key=_width), start + 1
    while end < len(rows):
        run, row = rows[start:end], rows[end]
        if row.leaders or row.y - run[-1].y >= NEXT_ROW * height or len(run) >= 3 and row.y - run[-1].y >= PITCH * _pitch(run):
            break
        narrower = _shared(strip, row, WIDE, height)
        if narrower is None and len(run) >= 2:
            narrower = _shared(strip, row, NARROW, height)
            narrower = narrower if narrower and _in_line(run, row, narrower, height) else None
        if narrower is None:
            break
        strip, end = narrower, end + 1
    return end, strip


def _further_strips(run, strip, height: float) -> list[tuple[float, float]]:
    """The other strips all rows leave free, for lists of more than two columns."""
    found = []
    for gap in run[0].gaps:
        if _width(gap) <= NARROW * height or gap[0] < strip[1] and gap[1] > strip[0]:
            continue
        common = gap
        for row in run[1:]:
            common = common and _shared(common, row, NARROW, height)
        if common and median(max(_width(g) for g in row.gaps if g[0] < common[1] and g[1] > common[0]) for row in run) > WIDE * height:
            found.append(common)
    return found


def _last_row(run, row: _Row, strips, height: float) -> bool:
    """Whether ``row`` ends a list of several columns and fills only the first ones."""
    strip, *others = strips
    return (bool(others) and not row.leaders and row.y - run[-1].y < CLOSE_PITCH * _pitch(run) and row.left >= sum(strip) / 2
            and abs(row.right - median(r.right for r in run)) < EDGE * height
            and any(_shared(other, row, NARROW, height) for other in others)
            and not any(row.crossed(sum(s) / 2) for s in strips))


def _marks(cells, height: float) -> bool:
    """Whether a list's first column only numbers or letters its lines."""
    texts = ["".join(word.text for word in cell) for cell in cells]
    numbers = [int(match[1]) if (match := _NUMBER.fullmatch(text)) else None for text in texts]
    following = sum(a is not None and b == a + 1 for a, b in zip(numbers, numbers[1:]))
    counted = following and 2 * following >= len(texts) - 1
    marked = sum(bool(_LETTER.fullmatch(text) or _DOTTED.fullmatch(text) or counted and number is not None)
                 for text, number in zip(texts, numbers))
    widths = [max(word.bbox[2] for word in cell) - min(word.bbox[0] for word in cell) for cell in cells]
    return marked >= MARKED * len(texts) or median(widths) <= MARK_WIDTH * height


def _justified(run, strips) -> bool:
    """Whether the strip is no wider than the spaces between the words of a cell: lines of justified text."""
    def on(gap, strip):
        return gap[0] < strip[1] and gap[1] > strip[0]

    spaces = [_width(gap) for row in run for gap in row.gaps if not any(on(gap, strip) for strip in strips)]
    return (len(spaces) >= 2 * len(run)
            and median(_width(gap) for row in run for gap in row.gaps if on(gap, strips[0])) < EVEN * median(spaces))


def _table(run, strips, height: float, owner) -> TableRows | None:
    cuts = sorted(sum(strip) / 2 for strip in strips)
    grid = [[[word for word in row.words if sum(cut < _center(word) for cut in cuts) == c]
             for c in reversed(range(len(cuts) + 1))] for row in run]
    if _marks([row[0] for row in grid if row[0]], height) or _justified(run, strips):
        return None
    rows, lines = [], {}
    for row in grid:
        cells = []
        for cell in row:
            pieces: dict[int, Piece] = {}
            held = {id(word) for word in cell}
            for word in cell:
                line = owner[id(word)]
                lines[id(line)] = line
                pieces.setdefault(id(line), Piece(line, [w for w in line.words if id(w) in held]))
            cells.append(sorted(pieces.values(), key=lambda piece: -piece.bbox[2]))
        rows.append(cells)
    return TableRows(rows, list(lines.values()))


def _lists(words, owner) -> list[TableRows]:
    if not words:
        return []
    height = median(word.bbox[3] - word.bbox[1] for word in words)
    rows, found, at = _rows(words, height), [], 0
    while at < len(rows):
        if rows[at].leaders or not any(_width(gap) > WIDE * height for gap in rows[at].gaps):
            at += 1
            continue
        end, strip = _run(rows, at, height)
        table = None
        if end - at >= MIN_ROWS:
            run = rows[at:end]
            strips = [strip, *_further_strips(run, strip, height)]
            if end < len(rows) and _last_row(run, rows[end], strips, height):
                run, end = rows[at:end + 1], end + 1
            table = _table(run, strips, height, owner)
        if table is not None:
            found.append(table)
        at = end if table is not None else at + 1
    return found


def lists_in_columns(lines, width: float) -> list[TableRows]:
    """The lists in each of the two text columns of a page read from right to left. ``width`` is the page's, in pixels."""
    owner = {id(word): line for line in lines for word in line.words if word.text.strip()}
    words = [word for line in lines for word in line.words if id(word) in owner]
    if not words:
        return []
    places = [width * (MIDDLE[0] + (MIDDLE[1] - MIDDLE[0]) * k / 60) for k in range(61)]
    crossing = [sum(word.bbox[0] < x < word.bbox[2] for word in words) for x in places]
    if min(crossing) > CROSSING * len(words):
        return []
    gap = median(x for x, count in zip(places, crossing) if count == min(crossing))
    found = [table for right in (True, False) for table in _lists([word for word in words if (_center(word) > gap) == right], owner)]
    # A line that goes on outside the list would lose the rest of its words.
    held = [{id(word) for row in table.rows for cell in row for piece in cell for word in piece.words} for table in found]
    return [table for table, ids in zip(found, held)
            if all(id(word) in ids for line in table.lines for word in line.words if word.text.strip())]


def _part(block, lines, first: bool):
    """The block with only these of its lines. Second readings of numbers go with the line they are of."""
    boxes = [line.bbox for line in lines]
    bbox = [edge(box[i] for box in boxes) for i, edge in enumerate((min, min, max, max))]
    checks = dict(block.checks or {})
    if readings := checks.pop("number_readings", None):
        readings = [r for r in readings if (bbox[1] <= (r["bbox"][1] + r["bbox"][3]) / 2 <= bbox[3] if r.get("bbox") else first)]
        checks |= {"number_readings": readings} if readings else {}
    return replace(block, lines=lines, text="\n".join(line.text for line in lines), bbox=bbox, checks=checks or None,
                   flags=list(block.flags), repairs=list(block.repairs) if first else [])


def places_in_text(blocks, first: int, table: TableRows, scale: float) -> list[tuple[int, int]] | None:
    """Where the list's lines stand, as (block, line), when they follow each other in the page's text; else None."""
    boxes = [line.bbox for line in table.lines]
    order = [(b, k, line) for b in range(first, len(blocks)) for k, line in enumerate(blocks[b].lines or [None])]
    held = []
    for n, (_, _, line) in enumerate(order):
        if line is None:
            continue
        x, y = (line.bbox[0] + line.bbox[2]) / 2 * scale, (line.bbox[1] + line.bbox[3]) / 2 * scale
        if any(box[0] <= x <= box[2] and box[1] <= y <= box[3] for box in boxes):
            held.append(n)
    if not held or held[-1] - held[0] != len(held) - 1:
        return None
    used = {order[n][0] for n in held}
    if any(blocks[b].kind != "text" or blocks[b].text != "\n".join(line.text for line in blocks[b].lines) for b in used):
        return None
    return [order[n][:2] for n in held]


def put_list(blocks, places: list[tuple[int, int]], table_block) -> None:
    """Put the table in the place of its lines; what a block holds before and after them stays text."""
    (start, first_line), (end, last_line) = places[0], places[-1]
    before, after = blocks[start].lines[:first_line], blocks[end].lines[last_line + 1:]
    blocks[start:end + 1] = [*([_part(blocks[start], before, True)] if before else []), table_block,
                             *([_part(blocks[end], after, not before)] if after else [])]
