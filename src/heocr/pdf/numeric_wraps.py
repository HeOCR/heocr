"""Names that go on in a second line: the rows of a number sheet are lines of text, and one record can take several."""

from __future__ import annotations

from dataclasses import replace
from math import log
import re
from statistics import median

from heocr.pdf.numeric_grid import _number
from heocr.pdf.ocrrows import TableRows

SPREAD = 1.35  # the steps between records are this many times those between a name's lines (medians), or nothing is joined
LEADING = 2.0  # figure heights: a step between two lines of one name is at most this
LINES = 5  # a name goes on over at most this many lines
MIN_RECORDS = 4  # rows with figures, at least
MIN_WRAPPED = 2  # names that go on, at least: a single one can be a heading, or a note under the table


def _middle(words) -> float:
    return median((w.bbox[1] + w.bbox[3]) / 2 for w in words)


def _words(cells):
    return [w for cell in cells for piece in cell for w in piece.words if any(c.isalnum() for c in w.text)]


def _step(gaps, height: float) -> float:
    """The step below which a line goes on with the line above, or 0 when the steps are not of two kinds."""
    gaps = sorted(g for g in gaps if g > 0)
    if len(gaps) < 3:
        return 0.0
    logs = [log(g) for g in gaps]

    def between(k):
        low, high = logs[:k], logs[k:]
        return k * (len(logs) - k) * (sum(high) / len(high) - sum(low) / len(low)) ** 2

    k = max(range(1, len(gaps)), key=between)
    small, large = gaps[:k], gaps[k:]
    if median(large) < SPREAD * median(small) or small[-1] > LEADING * height:
        return 0.0
    return (small[-1] * large[0]) ** 0.5


def _name_lines(cell, height: float) -> list[list]:
    """The lines of text in a cell, top down: a fitted row can hold two."""
    lines: list[list] = []
    for word in sorted(_words([cell]), key=lambda w: w.bbox[1] + w.bbox[3]):
        if lines and _middle([word]) - _middle(lines[-1]) < 0.6 * height:
            lines[-1].append(word)
        else:
            lines.append([word])
    return lines


def _two_languages(rows) -> bool:
    """Whether the names stand at one edge in Hebrew and at the other in Latin letters. Such tables are made with a row for
    each printed line."""
    def main(column):
        text = " ".join(w.text for row in rows for w in _words([row[column]]))
        hebrew, latin = len(re.findall("[א-ת]", text)), len(re.findall("[A-Za-z]", text))
        return 0 if hebrew + latin < 3 * MIN_RECORDS else 1 if hebrew > latin else -1

    return main(0) * main(-1) < 0


def join(table: TableRows) -> TableRows | None:
    """The sheet with each record in one row, or None. The lines of the names say which rows belong together: within a
    name they are close, between records apart. Where two records stand as close as that, the wide steps set off the parts
    of the sheet, and a close line can be a part's heading: nothing is joined. A cell never takes the figures of two rows."""
    rows, boxes = table.rows, table.cell_boxes
    if not boxes or table.spans or table.rowspans:
        return None
    figures = [w for row in rows for w in _words(row) if _number(w.text)]
    if not figures:
        return None
    height = median(w.bbox[3] - w.bbox[1] for w in figures)
    width = len(rows[0])
    names = [sum(any(c.isalpha() for c in w.text) for row in rows for w in _words([row[c]])) for c in range(width)]
    name = max(range(width), key=names.__getitem__)
    if name not in (0, width - 1) or _two_languages(rows):
        return None  # names stand at the table's edge
    others = [[cell for c, cell in enumerate(row) if c != name] for row in rows]
    holds = [sum(any(_number(w.text) for w in _words([cell])) for cell in rest) for rest in others]
    usual = median([n for n in holds if n] or [0])
    record = [n >= max(1, usual / 2) for n in holds]
    if sum(record) < MIN_RECORDS:
        return None
    edge = [_words([row[name]]) for row in rows]
    named = sum(any(c.isalpha() for w in words for c in w.text) for words in edge)
    if 2 * named < sum(map(bool, edge)):
        return None  # a column of years or codes: there are no names to go on
    first = record.index(True)
    # One entry for each line of a name, from the first record on.
    lines = [(_middle(line), r) for r in range(first, len(rows)) for line in _name_lines(rows[r][name], height)]
    lines.sort()
    step = _step([b[0] - a[0] for a, b in zip(lines, lines[1:])], height)
    if not step:
        return None
    groups: list[list[tuple[float, int]]] = []
    for line in lines:
        if groups and line[0] - groups[-1][-1][0] < step:
            groups[-1].append(line)
        else:
            groups.append([line])
    owner = list(range(len(rows)))
    for group in groups:
        low, high = group[0][0] - 0.6 * height, group[-1][0] + 0.6 * height
        members = {r for _, r in group}
        members |= {r for r in range(first, len(rows)) if holds[r] and (w := _words(others[r])) and low <= _middle(w) <= high}
        span = range(min(members), max(members) + 1)
        if sum(record[r] for r in span) > 1:
            return None
        if len(span) == 1 or len(group) > LINES or not any(record[r] for r in span):
            continue
        own = next(r for r in span if record[r])
        if any(any(_number(w.text) for w in _words([kept])) and any(c.isalnum() or c in "-–—" for p in cell for c in p.text)
               for r in span if r != own for kept, cell in zip(others[own], others[r])):
            continue
        if any(owner[r] != r for r in span):
            return None
        for r in span:
            owner[r] = span[0]
    if len({o for r, o in enumerate(owner) if o != r}) < MIN_WRAPPED:
        return None
    out, places = [], []
    for r in range(len(rows)):
        if owner[r] == r:
            out.append([list(cell) for cell in rows[r]])
            places.append([list(box) for box in boxes[r]])
        else:
            for cell, more, box, below in zip(out[-1], rows[r], places[-1], boxes[r]):
                cell.extend(more)
                box[3] = max(box[3], below[3])
    return replace(table, rows=out, cell_boxes=places)
