"""Tables on photos whose cells have several lines and whose rows stand apart by white space only.

Read line by line across the page, the lines of such cells get mixed. The rows are bands of text with more white between them than
between two lines of a cell, and the columns are free of ink all through these bands.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass
from statistics import median

TALL = 2.5  # line heights: taller boxes are pictures or page titles and no cells
SHRUNK = 0.15  # of a box's height left out at its top and bottom: boxes on photos are a little large
WIDE = (0.8, 0.4)  # line heights between two columns, at least; the narrower strip where columns that lean leave no wider one
LEANS = [0.0125 * k for k in range(-8, 9)]  # how far a table's columns can lean beside the page's lean
CROSS = 12  # one in so many boxes can reach over the strip between two columns: pieces joined there are cut between two words
LEAST = 0.5  # line heights of white between two rows, at least
APART = 1.35  # the white between two rows is this many times that between a cell's lines, at least
CLEAR = 1.2  # ... and this many times the widest white right across a row
MOST = 0.5  # of the text that keeps to its columns, above and below too, a table has at least
PARAGRAPH = 0.85  # a step from one line of a cell to the next this near to that between two rows is a paragraph's ...
OPEN = 0.25  # ... and there are at most so many to a row
FAR = 3.5  # line heights between two rows, at most: a page's foot is farther from its text
ROWS = 3  # rows of a table; with two, there are three columns whose cells all have several lines
TALLEST = 20  # lines in a cell, at most: more are running text
SAME = 0.5  # two boxes stand side by side when they share this much of the lower one's height
LONE = 0.34  # of the rows, at most, have text in one column only
REACHES = 0.5  # line heights a box reaches over a strip to be in both columns
GAP = 0.4  # ... and the gap between its words there
OWN = 0.17  # of the rows with cells of several lines, at most, look like rows of their own set closely
UNEVEN = 0.5  # of the rows with cells of several lines, at least, have cells of different numbers of lines
_AMOUNT = re.compile(r"[₪$€+−()-]*\s*[.,]?\d[\d.,:/−–-]*\s*[%₪$€()]*")


@dataclass
class Banded:
    rows: list  # for each row its cells from left to right, each a list of boxes from top to bottom

    @property
    def boxes(self):
        return [box for row in self.rows for cell in row for box in cell]


def find(boxes, lean: float = 0.0) -> list[Banded]:
    """The tables among boxes ``[x0, y0, x1, y1, item]`` of text lines in level rows. ``lean``: as in ``pieces.Level``."""
    if len(boxes) < 2 * ROWS:
        return []
    height = median(box[3] - box[1] for box in boxes)
    boxes = [box for box in boxes if box[3] - box[1] <= TALL * height]
    strips, gaps = _strips(boxes)
    best, most, seen = [], 0.0, set()
    for least in sorted({math.floor(10 * gap / height) / 10 for gap in gaps if gap >= LEAST * height}):
        cuts = tuple(gap >= least * height for gap in gaps)
        if cuts in seen:
            continue
        seen.add(cuts)
        bands, between, inside = [list(strips[0])], [], [0.0]
        for strip, gap in zip(strips[1:], gaps):
            if gap >= least * height:
                bands.append(list(strip))
                between.append(gap)
                inside.append(0.0)
            else:
                bands[-1] += strip
                inside[-1] = max(inside[-1], gap)
        stacked = [_stacked(band) for band in bands]
        found, start = [], 0
        while start < len(bands) - 1:
            table = _from(bands, between, inside, stacked, start, height, lean)
            if table is None:
                start += 1
            else:
                found.append(table)
                start += len(table.rows)
        held = sum(len(table.boxes) for table in found)
        if held > most:
            best, most = found, held
    return best


def _from(bands, between, inside, stacked, start: int, height: float, lean: float) -> Banded | None:
    """The longest table that begins with a band."""
    if len(bands[start]) < 2:
        return None
    # What can be told without the columns, and only gets worse with every band.
    farthest, least, most = start + 1, math.inf, inside[start]
    while farthest < len(bands):
        least, most = min(least, between[farthest - 1]), max(most, inside[farthest])
        if between[farthest - 1] > FAR * height or least < CLEAR * most:
            break
        farthest += 1
    lasts = [last for last in range(start + 2, farthest + 1) if len(bands[last - 1]) >= 2 and sum(stacked[start:last]) >= max(2, LONE * (last - start))]
    if not lasts:
        return None
    best = None
    for wide in WIDE:
        for more in sorted(LEANS, key=abs):
            for last in reversed(lasts):
                if best and last - start <= len(best.rows):
                    break
                joined = sum(len(band) for band in bands[start:last]) // CROSS
                rows = _cells(bands[start:last], wide * height, lean + more, joined)
                if (rows is not None and _is_table(rows, between[start:last - 1], max(inside[start:last]), height)
                        and _most(bands, start, last, _edges(bands[start:last], wide * height, lean + more, joined), height, lean + more)
                        and all(_cells(bands[start:k], wide * height, lean + more, joined) is not None for k in range(start + 2, last))):
                    best = Banded(rows)
                    break
        if best:
            return best
    return None


def _most(bands, start: int, last: int, edges, height: float, lean: float) -> bool:
    """Whether a table is most of the text that keeps to its columns: else they are columns of the page that go on above and below."""
    around = 0
    for further in (range(start - 1, -1, -1), range(last, len(bands))):
        for k in further:
            sides, over = set(), 0
            for box in bands[k]:
                shift = lean * (box[1] + box[3]) / 2
                over += any(box[0] + shift + REACHES * height < edge < box[2] + shift - REACHES * height for edge in edges)
                sides.add(sum(edge < (box[0] + box[2]) / 2 + shift for edge in edges))
            if len(sides) < 2 or over * CROSS > len(bands[k]):
                break
            around += len(bands[k])
    held = sum(len(band) for band in bands[start:last])
    return held >= MOST * (held + around)


def _strips(boxes):
    """The boxes between the white strips right across the page, and how high these strips are."""
    strips, gaps, reach = [], [], 0.0
    for box in sorted(boxes, key=lambda b: b[1] + SHRUNK * (b[3] - b[1])):
        top, bottom = box[1] + SHRUNK * (box[3] - box[1]), box[3] - SHRUNK * (box[3] - box[1])
        if strips and top <= reach:
            strips[-1].append(box)
            reach = max(reach, bottom)
        else:
            if strips:
                gaps.append(top - reach)
            strips.append([box])
            reach = bottom
    return strips, gaps


def _stacked(band) -> bool:
    """Whether one text stands under another in a band."""
    return any(not _side_by_side(a, b) for k, a in enumerate(band) for b in band[:k])


def _side_by_side(a, b) -> bool:
    return min(a[3], b[3]) - max(a[1], b[1]) >= SAME * min(a[3] - a[1], b[3] - b[1])


def _edges(bands, wide: float, lean: float, joined: int) -> list[float]:
    """The middles of the strips between columns that run through all bands. ``joined``: how many boxes can reach over one."""
    spans = []
    for band in bands:
        for box in band:
            shift = lean * (box[1] + box[3]) / 2
            spans.append((box[0] + shift, box[2] + shift))
    marks = sorted([(x0, 1) for x0, _ in spans] + [(x1, -1) for _, x1 in spans])
    over, edges, since = 0, [], None
    for x, step in marks:
        if since is not None and (step > 0 and over == since[1]):
            if x - since[0] >= wide:
                edges.append((since[0] + x) / 2)
            since = None
        over += step
        if step < 0 and over <= joined:
            since = x, over
    return [edge for edge in edges if any(x1 <= edge for _, x1 in spans) and any(x0 >= edge for x0, _ in spans)]


def _cells(bands, wide: float, lean: float, joined: int):
    """The bands cut into columns, or None where no strip runs through all of them or two texts stand side by side in one column."""
    edges = _edges(bands, wide, lean, joined)
    if not edges:
        return None
    rows = []
    for band in bands:
        cells = [[] for _ in range(len(edges) + 1)]
        for box in sorted(band, key=lambda b: b[1] + b[3]):
            shift = lean * (box[1] + box[3]) / 2
            parts = _cut(box, [edge - shift for edge in edges])
            if parts is None:
                return None
            for part in parts:
                cell = cells[sum(edge < (part[0] + part[2]) / 2 + shift for edge in edges)]
                if cell and _side_by_side(cell[-1], part):
                    return None
                cell.append(part)
        rows.append(cells)
    return rows


def _cut(box, edges):
    """A box, or its two parts where it reaches over an edge between two columns, or None where no gap between words is there."""
    crossed = [edge for edge in edges if box[0] + REACHES * (box[3] - box[1]) < edge < box[2] - REACHES * (box[3] - box[1])]
    if not crossed:
        return [box]
    words = sorted(box[4].words, key=lambda word: word.bbox[0])
    if len(crossed) > 1 or len(words) < 2:
        return None
    gaps = [b.bbox[0] - a.bbox[2] for a, b in zip(words, words[1:])]
    k = min(range(len(gaps)), key=lambda k: abs((words[k].bbox[2] + words[k + 1].bbox[0]) / 2 - crossed[0]))
    if gaps[k] < GAP * (box[3] - box[1]) or not words[k].bbox[2] - (box[3] - box[1]) < crossed[0] < words[k + 1].bbox[0] + (box[3] - box[1]):
        return None
    parts = []
    for held in (words[:k + 1], words[k + 1:]):
        inside = {id(word) for word in held}
        parts.append([min(w.bbox[0] for w in held), box[1], max(w.bbox[2] for w in held), box[3], box[4], [w for w in box[4].words if id(w) in inside]])
    return parts


def _is_table(rows, between, inside: float, height: float) -> bool:
    if min(between) < CLEAR * inside or max(between) > FAR * height:
        return False
    count = len(rows)
    lines = [[len(cell) for cell in row if cell] for row in rows]
    if max(max(row, default=0) for row in lines) > TALLEST or len(lines[0]) < 2 or len(lines[-1]) < 2 or sum(len(row) < 2 for row in lines) > LONE * count:
        return False
    if count < ROWS and not (count == 2 and all(len(row) >= 3 and min(row) >= 2 for row in lines)):
        return False
    if len(rows[0]) == 2 and any(all(len(row[side]) <= 1 for row in rows) for side in (0, 1)):
        return False  # a list: numbers or names of one line, each beside its text
    several = [k for k, row in enumerate(lines) if len(row) >= 2 and max(row) >= 2]
    if len(several) < 2 or len(several) < LONE * count:
        return False
    if sum(len(set(lines[k])) > 1 for k in several) < UNEVEN * len(several):
        return False  # as many lines in all cells: rows of their own
    if sum(_own_rows(rows[k]) for k in several) > OWN * len(several):
        return False
    pitch = [(b[1] + b[3] - a[1] - a[3]) / 2 for row in rows for cell in row for a, b in zip(cell, cell[1:])]
    apart = [gap + (1 - 2 * SHRUNK) * height for gap in between]
    if sum(step >= PARAGRAPH * median(apart) for step in pitch) > OPEN * count:
        return False  # paragraphs in columns of running text, some of which begin at one height
    return median(apart) >= APART * median(pitch)


def _own_rows(row) -> bool:
    """Whether most columns of amounts in a band have two or more under one another, beside other text: rows of their own, only
    closely set. One column of several is a cell with a list of numbers."""
    boxes = [box for cell in row for box in cell]
    amounts = [sum(bool(_AMOUNT.fullmatch(box[4].text.strip())) and any(other is not box and _side_by_side(box, other) for other in boxes) for box in cell)
               for cell in row]
    return sum(count >= 2 for count in amounts) > 0.5 * sum(count >= 1 for count in amounts)
