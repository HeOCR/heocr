"""Columns of running text that the page's rows leave undecided.

``columns`` finds side-by-side text from the wide gaps of each row. Narrow columns ("key figures" of a report, three or four
beside each other) stand closer than that, and columns of different lengths, or with a line above one of them, stay undecided;
they were then read line by line across. This module looks at the rows that nothing else explained, for strips free of ink over
several rows, and takes the text between them as columns only when it is running text:

- each column's lines start at one edge (the right one in a right-to-left page);
- its lines break because the next word had no room before the next column. The lines of a list, names beside their roles, or a
  table's short cells end before that.

Columns of very different widths are left as they are: notes in a margin belong beside their lines.
"""

from __future__ import annotations

import statistics
from dataclasses import dataclass

from heocr.pdf.lines import Atom, visual_words

MIN_ROWS = 4
STRIP = 0.8  # line heights: the least width of a strip between two columns
WIDTHS = 0.5  # the narrowest column is at least this share of the widest
EDGE = 0.4  # line heights: a line starts at its column's edge when it is this close
ALIGNED = 0.8  # share of a column's lines that do
WRAPPED = 0.7  # share of a column's line breaks where the next word had no room
MIN_BREAKS = 3  # line breaks that show a column to be running text
GUTTER = 3.0  # line heights: the widest usual space between columns; a line with more room than that beside it was not full
LETTERS = 0.5  # share of a column's words that have a letter: rows of figures are a table's
NARROW = 5.0  # line heights: the narrowest column of running text (letters one under the other are a turned word)
MIN_COLUMNS = 2  # columns that show it by themselves
LARGER = 1.2  # a row this much larger than the one above it opens the next group of columns (a figure over its text)
APART = 0.5  # line heights over the usual gap: a line alone this far below the columns is not theirs
FAR = 2.5  # line heights: nor is anything this far


@dataclass
class _Piece:
    """The words of one row inside one column."""

    words: list[list[Atom]]  # left to right

    def __post_init__(self):
        ink = [a for word in self.words for a in word]
        self.left, self.right = min(a.x0 for a in ink), max(a.x1 for a in ink)
        self.height = statistics.median(a.height for a in ink)


class _Line:
    def __init__(self, row):
        self.row = row
        self.words = [w for w in visual_words(row.atoms) if w]
        self.spans = [(min(a.x0 for a in w), max(a.x1 for a in w)) for w in self.words]
        self.height = statistics.median(a.height for w in self.words for a in w) if self.words else 0.0


def find(rows, blocked: set[int], rtl: bool) -> list[tuple[int, int, list[list[Atom]]]]:
    """(first row, last row, each column's atoms in reading order) of every group of columns outside the ``blocked`` rows."""
    lines = [_Line(row) for row in rows]
    out = []
    i = 0
    while i < len(rows):
        found = None if i in blocked or not lines[i].words else _group(lines, i, blocked, rtl)
        if found is None:
            i += 1
            continue
        end, bands = found
        out.append((i, end, bands))
        i = end + 1
    return out


def _group(lines, start, blocked, rtl):
    """The columns that begin at row ``start``: as many as hold over enough rows."""
    extents: dict[int, tuple[int, list[tuple[float, float]]]] = {}
    height = lines[start].height
    gaps: list[float] = []
    for end in range(start, len(lines)):
        if end in blocked or not lines[end].words:
            break
        if end > start:
            gap = lines[end].row.top - lines[end - 1].row.bottom
            usual = statistics.median(gaps) if gaps else gap
            if gap > FAR * height or (end - start >= 2 and _opens(lines, start, end, gap - usual)):
                break
            gaps.append(gap)
            height = statistics.median(line.height for line in lines[start:end + 1])
        strips = _strips(lines[start:end + 1], STRIP * height)
        if not strips:
            break
        for count in range(1, len(strips) + 1):
            extents[count] = (end, strips)
    for count in sorted(extents, reverse=True):
        end, strips = extents[count]
        if len(strips) != count:
            continue
        while end - start + 1 >= MIN_ROWS:
            columns = _columns(lines[start:end + 1], strips)
            if _running(columns, strips, rtl):
                order = range(count, -1, -1) if rtl else range(count + 1)
                return end, [_atoms(lines[start:end + 1], strips, k) for k in order]
            if sum(1 for column in columns if column[-1] is not None) > 1:
                break
            end -= 1  # a last line in one column only may be the text below the columns
    return None


def _opens(lines, start, end, extra) -> bool:
    """Whether row ``end`` opens the next group: larger than the row above it, or apart from it with one line only."""
    above, line = lines[end - 1], lines[end]
    body = statistics.median(x.height for x in lines[start:end])
    if line.height >= LARGER * above.height and line.height >= LARGER * body:
        return True
    return extra > APART * body and not line.row.multi


def _strips(lines, width) -> list[tuple[float, float]]:
    spans = sorted(span for line in lines for span in line.spans)
    reach, out = spans[0][1], []
    for x0, x1 in spans[1:]:
        if x0 - reach >= width:
            out.append((reach, x0))
        reach = max(reach, x1)
    return out


def _band(x0, x1, strips) -> int:
    centre = (x0 + x1) / 2
    return sum(1 for a, b in strips if (a + b) / 2 < centre)


def _columns(lines, strips) -> list[list[_Piece | None]]:
    out = [[None] * len(lines) for _ in range(len(strips) + 1)]
    for n, line in enumerate(lines):
        words = [[] for _ in out]
        for word, span in zip(line.words, line.spans):
            words[_band(*span, strips)].append(word)
        for k, own in enumerate(words):
            if own:
                out[k][n] = _Piece(own)
    return out


def _atoms(lines, strips, k) -> list[Atom]:
    return [a for line in lines for a in line.row.atoms if _band(a.x0, a.x1, strips) == k]


def _running(columns, strips, rtl) -> bool:
    shown = 0
    widths = []
    for k, column in enumerate(columns):
        pieces = [p for p in column if p is not None]
        if len(pieces) < 2:
            return False
        left, right = min(p.left for p in pieces), max(p.right for p in pieces)
        widths.append(right - left)
        words = [word for p in pieces for word in p.words]
        if sum(any(ch.isalpha() for a in word for ch in a.text) for word in words) < LETTERS * len(words):
            return False
        edge = statistics.median(p.right if rtl else p.left for p in pieces)
        height = statistics.median(p.height for p in pieces)
        if right - left < NARROW * height:
            return False
        if sum(abs((p.right if rtl else p.left) - edge) <= EDGE * height for p in pieces) < ALIGNED * len(pieces):
            return False
        # A column can be a little wider than its longest line, up to the usual space before the next column.
        if rtl and k > 0:
            left = min(left, strips[k - 1][0] + GUTTER * height)
        elif not rtl and k < len(strips):
            right = max(right, strips[k][1] - GUTTER * height)
        breaks = full = 0
        for a, b in zip(pieces, pieces[1:]):
            if max(a.height, b.height) >= LARGER * min(a.height, b.height):
                continue  # a figure or a heading over the text
            word = b.words[-1] if rtl else b.words[0]
            needed = max(x.x1 for x in word) - min(x.x0 for x in word) + 0.25 * height
            room = a.left - left if rtl else right - a.right
            breaks += 1
            full += needed > room
        if breaks >= MIN_BREAKS:
            if full < WRAPPED * breaks:
                return False
            shown += 1
    return shown >= MIN_COLUMNS and min(widths) >= WIDTHS * max(widths)
