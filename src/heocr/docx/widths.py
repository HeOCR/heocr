"""Word table widths in twips, in the record's logical column order."""

from __future__ import annotations

import math
import re
import unicodedata
from dataclasses import dataclass
from statistics import median

PORTRAIT = 9026  # A4 less two one-inch margins
LANDSCAPE = 13958
# Allow a sign, grouping, decimal, a date or time and a percentage.
_NUMBER = re.compile(r"(?<!\d)[+−-]?\d(?:[.,:/–-]?\d){0,17}%?(?!\d)")
_MARGIN = 45


@dataclass(frozen=True)
class Layout:
    widths: list[int]
    landscape: bool = False
    points: int = 12
    fixed: bool = False

    def properties(self) -> str:
        if not self.fixed:
            return '<w:tblW w:w="0" w:type="auto"/>'
        return (
            f'<w:tblW w:w="{sum(self.widths)}" w:type="dxa"/><w:tblLayout w:type="fixed"/>'
            f'<w:tblCellMar><w:left w:w="{_MARGIN}" w:type="dxa"/><w:right w:w="{_MARGIN}" w:type="dxa"/></w:tblCellMar>'
        )


def _length(token: str) -> float:
    # Arial tabular digits are about .56 em. Leave room for rounding and fallback fonts.
    return sum(.6 if c.isdigit() else 1 if c == "%" else .36 if c in ".,:/" else .65 for c in token)


def _word_length(word: str) -> float:
    # Approximate Arial advances, ignoring combining marks. The digit floor
    # below still applies even when there is no room for every word.
    if not any(c.isalpha() or c in "₪$€£" for c in word):
        return 0.
    return sum(.30 if c in "ויil.,:!|'״" else .85 if c in "MWwm₪" else .57
               for c in word if not unicodedata.category(c).startswith(("M", "C")))


def numeric(text: str) -> bool:
    return _NUMBER.fullmatch(text.strip()) is not None


def _distribute(weights: list[float], minimum: list[int], available: int) -> list[int]:
    """Scale the measured widths, pinning narrow columns at their minimum as needed."""
    if sum(minimum) > available:
        weights, minimum = list(map(float, minimum)), [0] * len(weights)
    low, high = 0., available / sum(weights)
    for _ in range(24):
        scale = (low + high) / 2
        if sum(max(m, w * scale) for m, w in zip(minimum, weights)) <= available:
            low = scale
        else:
            high = scale
    widths = [max(1, m, int(w * low)) for m, w in zip(minimum, weights)]
    spare = available - sum(widths)
    for i in sorted(range(len(weights)), key=lambda i: weights[i] * low - widths[i], reverse=True)[:max(0, spare)]:
        widths[i] += 1
    return widths


def layout(rows, *, allow_landscape: bool = True) -> Layout:
    columns = max(sum(span for _, _, span in row) for row in rows)
    samples = [[] for _ in range(columns)]
    numbers = {}
    words = [0.] * columns
    for row in rows:
        col = 0
        for kind, cell, span in row:
            if kind == "cell" and cell is not None:
                if cell.bbox and span == 1:
                    width = cell.bbox[2] - cell.bbox[0]
                    if math.isfinite(width) and 0 < width < 1e7:
                        samples[col].append(width)
                        for word in re.split(r"[\s/–-]+", cell.text):
                            words[col] = max(words[col], _word_length(word))
                for match in _NUMBER.finditer(cell.text):
                    key = col, span
                    numbers[key] = max(numbers.get(key, 0.), _length(match[0]))
            col += span

    measured = [median(s) if s else 0. for s in samples]
    known = [w for w in measured if w]
    default = median(known) if known else 1.
    weights = [w or default for w in measured]

    def minimum(points):
        # Space for a few letters even in a column with no numbers. A merged
        # value needs room across its span, not in every column it covers.
        widths = [points * 32 + 2 * _MARGIN] * columns
        for (start, span), length in sorted(numbers.items(), key=lambda item: item[0][1]):
            need = math.ceil(points * 20 * length) + 2 * _MARGIN + 32
            deficit = need - sum(widths[start:start + span])
            if deficit > 0:
                for i in range(start, start + span):
                    widths[i] += math.ceil(deficit / span)
        return widths

    widths = minimum(12)
    # A ruled grid can differ by a pixel between otherwise equal columns.
    # Keep automatic layout when equal shares already leave room for digits.
    equal = max(weights) <= min(weights) * 1.01
    if equal and columns < 12 and max(widths) + 126 <= PORTRAIT // columns:
        return Layout([PORTRAIT // columns] * columns)
    wide = allow_landscape and (columns >= 12 or sum(widths) > PORTRAIT)
    available = LANDSCAPE if wide else PORTRAIT
    points = 12
    while points > 7 and sum(widths) > available:
        points -= 1
        widths = minimum(points)
    # Word fit must never turn a small table sideways or shrink its type.
    floors = [max(w, math.ceil(points * 20 * length) + 2 * _MARGIN + 32)
              for w, length in zip(widths, words)]
    if sum(floors) <= available:
        widths = floors
    return Layout(_distribute(weights, widths, available), wide, points, True)
