"""Word table widths in twips, in the record's logical column order."""

from __future__ import annotations

from heocr import office_switches

import math
import re
import unicodedata
import warnings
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


def _words(text: str):
    # Ignore non-spacing points. A hyphen, slash or underscore already offers
    # a place to wrap. Size the longest word, not the whole phrase or URL.
    plain = "".join(c for c in text if unicodedata.category(c) != "Mn")
    for word in re.finditer(r"[^\W\d_]+", plain):
        yield sum(.35 if c in "ויזןilIjt" else 1. if c in "MWmwש" else .7 for c in word[0])


def layout(rows, *, allow_landscape: bool = True, spreadsheet: bool = False) -> Layout:
    columns = max(sum(span for _, _, span in row) for row in rows)
    samples = [[] for _ in range(columns)]
    numbers = {}
    words = {}
    for row in rows:
        col = 0
        for kind, cell, span in row:
            if kind == "cell" and cell is not None:
                if cell.bbox and span == 1:
                    width = cell.bbox[2] - cell.bbox[0]
                    if math.isfinite(width) and 0 < width < 1e7:
                        samples[col].append(width)
                key = col, span
                if spreadsheet and office_switches.SHEET_WIDTHS:
                    longest = max(_words(cell.text), default=0.)
                    if longest:
                        words[key] = max(words.get(key, 0.), longest)
                for match in _NUMBER.finditer(cell.text):
                    numbers[key] = max(numbers.get(key, 0.), _length(match[0]))
            col += span

    measured = [median(s) if s else 0. for s in samples]
    known = [w for w in measured if w]
    default = median(known) if known else 1.
    weights = [w or default for w in measured]

    def minimum(points, *, prose=True):
        # Space for a few letters even in a column with no numbers. A merged
        # value needs room across its span, not in every column it covers.
        widths = [points * 32 + 2 * _MARGIN] * columns
        lengths = numbers.copy()
        if prose:
            for key, length in words.items():
                lengths[key] = max(lengths.get(key, 0.), length)
        for (start, span), length in sorted(lengths.items(), key=lambda item: item[0][1]):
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
    if words and sum(widths) > available:
        warnings.warn("This spreadsheet does not fit on the Word page. Some words may wrap "
                      "inside a cell. Save as Excel for the full width.", stacklevel=3)
        # Give spare space to prose, keeping the existing numeric minima.
        weights = widths
        widths = minimum(points, prose=False)
    return Layout(_distribute(weights, widths, available), wide, points, True)
