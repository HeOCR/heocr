"""Optional header grammar for a single, already accepted dense numeric grid.

Fit in physical left-to-right coordinates. Only reverse the finished intervals
for logical RTL output. Every output piece retains its original line and words.
"""

from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass, replace
import re
from statistics import median

import numpy as np

from heocr.ocr.tesseract import OcrWord
from heocr.pdf.numeric_grid import _rule_runs
from heocr.pdf.ocrrows import Piece, TableRows


def _number(text):
    text = re.sub(r"[\u200e\u200f\u202a-\u202e]", "", text).strip()
    return bool(re.fullmatch(r"[()\d.,%+− –-]+", text) and re.search(r"\d", text))


def _body(rows):
    """Require the same numeric columns in at least two more nearby rows."""
    occupied = []
    for row in rows:
        numbers = set()
        for i, cell in enumerate(row):
            text = "\n".join(piece.text for piece in cell)
            if _number(text) and not re.fullmatch(r"(19|20)\d\d", text.strip()):
                numbers.add(i)
        occupied.append(numbers)
    minimum = max(3, 0.52 * np.quantile(list(map(len, occupied)), 0.85), 0.25 * len(rows[0]))
    for i, cols in enumerate(occupied):
        if len(cols) >= minimum:
            support = sum(len(cols & other) >= max(2, 0.6 * len(cols)) for other in occupied[i + 1 : i + 6])
            if support >= 2:
                return i
    return 0


def _x(word):
    return (word.bbox[0] + word.bbox[2]) / 2


def _label(word):
    return any(c.isalnum() for c in word.text)


def _groups(words, gap):
    spans = []
    for word in sorted(filter(_label, words), key=_x):
        left, _, right, _ = word.bbox
        if spans and left <= spans[-1][1] + gap:
            spans[-1][1] = max(spans[-1][1], right)
        else:
            spans.append([left, right])
    return spans


@dataclass
class _Band:
    words: list[OcrWord]
    y: float
    source: int


@dataclass
class _Interval:
    left: int
    right: int  # exclusive
    lines: list[list[OcrWord]]
    rowspan: int = 1


def _rules(gray, h, edges, start, end):
    left, right = int(edges[0]), int(edges[-1])
    view = gray[max(0, start) : end, max(0, left) : right]
    length = max(round(1.9 * h), (right - left) // 70)
    if view.shape[1] < length:
        return []
    # Count only long horizontal runs, so a dense row of glyphs is not a rule.
    strength = np.empty(len(view))
    for i in range(0, len(view), 128):
        strength[i : i + 128] = _rule_runs(view[i : i + 128] < 195, length).mean(axis=1)
    peaks = np.flatnonzero(strength > 0.15)
    groups = np.split(peaks, np.flatnonzero(np.diff(peaks) > max(2, 0.2 * h)) + 1)
    return [
        (max(0, start) + group[strength[group].argmax()], strength[group].max()) for group in groups if len(group)
    ]


def _cost(lines, i, j, edges, cuts, pitch, h, leaf):
    """Favor centered labels, avoiding cuts through ink or merges across whitespace."""
    words = [w for line in lines for w in line if _label(w)]
    span = j - i
    if not words:
        return float("inf") if span > 1 else cuts[j] + (0 if leaf else 0.49)
    left = min(w.bbox[0] for w in words)
    right = max(w.bbox[2] for w in words)
    off = abs(left + right - edges[i] - edges[j]) / (2 * pitch)
    overflow = max(0, edges[i] - left) + max(0, right - edges[j])
    cost = cuts[j] + 0.7 * overflow / pitch + 0.48 * min(off, 3) + (0 if leaf else 0.6)
    if span == 1:
        return cost
    gaps = max(len(_groups(line, 1.12 * h)) for line in lines) - 1
    cost += 1.85 * gaps + 0.08 * (span - 1) + sum(max(0, -v) for v in cuts[i + 1 : j])
    if leaf:
        # Separate numeric leaf labels are common even without vertical rules.
        if sum(bool(re.search(r"\d", w.text)) for w in words) > 1:
            return float("inf")
        return cost + 1 + 1.35 * (span - 1)
    return cost - 0.5


def _partition(bands, edges, h, gray, lo, hi, *, leaf=False):
    """Minimum-cost tiling of a parent interval. No child may cross its ends."""
    last = len(edges) - 2
    positions = [[min(last, max(0, bisect_right(edges, _x(w)) - 1)) for w in b.words] for b in bands]
    pitch = median(np.diff(edges))
    top, bottom = max(0, int(bands[0].y - 0.78 * h)), int(bands[-1].y + 0.78 * h)
    cuts = [0.0] * len(edges)
    for i in range(lo + 1, hi):
        x, pad = round(edges[i]), round(0.29 * h)
        patch = gray[top:bottom, max(0, x - pad) : x + pad + 1]
        if patch.size:
            vertical = (patch < 160).mean(axis=0).max()
            crossing = sum(w.bbox[0] + 0.14 * h < x < w.bbox[2] - 0.14 * h for b in bands for w in b.words)
            cuts[i] = 1.2 * crossing - 2.4 * max(0, vertical - 0.68)
    best = {hi: (0.0, [])}
    for i in reversed(range(lo, hi)):
        options = []
        for j in range(i + 1, hi + 1):
            lines = [[w for w, k in zip(b.words, pos) if i <= k < j] for b, pos in zip(bands, positions)]
            cost = _cost(lines, i, j, edges, cuts, pitch, h, leaf)
            rest, suffix = best[j]
            options.append((cost + rest, [_Interval(i, j, lines), *suffix]))
        best[i] = min(options, key=lambda option: option[0])
    return best[lo][1]


def _plan(bands, edges, h, gray, end):
    """Find a title prefix and a ruled parent/leaf pair with possible wrapped labels."""
    n = len(edges) - 1
    width = edges[-1] - edges[0]
    groups = [_groups(b.words, 1.45 * h) for b in bands]
    mass = [len({bisect_right(edges, _x(w)) for w in b.words if _label(w)}) for b in bands]
    rules = _rules(gray, h, edges, int(bands[0].y - 2 * h), int(end + h))

    def bar(i):
        y, z = bands[i - 1].y, bands[i].y
        return max((s for p, s in rules if y + 0.12 * h < p < z - 0.12 * h), default=0)

    def centered(spans):
        return len(spans) == 1 and abs(sum(spans[0]) - edges[0] - edges[-1]) < 0.13 * width

    # One centered word could simply be a column name.
    titles = 0
    for spans in groups[:-1]:
        if not centered(spans):
            break
        titles += 1
    if titles < 2:
        titles = 0

    # Leave opposing margin captions and isolated preamble lines as they were.
    start = 0
    while start < len(bands) - 1:
        if start and bar(start) > 0.15:
            break
        spans = groups[start]
        margins = (
            len(spans) >= 2
            and spans[0][0] < edges[0] + 0.10 * width
            and spans[-1][1] > edges[-1] - 0.10 * width
            and any(a[0] - b[1] > 0.27 * width for b, a in zip(spans, spans[1:]))
        )
        if not (
            centered(spans)
            or margins
            or not bands[start].words
            or (len(spans) == 1 and mass[start] < 0.65 * n and start < 3)
        ):
            break
        start += 1
    start = max(start, titles)
    stop = len(bands)
    if stop - start > 2 and mass[-1] < 0.32 * n and bar(stop - 1) > 0.35:
        stop -= 1  # units or a section label below the hierarchy
    cuts = [i for i in range(start + 1, stop) if bar(i) > 0.24]
    if not cuts or stop - start > 9:
        return titles, []
    for i in range(start + 1, stop):
        if bands[i].y - bands[i - 1].y > 2.65 * h and min(mass[i - 1 : i + 1]) >= n * 0.52:
            return titles, []  # a wide blank gutter separates two dense label rows
    limits = [start, *cuts, stop]
    levels = [bands[a:b] for a, b in zip(limits, limits[1:])]
    return titles, levels if max(map(len, levels)) <= 6 else []


def _in_order(words):
    """The words of one printed line as they are read: a name in the line's other language keeps its own direction."""
    letters = [(len(re.findall("[א-ת]", w.text)), len(re.findall("[A-Za-z]", w.text))) for w in words]
    rtl = sum(h for h, _ in letters) > sum(e for _, e in letters)
    turned = {id(w): h < e if rtl else h > e for w, (h, e) in zip(words, letters)}
    neutral = {id(w) for w, (h, e) in zip(words, letters) if h == e}
    ordered = sorted(words, key=_x, reverse=rtl)
    start = 0
    while start < len(ordered):
        if not turned[id(ordered[start])]:
            start += 1
            continue
        end = last = start
        while end < len(ordered) and (turned[id(ordered[end])] or id(ordered[end]) in neutral):
            last = end if turned[id(ordered[end])] else last
            end += 1
        ordered[start : last + 1] = ordered[start : last + 1][::-1]
        start = last + 1
    return ordered


def _pieces(lines, sources):
    result = []
    for words in lines:
        current = None
        for word in _in_order(words):
            line = sources[id(word)]
            if current is None or current.line is not line:
                current = Piece(line, [])
                result.append(current)
            current.words.append(word)
    return result


MISSING_ROWS = 2  # at least, that the printed boxes show and the header does not have


def recover(table: TableRows, gray, rtl: bool, stop, others=()) -> TableRows | None:
    """Return a new grid only when the scan supports a structural change. ``others``: the page's lines outside the table."""
    from heocr.pdf.split_names import join

    found = _levels(table, gray, rtl, stop, others)
    joined = None if stop() else join(found or table, gray)
    return found if joined is None else joined


def _levels(table, gray, rtl, stop, others) -> TableRows | None:
    """The header's rows as the scan shows them.

    The boxes the column names are printed in decide only where they show ``MISSING_ROWS`` more rows than the header has
    without them: names were left out or run together there. One row more can be a title or an empty line."""
    if not table.cell_boxes or len(table.cell_boxes[0]) < 4 or table.spans or table.rowspans or stop():
        return None
    from heocr.pdf import boxed_headers

    found = _by_spacing(table, gray, rtl, stop, others)
    boxed = boxed_headers.recover(table, gray, rtl, others, least=len((found or table).rows) + MISSING_ROWS)
    return found if boxed is None else boxed


def _by_spacing(table, gray, rtl, stop, others) -> TableRows | None:
    """The header as the lines above the table and the gaps between its words give it."""
    from heocr.pdf.headers_above import with_lines_above

    boxes = table.cell_boxes
    if (found := with_lines_above(table, others, rtl)) is not None or stop():
        return found
    cut = _body(table.rows)
    if not 0 < cut <= 14:
        return None
    heights = [
        w.bbox[3] - w.bbox[1]
        for row in table.rows[cut:]
        for cell in row
        for piece in cell
        for w in piece.words
        if _number(w.text)
    ]
    h = median(heights) if heights else 0
    bounds = sorted(boxes[0])
    edges = [b[0] for b in bounds] + [bounds[-1][2]]
    if h < 3 or min(np.diff(edges)) < h:
        return None
    bands = []
    sources = {}
    for i, row in enumerate(table.rows[:cut]):
        words = []
        for cell in row:
            for piece in cell:
                words.extend(piece.words)
                sources.update((id(w), piece.line) for w in piece.words)
        y = median((w.bbox[1] + w.bbox[3]) / 2 for w in words) if words else sum(boxes[i][0][1::2]) / 2
        if bands and y <= bands[-1].y:
            return None
        bands.append(_Band(words, y, i))

    gray = np.asarray(gray)
    n = len(bounds)
    titles, levels = _plan(bands, edges, h, gray, boxes[cut][0][1])
    if not titles and not levels:
        return None
    rows, places, spans, rowspans = [], [], {}, {}

    def append(level, intervals):
        row, points = [], []
        for item in reversed(intervals) if rtl else intervals:
            key = len(rows), len(row)
            if item.right - item.left > 1:
                spans[key] = item.right - item.left
            if item.rowspan > 1:
                rowspans[key] = item.rowspan
            last = levels[-1][-1] if item.rowspan > 1 else level[-1]
            points.append(
                [edges[item.left], boxes[level[0].source][0][1], edges[item.right], boxes[last.source][0][3]]
            )
            row.append(_pieces(item.lines, sources))
        rows.append(row)
        places.append(points)

    def keep(start, end):
        rows.extend(table.rows[start:end])
        places.extend(boxes[start:end])

    for b in bands[:titles]:
        append([b], [_Interval(0, n, [b.words])])
    cursor = titles
    if levels:
        keep(cursor, levels[0][0].source)
        for level in levels[:-2]:
            if stop():
                return None
            append(level, _partition(level, edges, h, gray, 0, n))
        upper, lower = levels[-2:]
        parents = _partition(upper, edges, h, gray, 0, n)
        children = []
        for parent in parents:
            if stop():
                return None
            part = _partition(lower, edges, h, gray, parent.left, parent.right, leaf=True)
            if (
                (parent.left == 0 or parent.right == n)
                and any(parent.lines)
                and not any(any(item.lines) for item in part)
            ):
                parent.rowspan = 2
            else:
                children.extend(part)
        if not children:
            return None
        append(upper, parents)
        append(lower, children)
        cursor = lower[-1].source + 1
    keep(cursor, len(table.rows))
    if stop() or (not spans and not rowspans and len(rows) == len(table.rows)):
        return None
    return replace(table, rows=rows, cell_boxes=places, spans=spans, rowspans=rowspans)
