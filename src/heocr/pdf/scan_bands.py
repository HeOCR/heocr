"""Read a common heading before either column, and both columns before the next heading."""

from __future__ import annotations

from bisect import bisect_left
from itertools import groupby
from statistics import median


def _body(lines, width):
    """Two deep, filled Hebrew columns with a narrow gap and a shared start."""
    left, right = [], []
    for line in lines:
        x, _, end, _ = line.bbox
        if end - x < 0.25 * width or sum("א" <= c <= "ת" for c in line.text) < 18:
            continue
        if x < width * 0.30 and width * 0.35 < end < width * 0.62:
            left.append(line)
        if width * 0.38 < x < width * 0.65 and end > width * 0.70:
            right.append(line)
    if min(len(left), len(right)) < 12 or len(left) + len(right) < 0.60 * len(lines):
        return None
    a = median(line.bbox[2] for line in left)
    b = median(line.bbox[0] for line in right)
    height = median(line.bbox[3] - line.bbox[1] for line in left + right)
    if height <= 0 or not 0 < b - a < 4 * height:
        return None
    for column, edge, at in ((left, a, 2), (right, b, 0)):
        if sum(abs(line.bbox[at] - edge) < 2 * height for line in column) < 0.7 * len(column):
            return None
    starts = [min(line.bbox[1] for line in col) for col in (left, right)]
    if abs(starts[0] - starts[1]) > 2 * height:
        return None
    return left, right, (a + b) / 2, height, min(starts)


def _breaks(lines, left, right, middle, height):
    """Both sides stop for the same centred heading and resume below it."""
    cuts = []
    for line in lines:
        x, y, end, bottom = line.bbox
        if not (x < middle - height and end > middle + height and abs((x + end) / 2 - middle) < 2 * height):
            continue
        if not any(c.isalpha() for c in line.text):
            continue
        for column in (left, right):
            above = [row.bbox[3] for row in column if row.bbox[3] <= y + 0.25 * height]
            below = [row.bbox[1] for row in column if row.bbox[1] >= bottom - 0.25 * height]
            if (min(len(above), len(below)) < 5 or y - max(above) > 6 * height or min(below) - bottom > 6 * height
                    or len(above) + len(below) != len(column)):
                break
        else:
            cuts.append((y + bottom) / 2)
    return sorted(cuts)


def arrange(groups, width, *, split=False):
    """Stable partition of existing rows. Only split a paragraph before its OCR metadata is made."""
    lines = [line for group in groups for line in group]
    if not 24 <= len(lines) <= 400 or any(not line.bbox for line in lines):
        return None
    body = _body(lines, width)
    if body is None:
        return None
    left, right, middle, height, top = body
    cuts = _breaks(lines, left, right, middle, height)

    def band(line):
        _, y, _, bottom = line.bbox
        if bottom <= top:
            return -1
        center = (y + bottom) / 2
        n = bisect_left(cuts, center)
        return 2 * n + int(n < len(cuts) and cuts[n] == center)

    parts = []
    for group in groups:
        runs = [(k, list(g)) for k, g in groupby(group, band)]
        if not split and len(runs) != 1:
            return None
        parts.extend(runs)
    # A header can include a separate subtitle or a folio. Only order across
    # an aligned row. Do not interleave pieces of a multi-line paragraph.
    heads = [g for k, g in parts if k == -1]
    if len(heads) > 5 or any(len(g) != 1 for g in heads):
        return None

    def center(group):
        return (group[0].bbox[1] + group[0].bbox[3]) / 2

    heads.sort(key=center)
    start = 0
    while start < len(heads):
        stop = start + 1
        while stop < len(heads) and center(heads[stop]) - center(heads[start]) < 0.75 * height:
            stop += 1
        heads[start:stop] = sorted(heads[start:stop], key=lambda g: -(g[0].bbox[0] + g[0].bbox[2]))
        start = stop
    # The column reader already orders each side. A stable partition keeps
    # the right run before the left one without guessing inside either run.
    result = heads + [g for k, g in sorted(parts, key=lambda p: p[0]) if k != -1]
    if all(x is y for x, y in zip(lines, (line for g in result for line in g), strict=True)):
        return None
    return result


def order(blocks, first, width):
    """Move intact blocks only. A real grid or an uncertain boundary leaves the page alone."""
    body = blocks[first:]
    if any(b.kind != "text" or not b.lines for b in body):
        return False
    result = arrange([b.lines for b in body], width)
    if result is None:
        return False
    lookup = {id(b.lines[0]): b for b in body}
    blocks[first:] = [lookup[id(g[0])] for g in result]
    return True


def order_lines(lines, width):
    """Before blocks are built, we can also cut a paragraph between bands."""
    groups = [list(g) for _, g in groupby(lines, key=lambda line: line.paragraph)]
    result = arrange(groups, width, split=True)
    if result is None:
        return None
    for number, group in enumerate(result):
        for line in group:
            line.paragraph = ("band", str(number))
    return [line for group in result for line in group]
