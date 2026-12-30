"""Let the order network confirm a return to the right column in a photo.

The photo layout owns the cuts and the rows. Only move complete blocks, and
only when two long runs of prose occupy the same height on opposite sides.
"""

from __future__ import annotations

from statistics import median

from heocr.ocr import ordernet


def _gutter(lines, width):
    left, right = [], []
    for line in lines:
        x, _, end, _ = line.bbox
        if 0.35 * width < end < 0.65 * width and x < 0.35 * width:
            left.append(end)
        if 0.35 * width < x < 0.65 * width and end > 0.65 * width:
            right.append(x)
    if min(len(left), len(right)) < 8:
        return None
    a, b = median(left), median(right)
    if 0 < b - a < 0.09 * width:
        return (a + b) / 2
    return None


def _confirmed(right, left, network, fixed):
    # The network sees only prose in this band. Discard its cuts and joins.
    # The already leading right paragraphs provide context only. Require
    # every returning paragraph to rank before all the left-hand prose.
    def span(parts):
        rows = [line for part in parts for line in part]
        if len(rows) < 6:
            return None
        return min(line.bbox[1] for line in rows), max(line.bbox[3] for line in rows)

    a, b = span(right), span(left)
    if not a or not b or min(a[1], b[1]) - max(a[0], b[0]) < 0.5 * min(a[1] - a[0], b[1] - b[0]):
        return False
    if not all(right[fixed:]):
        return False
    boxes = [[*line.bbox, line] for part in right + left for line in part]
    groups = ordernet.groups(boxes, network)
    if not groups:
        return False
    ranks = {id(line): i for i, line in enumerate(line for group in groups for row in group for line in row)}

    def positions(parts):
        return [median(ranks[id(line)] for line in part) for part in parts if part]

    return max(positions(right[fixed:])) < min(positions(left))


def order(blocks, first, width, network):
    body = blocks[first:]
    if len(body) < 3 or any(not b.bbox or b.kind not in ("text", "table") for b in body):
        return False
    prose = [[line for line in b.lines or () if line.bbox and line.bbox[2] - line.bbox[0] >= 0.16 * width
              and sum("א" <= c <= "ת" for c in line.text) >= 12] for b in body]
    mid = _gutter((line for part in prose for line in part), width)
    if mid is None:
        return False

    def side(block):
        # Allow a small lean. A block straddling the gap ends the run.
        x, _, end, _ = block.bbox
        tolerance = 0.023 * width
        if x < mid - tolerance and end <= mid + tolerance:
            return -1
        if end > mid + tolerance and x >= mid - tolerance:
            return 1
        return 0

    sides = [side(b) for b in body]
    changed = False
    start = 0
    for stop in range(len(body) + 1):
        if stop < len(body) and sides[stop]:
            continue
        # Leave detached running heads and footers in their original positions.
        anchors = [i for i in range(start, stop) if len(prose[i]) >= 2 or body[i].kind == "table"]
        start = stop + 1
        if len(anchors) < 3 or sides[anchors[0]] != 1:
            continue
        lo, hi = anchors[0], anchors[-1] + 1
        right = [i for i in range(lo, hi) if sides[i] == 1]
        left = [i for i in range(lo, hi) if sides[i] == -1]
        if not left or right[-1] < left[0]:
            continue
        if _confirmed([prose[i] for i in right], [prose[i] for i in left], network, left[0] - lo):
            blocks[first + lo:first + hi] = [body[i] for i in right + left]
            changed = True
    return changed
