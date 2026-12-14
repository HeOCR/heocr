"""Geometry-only RTL ordering for detected handwritten baselines."""

from __future__ import annotations

from dataclasses import dataclass
from statistics import median


ORDERS = ("native", "columns-rtl", "xy-cut-rtl")


@dataclass(frozen=True)
class _Line:
    index: int
    box: tuple[float, float, float, float]
    x_span: tuple[float, float]
    baseline_y: float


def _geometry(lines):
    measured = []
    for index, line in enumerate(lines):
        if not (line.baseline or line.boundary):
            continue
        box = line.bbox
        if line.baseline:
            xs, ys = zip(*line.baseline)
            x_span, y = (min(xs), max(xs)), median(ys)
        else:
            x_span, y = (box[0], box[2]), (box[1] + box[3]) / 2
        measured.append(_Line(index, box, x_span, y))
    return measured


def _baseline_rows(lines, height):
    rows = []
    for line in sorted(lines, key=lambda item: item.baseline_y):
        if not rows or line.baseline_y - rows[-1][0] > .25 * height:
            rows.append((line.baseline_y, []))
        rows[-1][1].append(line)
    return [line for _, row in rows for line in sorted(row, key=lambda item: -item.x_span[1])]


def _gaps(lines, axis, minimum):
    axis_spans = (lambda line: line.x_span) if axis == 0 else (lambda line: (line.box[1], line.box[3]))
    intervals = sorted((axis_spans(line), line.index, line) for line in lines)
    edge = intervals[0][0][1]
    for i, ((start, stop), _, _) in enumerate(intervals[1:], 1):
        gap = start - edge
        if gap >= minimum:
            yield gap, [line for _, _, line in intervals[:i]], [line for _, _, line in intervals[i:]]
        edge = max(edge, stop)


def _column_splits(lines, height):
    # Require two vertically overlapping runs of lines before treating a gutter as a column break.
    for gap, left, right in _gaps(lines, 0, .75 * height):
        if min(len(left), len(right)) < 2:
            continue
        common_top = max(min(line.box[1] for line in group) for group in (left, right))
        common_bottom = min(max(line.box[3] for line in group) for group in (left, right))
        if common_bottom - common_top >= height:
            yield gap, right, left


def _regions(lines, height, xy_cut=False):
    pending = [lines]
    while pending:
        group = pending.pop()
        if len(group) <= 1:
            yield group
            continue
        choices = list(_column_splits(group, height))
        if xy_cut:
            choices.extend(_gaps(group, 1, .8 * height))
        if choices:
            _, first, last = max(choices, key=lambda pick: pick[0])
            pending.extend((last, first))
        else:
            yield group


def ordered_indices(lines, method):
    """Return a permutation. Assign even unlocalized detections an output position."""
    if method not in ORDERS:
        raise ValueError(f"the handwriting page reading order must be one of {', '.join(ORDERS)}")
    if method == "native":
        return list(range(len(lines)))
    measured = _geometry(lines)
    if not measured:
        return list(range(len(lines)))
    height = max(1., median(line.box[3] - line.box[1] for line in measured))
    groups = _regions(measured, height, xy_cut=method == "xy-cut-rtl")
    ordered = [line for group in groups for line in _baseline_rows(group, height)]
    known = {line.index for line in ordered}
    return [line.index for line in ordered] + [i for i in range(len(lines)) if i not in known]
