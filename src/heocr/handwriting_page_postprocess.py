"""Opt-in geometry rules for detected handwriting lines."""

from __future__ import annotations

from dataclasses import replace
from statistics import median
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from heocr.handwriting_page import TextLine


def _height(line: TextLine) -> float:
    _, top, _, bottom = line.bbox
    return bottom - top


def _width(line: TextLine) -> float:
    left, _, right, _ = line.bbox
    return right - left


def prune_tiny(lines: list[TextLine]) -> list[TextLine]:
    """Drop detections short in both dimensions relative to the page's lines."""
    bounded = [line for line in lines if len(line.boundary) >= 3]
    if len(bounded) < 3:
        return lines
    width = median(_width(line) for line in bounded)
    height = median(_height(line) for line in bounded)
    return [line for line in lines if len(line.boundary) < 3
            or _width(line) >= .22 * width or _height(line) >= .80 * height]


def _merge_cost(left: TextLine, right: TextLine, height: float, width: float) -> float | None:
    left_x0, left_y0, left_x1, left_y1 = left.bbox
    right_x0, right_y0, right_x1, right_y1 = right.bbox
    short = min(left_x1 - left_x0, right_x1 - right_x0)
    gap = right_x0 - left_x1
    if short > .65 * width or not -.08 * short <= gap <= 1.1 * height:
        return None
    overlap = min(left_y1, right_y1) - max(left_y0, right_y0)
    if overlap < .45 * min(left_y1 - left_y0, right_y1 - right_y0):
        return None
    left_y = max(left.baseline, key=lambda point: point[0])[1]
    right_y = min(right.baseline, key=lambda point: point[0])[1]
    if abs(left_y - right_y) > .24 * height:
        return None
    return abs(gap) + 2 * abs(left_y - right_y)


def merge_fragments(lines: list[TextLine]) -> list[TextLine]:
    """Pair adjacent fragments whose baseline endpoints and vertical spans agree."""
    candidates = [i for i, line in enumerate(lines) if line.baseline and len(line.boundary) >= 3]
    if len(candidates) < 3:
        return lines
    width = median(_width(lines[i]) for i in candidates)
    height = median(_height(lines[i]) for i in candidates)
    pairs = []
    candidates.sort(key=lambda i: lines[i].bbox[1])
    for position, i in enumerate(candidates):
        for next_position in range(position + 1, len(candidates)):
            j = candidates[next_position]
            if lines[j].bbox[1] >= lines[i].bbox[3]:
                break
            left, right = sorted((lines[i], lines[j]), key=lambda line: line.bbox[0])
            cost = _merge_cost(left, right, height, width)
            if cost is not None:
                pairs.append((cost, min(i, j), max(i, j)))
    merged = {}
    used = set()
    for _, i, j in sorted(pairs):
        if i in used or j in used:
            continue
        first, second = lines[i], lines[j]
        merged[i] = replace(first, baseline=tuple(sorted(first.baseline + second.baseline)),
                            extra_boundaries=(*first.extra_boundaries, second.boundary, *second.extra_boundaries))
        used.update((i, j))
    return [merged.get(i, line) for i, line in enumerate(lines) if i not in used or i in merged]


def _baseline_y(line: TextLine) -> float:
    if line.baseline:
        return median(y for _, y in line.baseline)
    _, top, _, bottom = line.bbox
    return (top + bottom) / 2


def baseline_rtl(lines: list[TextLine]) -> list[TextLine]:
    """Order baseline rows top to bottom and fragments in each row right to left."""
    bounded = [line for line in lines if line.baseline or line.boundary]
    if not bounded:
        return lines
    tolerance = .36 * median(_height(line) for line in bounded)
    rows = []
    for line in sorted(bounded, key=_baseline_y):
        y = _baseline_y(line)
        if not rows or y - rows[-1][0] > tolerance:
            rows.append((y, []))
        rows[-1][1].append(line)
    ordered = [line for _, row in rows for line in sorted(row, key=lambda line: -line.bbox[2])]
    return ordered + [line for line in lines if not (line.baseline or line.boundary)]


POSTPROCESSORS = {
    "prune-tiny": prune_tiny,
    "merge-fragments": merge_fragments,
    "baseline-rtl": baseline_rtl,
}
