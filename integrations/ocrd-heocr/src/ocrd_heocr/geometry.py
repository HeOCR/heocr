"""Map line ink and word boundaries to the original PAGE image."""

from __future__ import annotations

import re

import numpy as np
from fpdf.bidi import BidiParagraph
from fpdf.enums import TextDirection
from ocrd_models.ocrd_page import CoordsType
from ocrd_utils import coordinates_for_segment, points_from_polygon, polygon_from_points
from shapely.geometry import Polygon


def coordinates(box, image, transform, parent):
    """Undo the workspace crop/rotation, keeping children inside their parent."""
    lft, top, right, bottom = box
    polygon = coordinates_for_segment(
        [(lft, top), (right, top), (right, bottom), (lft, bottom)], image, transform
    )
    shape = Polygon(polygon)
    if parent is not None:
        boundary = Polygon(polygon_from_points(parent.points))
        if not boundary.covers(shape):
            shape = boundary.intersection(shape)
    if (
        not isinstance(shape, Polygon)
        or shape.is_empty
        or not shape.is_valid
        or shape.area < 1
    ):
        raise ValueError("No usable PAGE polygon for recognized text")
    points = np.rint(shape.exterior.coords[:-1]).astype(int)
    if Polygon(points).area < 1:
        raise ValueError("Degenerate PAGE polygon")
    return CoordsType(points=points_from_polygon(points))


def _visual_order(text, rtl):
    """Map logical tokens to left-to-right positions without reversing Unicode."""
    runs = list(re.finditer(r"\S+", text))
    base = TextDirection.RTL if rtl else TextDirection.LTR
    visual = BidiParagraph(text, base_direction=base).get_reordered_characters()
    positions = {char.character_index: i for i, char in enumerate(visual)}

    def key(index):
        run = runs[index]
        return min(
            (positions[i] for i in range(*run.span()) if i in positions),
            default=len(visual),
        )

    return sorted(range(len(runs)), key=key)


def _edges(ink, lengths):
    """Split at the widest whitespace runs, or estimate cuts for touching ink."""
    width = ink.shape[1]
    count = len(lengths)
    if width < count:
        raise ValueError("Line too narrow for its words")
    blank = ~ink.any(axis=0)
    transitions = np.diff(np.r_[0, blank, 0])
    gaps = [
        (i, j)
        for i, j in zip(
            np.flatnonzero(transitions == 1), np.flatnonzero(transitions == -1)
        )
        if i > 0 and j < width
    ]
    if len(gaps) >= count - 1:
        widest = sorted(gaps, key=lambda pair: pair[1] - pair[0], reverse=True)[
            : count - 1
        ]
        return [0, *sorted((i + j) // 2 for i, j in widest), width]
    # Allocate one pixel per token before dividing the remaining width.
    weights = np.cumsum(lengths)
    return [
        0,
        *[
            i + round((width - count) * v / weights[-1])
            for i, v in enumerate(weights[:-1], 1)
        ],
        width,
    ]


def word_boxes(text, box, image, rtl=True):
    """Yield logical words with ink-tight boxes in the current crop."""
    left, top, right, bottom = box
    words = text.split()
    if not words:
        return
    order = _visual_order(text, rtl)
    gray = np.asarray(image.crop(box).convert("L"))
    # Estimate a threshold from the actual line, including low-contrast scans.
    threshold = (float(np.percentile(gray, 2)) + float(np.percentile(gray, 90))) / 2
    ink = gray < threshold
    cuts = _edges(ink, [len(words[i]) for i in order])
    rects = {}
    for i, x0, x1 in zip(order, cuts, cuts[1:]):
        y, x = np.nonzero(ink[:, x0:x1])
        if len(x):
            rects[i] = (
                left + x0 + int(x.min()),
                top + int(y.min()),
                left + x0 + int(x.max()) + 1,
                top + int(y.max()) + 1,
            )
        else:
            rects[i] = (left + x0, top, left + x1, bottom)
    for index, word in enumerate(words):
        yield word, rects[index]
