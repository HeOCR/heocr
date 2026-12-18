"""Handwritten rows between full-width notebook rules, in source coordinates."""

from __future__ import annotations

import numpy as np

from heocr import worksheet
from heocr.handwriting_page import TextLine
from heocr.handwriting_ruled import WIDTH, RuledSegmenter, _trace


def _ridges(gray):
    above = worksheet.extreme(gray, 5, axis=0, origin=2)
    below = worksheet.extreme(gray, 5, axis=0, origin=-2)
    return np.clip((np.minimum(above, below) - gray - 5) / 18, 0, 1)


def _band(gray, xs, guide, pitch, factor):
    """Project dark ink in guide-relative coordinates, ignoring the rules themselves."""
    cols = np.arange(WIDTH)
    base = np.interp(cols, xs, guide)
    offsets = np.arange(-round(pitch) + 3, -2)
    band = worksheet.sample_rows(gray, base + offsets[:, None]).astype(np.float32)
    paper = band.max(axis=0)
    ink = (paper - band > 60) & (paper > .65 * np.median(paper))
    rows = np.flatnonzero(ink.sum(axis=1) >= 4)
    active = np.flatnonzero(ink.sum(axis=0) >= 2)
    if len(rows) < .14 * pitch or len(active) < 12:
        return None, False

    # The bottoms of adjacent groups of pen strokes vary even along a straight
    # rule. Printed rows, including open tables without dividers, sit level.
    bottoms = np.where(ink, np.arange(len(ink))[:, None], -1).max(0)
    bottoms = bottoms.reshape(50, -1).max(1)
    bottoms = bottoms[bottoms >= 0]
    spread = np.percentile(bottoms, 80) - np.percentile(bottoms, 20)
    cursive = len(bottoms) >= 7 and spread >= max(3, .08 * len(rows))

    left, right = max(0, active[0] - 6), min(WIDTH - 1, active[-1] + 6)
    xx = np.r_[left, xs[(xs > left) & (xs < right)], right]
    top, bottom = max(3 - pitch, offsets[rows[0]] - 4), min(-2, offsets[rows[-1]] + 4)

    def points(offset):
        yy = np.clip(base[xx] + offset, 0, len(gray) - 1)
        return tuple((float(x * factor), float(y * factor)) for x, y in zip(xx, yy))

    return TextLine(points(bottom), points(top) + points(bottom)[::-1]), cursive


def notebook_lines(image):
    """Abstain unless a regular run of guides spans most of a written page."""
    height = round(image.height * WIDTH / image.width)
    if image.width < 480 or not 800 <= height <= 1900:
        return []
    gray = np.asarray(image.convert("L").resize((WIDTH, height)), dtype=np.float32)
    xs, guides, strength = _trace(_ridges(gray), 168)
    guides = guides[(strength > .4).mean(1) >= .75]
    if len(guides) < 8:
        return []
    gaps = np.diff(guides, axis=0)
    pitch = np.median(gaps)
    if not 22 <= pitch <= 140 or np.median(guides[-1] - guides[0]) < .6 * height:
        return []
    if np.any(abs(gaps - pitch) > .22 * pitch):
        return []
    # Look along the other axis, including slanted dividers in phone photos.
    _, _, vertical = _trace(_ridges(gray.T), height // 2)
    if np.any((vertical > .45).mean(1) > .4):
        return []

    lines = []
    votes = 0
    # The first written row can be above the first rule. Allow a final
    # unruled strip underneath the last one too, but skip empty bands.
    steps = np.median(gaps, axis=1)
    for guide, local in zip([*guides, guides[-1] + gaps[-1]], [steps[0], *steps, steps[-1]], strict=True):
        line, cursive = _band(gray, xs, guide, local, image.width / WIDTH)
        if line is not None:
            lines.append(line)
            votes += int(cursive)
    return lines if votes >= max(5, .6 * len(lines)) else []


class NotebookSegmenter:
    """Reuse the guide-following crop, without the worksheet prompt mask."""

    name = "notebook"
    sha256 = None
    crop = staticmethod(RuledSegmenter.crop)

    def __init__(self, lines):
        self.lines = lines

    def segment(self, image):
        return self.lines
