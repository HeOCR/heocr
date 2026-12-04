"""Measure shallow scan tilt and level layout boxes without moving the ink."""
from __future__ import annotations

from contextlib import contextmanager
from math import radians, tan

MIN_ANGLE = 0.50
MIN_LINES = 4


def estimate(image, lines=None, *, minimum=MIN_ANGLE) -> float:
    """Counter-clockwise correction, or zero when two sets of baselines disagree.

    Project ink onto rows in narrow strips, shifting each strip by the trial
    slope. In a reading, use only the lower edges of ink inside OCR words:
    this separates the baselines from rulings, marks, and pictures.
    """
    import numpy as np
    from PIL import Image, ImageDraw

    w, h = image.size
    if w < 160 or h < 160 or (lines is not None and len(lines) < MIN_LINES):
        return 0.0
    ratio = min(1.0, 1200 / max(w, h * .7))
    w, h = round(w * ratio), round(h * ratio)
    if min(w, h) < 160:  # an extreme aspect ratio can leave no usable preview
        return 0.0
    ink = np.asarray(image.convert("L").resize((w, h), Image.Resampling.BOX)) < 155
    if lines is not None:
        mask = Image.new("1", (w, h))
        pen = ImageDraw.Draw(mask)
        for line in lines:
            for word in line.words:
                if not word.inserted and any(char.isalnum() for char in word.text):
                    pen.rectangle(tuple(round(v * ratio) for v in word.bbox), fill=1)
        # Keep the bottom edges of strokes, where the glyphs meet a baseline.
        ink[:-1] &= ~ink[1:]
        ink &= np.asarray(mask)

    strips = np.array_split(ink, min(60, w // 12), axis=1)
    profiles = np.array([strip.sum(axis=1) for strip in strips])
    centers = np.cumsum([strip.shape[1] for strip in strips]) - np.array([strip.shape[1] for strip in strips]) / 2 - w / 2
    active = np.flatnonzero(profiles.sum(axis=1))
    if len(active) < 5 or centers[active[-1]] - centers[active[0]] < w / 5:
        return 0.0
    profiles, centers = profiles[active], centers[active]
    middle = np.searchsorted(profiles.sum(axis=0).cumsum(), profiles.sum() / 2)
    if min(middle, h - middle) < 10:
        return 0.0
    ys = np.arange(h)
    scores = []
    angles = np.arange(-32, 33) / 20
    for angle in angles:
        projected = sum(np.interp(ys + center * tan(radians(angle)), ys, profile, left=0, right=0)
                        for center, profile in zip(centers, profiles))
        scores.append((np.dot(projected[:middle], projected[:middle]), np.dot(projected[middle:], projected[middle:])))
    scores = np.asarray(scores)
    total = scores.sum(axis=1)
    best = int(total.argmax())
    angle = float(angles[best])
    if (not minimum <= abs(angle) < angles[-1]
            or total[best] < 1.025 * total[len(angles) // 2]):
        return 0.0
    votes = angles[scores.argmax(axis=0)]
    if any(abs(vote - angle) > .25 or vote * angle <= 0 for vote in votes):
        return 0.0
    return angle


class Layout:
    """A vertical shear about the page center, used only while comparing places."""

    def __init__(self, angle: float, center: float):
        self.slope = tan(radians(angle))
        self.center = center

    def box(self, box):
        return self._shift(box, self.slope)

    def source_box(self, box):
        """Recover the source bounds of an already levelled box."""
        return self._shift(box, -self.slope)

    def _shift(self, box, slope):
        if not slope or box is None:
            return box
        x0, y0, x1, y1 = box
        dy = ((x0 + x1) / 2 - self.center) * slope
        return [x0, y0 - dy, x1, y1 - dy]

    def envelope(self, boxes):
        """Bound the levelled boxes of the contents, each at its own x position."""
        bounds = [self.box(box) for box in boxes]
        return [edge(box[i] for box in bounds) for i, edge in enumerate((min, min, max, max))]

    @contextmanager
    def boxes(self, objects):
        """Temporarily expose level boxes to geometry-only code, preserving identity."""
        original = {}
        try:
            if self.slope:
                for obj in objects:
                    if id(obj) not in original:
                        original[id(obj)] = (obj, obj.bbox)
                        obj.bbox = self.box(obj.bbox)
            yield
        finally:
            for obj, bbox in original.values():
                obj.bbox = bbox

    def lines(self, lines):
        return self.boxes(obj for line in lines for obj in (line, *line.words))
