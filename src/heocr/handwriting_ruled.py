"""Response lines on upright, ruled Hebrew worksheets. No model or form template.

Find thin horizontal ridges at several slopes, then follow each guide across
the page. Work at a bounded resolution for detection. Only resample the
response bands, directly from the original image, when reading them.
"""

from __future__ import annotations

import numpy as np
from PIL import Image
from heocr import worksheet

from heocr.handwriting_page import TextLine

WIDTH = 1100
STEP = 48  # distance between successive guide samples, in detection pixels


def _anchors(ridge, x):
    """Strong, nearly continuous strokes through a vertical strip."""
    dx = np.arange(-68, 69, 2)
    rise = np.arange(-10, 11)
    offsets = np.rint(rise[:, None] * dx / 68).astype(int)
    rows = np.arange(len(ridge))[:, None]
    scores = np.stack([ridge[(rows + dy).clip(0, len(ridge) - 1), x + dx].mean(1) for dy in offsets])
    peaks = worksheet.peaks(scores.max(0))
    return peaks, rise[scores[:, peaks].argmax(0)] / 68


def _trace(ridge, x):
    """Follow ridges in both directions, penalizing abrupt slope changes."""
    anchors, slopes = _anchors(ridge, x)
    paths = []
    dx = np.arange(-23, 24)
    shifts = np.arange(-5, 6)
    index = np.arange(len(anchors))
    for sign in (-1, 1):
        y, slope = anchors.astype(float), slopes
        path = [(x, y, np.ones(len(y)))]
        stride = sign * STEP
        for center in range(x + stride, ridge.shape[1] - 23 if sign == 1 else 23, stride):
            slope = slope.clip(-.45, .45)
            trials = (y + slope * stride)[:, None] + shifts
            angles = (trials - y[:, None]) / stride
            ys = np.rint(trials[:, :, None] + angles[:, :, None] * dx).astype(int)
            scores = ridge[ys.clip(0, len(ridge) - 1), center + dx].mean(-1)
            best = (scores - .045 * abs(shifts)).argmax(1)
            slope = .5 * (slope + angles[index, best])
            y = trials[index, best]
            path.append((center, y, scores[index, best]))
        paths.append(path)
    xs, ys, strength = zip(*(paths[0][:0:-1] + paths[1]))
    return np.array(xs), np.array(ys).T, np.array(strength).T


def _guides(gray):
    # The probes are aligned to the same grid (24 + n * STEP).
    # Both sides of a rule must be lighter. A paper edge alone is insufficient.
    above = worksheet.extreme(gray, 4, axis=0, origin=1)
    below = worksheet.extreme(gray, 4, axis=0, origin=-2)
    ridge = np.clip((np.minimum(above, below) - gray - 5) / 18, 0, 1)
    ink = worksheet.extreme(gray, 13, axis=0) - gray
    # Side-by-side prompts: evenly spaced guides stop at a gutter on the right.
    x, y, strength = _trace(ridge, 168)
    if len(y) >= 5:
        gaps = np.diff(y[:, 3])
        pitch = np.median(gaps)
        regular = abs(gaps - pitch) < pitch * .20
        keep = np.r_[False, regular] | np.r_[regular, False]
        if (keep.sum() >= 5 and np.median(strength[keep, 4:11]) > .53
                and np.median(strength[keep, 13:16]) < .24):
            # Reject a blank response column. Avoid using the strokes of the
            # guides themselves as evidence of writing.
            cols = np.arange(x[1], x[12])
            written = []
            for row in y[keep]:
                baseline = np.rint(np.interp(cols, x, row)).astype(int)
                band = baseline[None, :] - np.arange(4, max(5, round(.8 * pitch)))[:, None]
                if (ink[band.clip(0, len(gray) - 1), cols] > 24).mean() > .008:
                    written.append(row[:13])
            return x[:13], np.asarray(written), True

    # Prompts above each response: require long guides and ink just above them.
    x, y, strength = _trace(ridge, 360)
    rows = y[strength[:, 5:15].mean(1) > .68]
    cols = np.arange(WIDTH // 5, 4 * WIDTH // 5)
    kept = []
    for row in rows:
        if not .08 * len(gray) < row[7] < .96 * len(gray):
            continue
        baseline = np.rint(np.interp(cols, x, row)).astype(int)
        band = baseline[None, :] - np.arange(3, 6)[:, None]
        if (ink[band.clip(0, len(gray) - 1), cols] > 24).mean() > .022:
            kept.append(row)
    return x, np.asarray(kept), False


def _response_right(gray, rows, pitch, edge):
    """Include ink crossing the end of compact guides only up to a shared blank gutter."""
    if len(rows) < 5 or not 12 <= pitch <= STEP:
        return edge
    # Use the middle of each response, clear of the rule above and below.
    radius = round(pitch / 2)
    cols = np.arange(edge - radius, edge + 2 * STEP)
    band = rows[:, -1, None, None] - np.arange(4, round(.8 * pitch))[None, :, None]
    strip = gray[:, cols]
    ink = worksheet.extreme(strip, 13, axis=0) - strip
    written = ink[np.rint(band).astype(int).clip(0, len(gray) - 1), np.arange(len(cols))] > 24
    near = written[:, :, :radius].sum((1, 2)) >= 3
    beyond = written[:, :, radius:radius + round(pitch)].sum((1, 2)) >= 3
    if (near & beyond).sum() < max(3, len(rows) / 4):
        return edge

    # A few flecks must not bridge the gutter into a separate column.
    empty = written[:, :, radius:].sum((0, 1)) <= max(1, len(rows) // 10)
    width = round(pitch)
    gutters = np.flatnonzero(np.convolve(empty, np.ones(width), mode="valid") == width)
    if not len(gutters) or not 2 <= gutters[0] <= STEP:
        return edge
    return edge + int(gutters[0]) + min(5, width // 3)


class RuledSegmenter:
    """Response-only route. The boundary stays in source coordinates."""

    name = "ruled"
    sha256 = None

    def __init__(self, *, follow_gutter=False):
        self.follow_gutter = follow_gutter

    def segment(self, image) -> list[TextLine]:
        height = round(image.height * WIDTH / image.width)
        if min(image.size) < 120 or not 400 <= height <= 1800:
            return []
        gray = np.asarray(image.convert("L").resize((WIDTH, height)), dtype=np.float32)
        xs, rows, compact = _guides(gray)
        if len(rows) < 3:
            return []
        factor = image.width / WIDTH
        gaps = np.diff(rows[:, 3 if compact else 7])
        pitch = np.median(gaps)
        right = WIDTH - 1 if not compact else xs[-1] + STEP // 3
        if compact and self.follow_gutter:
            right = _response_right(gray, rows, pitch, right)
        lines = []
        for i, row in enumerate(rows):
            # Local spacing changes with perspective. A skipped rule should
            # never enlarge a crop to include the printed prompt above it.
            local = gaps[max(0, i - 1):i + 1]
            step = np.clip(local.min(), .65 * pitch, 1.35 * pitch)
            top = step * (1.02 if compact else .49)
            bottom = step * (.16 if compact else .14)
            left = 0 if not compact else xs[0]
            xx = np.unique(np.r_[left, xs, right])
            yy = np.interp(xx, xs, row)

            def points(offset):
                return tuple((float(x * factor), float(np.clip(y + offset, 0, height - 1) * factor))
                             for x, y in zip(xx, yy))

            lines.append(TextLine(points(0), points(-top) + points(bottom)[::-1]))
        return lines

    @staticmethod
    def crop(gray, line):
        """Sample at a fixed offset from the local guide, avoiding a second rotation."""
        x, y = np.array(line.baseline).T
        start, end = round(x[0]), round(x[-1])
        above = round(np.median(y - np.array(line.boundary[:len(y)])[:, 1]))
        below = round(np.median(np.array(line.boundary[len(y):][::-1])[:, 1] - y))
        if end <= start or above <= 1:
            return None
        cols = np.arange(start, end + 1)
        rows = np.interp(cols, x, y)
        # Process strips so wide scans do not require a page-sized float grid.
        out = Image.new("L", (len(cols), above + below + 1), 255)
        for i in range(0, len(cols), 512):
            part = rows[i:i + 512]
            pos = part + np.arange(-above, below + 1)[:, None]
            y0 = max(0, int(pos.min()))
            y1 = min(gray.height, int(pos.max()) + 2)
            tile = np.asarray(gray.crop((start + i, y0, start + i + len(part), y1)))
            data = worksheet.sample_rows(tile, pos - y0)
            out.paste(Image.fromarray(data), (i, 0))
        # A dark desk beside a photographed sheet can dominate the line
        # reader's contrast estimate. Estimate paper by column, retaining
        # descenders and other pen strokes that cross the guide.
        pixels = np.asarray(out)
        paper = worksheet.extreme(pixels.max(axis=0), max(3, above // 2))
        corrected = np.minimum(255, pixels.astype(np.float32) * (255.0 / paper.clip(1)))
        corrected[:, paper < .60 * np.median(paper)] = 255
        return Image.fromarray(corrected.astype(np.uint8))
