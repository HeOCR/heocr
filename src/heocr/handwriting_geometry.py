"""Handwriting geometry and the default QR finder check.

NumPy and Pillow only: the phone apps carry no SciPy, and desktop, PyPI and phones run this same code. Each helper below
reproduces the SciPy call it replaced (``gaussian_filter``, ``label``, ``distance_transform_edt``, ``maximum_filter``,
``cKDTree``, ``cdist``) to float tolerance; ``tests/test_handwriting_geometry_numpy.py`` compares them with SciPy."""

from dataclasses import dataclass
import math
from statistics import median

import numpy as np
from PIL import Image
from heocr.worksheet import extreme, regions


LONG_EDGE = 1050
MARGIN = 0.035
MIN_COMPONENTS = 65
MAX_DESCRIPTORS = 480
MIN_HANDWRITING_SCORE = 1.7058496167473047


def _scipy():
    """SciPy's ``ndimage`` when it imports (faster), else ``None``: the NumPy code below gives the same results.
    ``USE_SCIPY = False`` forces the NumPy path."""
    if not USE_SCIPY:
        return None
    try:
        from scipy import ndimage
    except ImportError:
        return None
    return ndimage


USE_SCIPY = True


def _gaussian_blur(a, sigma):
    """``scipy.ndimage.gaussian_filter(a, sigma)``: separable, truncated at 4 sigma, mirrored edges."""
    ndimage = _scipy()
    if ndimage is not None:
        return ndimage.gaussian_filter(np.asarray(a, dtype=np.float32), sigma)
    radius = int(4.0 * sigma + 0.5)
    x = np.arange(-radius, radius + 1, dtype=np.float64)
    kernel = np.exp(-0.5 * x * x / (sigma * sigma))
    kernel /= kernel.sum()
    out = np.asarray(a, dtype=np.float64)
    for axis in (0, 1):
        padded = np.pad(out, [(radius, radius) if i == axis else (0, 0) for i in range(2)], mode="symmetric")
        n = out.shape[axis]
        total = np.zeros_like(out)
        # Reuse a strip of scratch space instead of allocating a page for
        # every weight. Each pixel still sees the kernel in the same order.
        product = np.empty_like(total[:64])
        for top in range(0, len(out), len(product)):
            rows = total[top:top + len(product)]
            buf = product[:len(rows)]
            for k, weight in enumerate(kernel):
                strip = (padded[top + k:top + k + len(rows)] if axis == 0
                         else padded[top:top + len(rows), k:k + n])
                np.multiply(strip, weight, out=buf)
                rows += buf
        out = total
    return out.astype(np.float32)


def _label8(ink):
    """``scipy.ndimage.label(ink, np.ones((3, 3)))``: 8-connected components numbered in raster order of their first
    pixel. Returns ``(labels, count)``."""
    ndimage = _scipy()
    if ndimage is not None:
        return ndimage.label(ink, structure=np.ones((3, 3)))
    return _label8_runs(ink)


def _label8_runs(ink):
    """``_label8`` without SciPy: the runs of set pixels in each row, joined where they touch (diagonally too)."""
    height, width = ink.shape
    y, edge = np.nonzero(np.diff(np.pad(ink, ((0, 0), (1, 1))).astype(np.int8), axis=1))
    y, left, right = y[::2], edge[::2], edge[1::2]  # runs [left, right) of row y, in raster order
    count_runs = len(y)
    parent = list(range(count_runs))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    starts = np.searchsorted(y, np.arange(height + 1)).tolist()
    left_l, right_l = left.tolist(), right.tolist()
    for row in range(1, height):
        prev, curr, end = starts[row - 1:row + 2]
        for i in range(curr, end):
            # runs touching diagonally join too: overlap of [left - 1, right + 1) with the run above
            while prev < curr and right_l[prev] <= left_l[i] - 1:
                prev += 1
            j = prev
            while j < curr and left_l[j] < right_l[i] + 1:
                ri, rj = root(i), root(j)
                if ri != rj:
                    parent[max(ri, rj)] = min(ri, rj)
                j += 1
    roots = np.array([root(i) for i in range(count_runs)], dtype=np.int64)
    # Roots are the smallest run index of a component, so they are in raster order.
    unique, numbered = np.unique(roots, return_inverse=True)
    labels = np.zeros((height, width), dtype=np.int32)
    lengths = right - left
    rows = np.repeat(y, lengths)
    cols = np.arange(lengths.sum()) - np.repeat(np.cumsum(lengths) - lengths, lengths) + np.repeat(left, lengths)
    labels[rows, cols] = np.repeat(numbered + 1, lengths).astype(np.int32)
    return labels, len(unique)


def _edt(ink):
    """``scipy.ndimage.distance_transform_edt(ink)``: distance of each foreground pixel to the nearest background pixel
    (the image border is not background), exact."""
    ndimage = _scipy()
    if ndimage is not None:
        return ndimage.distance_transform_edt(ink)
    height, width = ink.shape
    big = float(height * height + width * width + 1)
    # Squared distance along each column to the nearest background pixel above and below.
    index = np.arange(height, dtype=np.float64)[:, None]
    last = np.maximum.accumulate(np.where(~ink, index, -np.inf), axis=0)
    first = np.minimum.accumulate(np.where(~ink, index, np.inf)[::-1], axis=0)[::-1]
    column = np.minimum(index - last, first - index)
    column = np.where(np.isfinite(column), column ** 2, big)
    result = column.copy()
    shift = 1
    while shift < width and shift * shift < result.max():
        step = float(shift * shift)
        result[:, shift:] = np.minimum(result[:, shift:], column[:, :-shift] + step)
        result[:, :-shift] = np.minimum(result[:, :-shift], column[:, shift:] + step)
        shift += 1
    return np.where(ink, np.sqrt(result), 0.0)


def _find_boxes(labels, count):
    """``scipy.ndimage.find_objects``: ``(y0, y1, x0, x1)`` of each label 1..count."""
    ndimage = _scipy()
    if ndimage is not None:
        return np.array([(f[0].start, f[0].stop, f[1].start, f[1].stop) for f in ndimage.find_objects(labels)])
    ys, xs = np.nonzero(labels)
    values = labels[ys, xs]
    order = np.argsort(values, kind="stable")
    ys, xs, values = ys[order], xs[order], values[order]
    cut = np.r_[0, np.flatnonzero(np.diff(values)) + 1]
    return np.stack([np.minimum.reduceat(ys, cut), np.maximum.reduceat(ys, cut) + 1,
                     np.minimum.reduceat(xs, cut), np.maximum.reduceat(xs, cut) + 1], axis=1)


@dataclass(frozen=True)
class Component:
    box: tuple[int, int, int, int]
    area: int
    stroke: float

    @property
    def width(self):
        return self.box[2] - self.box[0]

    @property
    def height(self):
        return self.box[3] - self.box[1]


def foreground(page):
    image = page.convert("L")
    image.thumbnail((LONG_EDGE, LONG_EDGE), Image.Resampling.LANCZOS)
    width, height = image.size
    if min(width, height) < 100:
        return None
    gray = np.asarray(image, dtype=np.float32)
    margin_x, margin_y = int(MARGIN * width), int(MARGIN * height)
    gray = gray[margin_y : height - margin_y, margin_x : width - margin_x]
    # Local paper estimate limits shadows and illumination gradient.
    background = _gaussian_blur(gray, 9)
    noise_floor = max(13, 0.20 * np.percentile(np.maximum(background - gray, 0), 99))
    ink = (background - gray >= noise_floor) & (gray < 225)
    if not 0.008 <= float(ink.mean()) <= 0.24:
        return None
    return ink


def components(ink):
    label_image, count = _label8(ink)
    sizes = np.bincount(label_image.ravel())
    radius = _edt(ink)
    ndimage = _scipy()
    maxima = ink & (radius == (ndimage.maximum_filter(radius, size=3) if ndimage is not None
                               else extreme(extreme(radius, 3), 3, axis=1)))
    parts = _find_boxes(label_image, count) if count else []
    glyphs = []
    height, width = ink.shape
    for i in range(count):
        top, bottom, left, right = (int(v) for v in parts[i])
        ys, xs = slice(top, bottom), slice(left, right)
        w, h, area = right - left, bottom - top, int(sizes[i + 1])
        if not (5 <= h <= 0.07 * height and 3 <= w <= 0.08 * width):
            continue
        if area < 9 or not 0.22 <= w / h <= 4 or not 0.09 <= area / (w * h) <= 0.93:
            continue
        piece = label_image[ys, xs] == i + 1
        local = radius[ys, xs][piece & maxima[ys, xs]]
        stroke = float(np.median(local)) if local.size else 1.0
        glyphs.append((i + 1, Component((left, top, right, bottom), area, stroke)))
    return label_image, glyphs


def spread(values):
    p25, p50, p75 = np.percentile(values, (25, 50, 75))
    return float((p75 - p25) / p50) if p50 else 0.0


def baseline_residual(glyphs, height):
    coords = np.array([((c.box[0] + c.box[2]) / 2, c.box[3]) for _, c in glyphs])
    # Bound the neighbor work even on noisy pages with many components.
    sample = np.linspace(0, len(glyphs) - 1, min(900, len(glyphs)), dtype=int)
    weighted = coords * (1, 2.5)
    count = min(48, len(glyphs))
    try:
        if not USE_SCIPY:
            raise ImportError
        from scipy.spatial import cKDTree

        _, neighbors = cKDTree(weighted).query(weighted[sample], k=count)
    except ImportError:
        # The nearest points of each sampled point (itself included), ties by lowest index, as ``cKDTree`` returns them.
        neighbors = np.empty((len(sample), count), dtype=np.intp)
        for start in range(0, len(sample), 128):
            part = sample[start:start + 128]
            squared = ((weighted[part, None, :] - weighted[None, :, :]) ** 2).sum(axis=2)
            neighbors[start:start + 128] = np.argsort(squared, axis=1, kind="stable")[:, :count]
    offsets = coords[neighbors] - coords[sample, None, :]
    dx, dy = offsets[:, :, 0], offsets[:, :, 1]
    nearby = (
        (np.abs(dx) > 0.33 * height)
        & (np.abs(dx) < 4.5 * height)
        & (np.abs(dy) < 0.67 * height)
    )
    penalty = np.abs(dx) + 2.5 * np.abs(dy)
    left_cost = np.where(nearby & (dx < 0), penalty, np.inf)
    right_cost = np.where(nearby & (dx > 0), penalty, np.inf)
    row = np.arange(len(sample))
    left, right = left_cost.argmin(axis=1), right_cost.argmin(axis=1)
    paired = np.isfinite(left_cost[row, left]) & np.isfinite(right_cost[row, right])
    if paired.sum() < 30:
        return None
    a, b = offsets[row, left][paired], offsets[row, right][paired]
    expected = (b[:, 1] * -a[:, 0] + a[:, 1] * b[:, 0]) / (b[:, 0] - a[:, 0])
    return float(np.percentile(np.abs(expected), 70) / height)


def shape_novelty(label_image, glyphs):
    limit = np.linspace(
        0, len(glyphs) - 1, min(MAX_DESCRIPTORS, len(glyphs)), dtype=int
    )
    shapes, sizes = [], []
    for idx in limit:
        i, glyph = glyphs[idx]
        x0, y0, x1, y1 = glyph.box
        mask = np.uint8(label_image[y0:y1, x0:x1] == i) * 255
        resized = Image.fromarray(mask).resize((12, 12), Image.Resampling.BILINEAR)
        shapes.append(np.asarray(resized).ravel() / 255)
        sizes.append((glyph.height, glyph.width / glyph.height))
    shapes = np.array(shapes)
    try:
        if not USE_SCIPY:
            raise ImportError
        from scipy.spatial.distance import cdist

        distances = cdist(shapes, shapes, metric="cityblock") / 144
    except ImportError:
        distances = np.empty((len(shapes), len(shapes)))
        for start in range(0, len(shapes), 32):  # all pairs at once would hold half a gigabyte
            pairs = shapes[start:start + 32, None, :] - shapes[None, :, :]
            distances[start:start + 32] = np.abs(pairs, out=pairs).sum(axis=2) / 144
    relation = np.abs(np.log(np.array(sizes)[:, None, :] / np.array(sizes)[None, :, :]))
    # Exclude orthographically implausible matches of very different glyph sizes.
    distances[np.any(relation > 0.30, axis=-1)] = np.inf
    np.fill_diagonal(distances, np.inf)
    nearest = distances.min(axis=1)
    active = np.isfinite(nearest)
    if active.sum() < MIN_COMPONENTS * 0.7:
        return None
    return float(np.percentile(nearest[active], 65))


def handwriting_score(page):
    ink = foreground(page)
    if ink is None:
        return None
    labels, glyphs = components(ink)
    if len(glyphs) < MIN_COMPONENTS:
        return None
    height = median(c.height for _, c in glyphs)
    # Body-sized glyphs keep baseline and template matching local.
    body = [(i, c) for i, c in glyphs if 0.62 * height <= c.height <= 1.6 * height]
    if len(body) < MIN_COMPONENTS:
        return None
    jitter = baseline_residual(body, height)
    novelty = shape_novelty(labels, body)
    if jitter is None or novelty is None:
        return None
    stroke_spread = spread([c.stroke / c.height for _, c in body])
    # Median and IQR from the printed calibration pages. The threshold includes
    # a margin above the largest normalized score of any calibration page.
    measurements = (
        (stroke_spread - 0.3727922061357855) / 0.1844038584874671,
        (jitter - 0.07142857142857142) / 0.03885572139303483,
        (novelty - 0.1098325163398693) / 0.023782679738562088,
    )
    score = sum(measurements) / len(measurements)
    return score if math.isfinite(score) else None


def is_handwritten(page):
    """Gate whole scan pages only when all measurements are available."""
    score = handwriting_score(page)
    return score is not None and score >= MIN_HANDWRITING_SCORE


def has_finder_pattern(gray):
    """Recognize a surviving QR corner even when the symbol cannot be decoded.

    A finder has a dark 7-module outer ring and a separate solid 3-module
    center. Look for a concentric pair in a bounded image, including margins.
    A false alarm here only keeps ordinary OCR.
    """
    view = gray.copy()
    view.thumbnail((1600, 1600), Image.Resampling.LANCZOS)
    pixels = np.asarray(view)
    low = extreme(extreme(pixels, 31, op=np.minimum), 31, axis=1, op=np.minimum)
    high = extreme(extreme(pixels, 31), 31, axis=1)
    ink = (high - low > 32) & (pixels <= low + (high - low) // 2)
    found = regions(ink)
    if found is None:  # noisy raster: avoid allocating an unbounded number of boxes
        return True
    labels, boxes = found
    sizes = np.bincount(labels.ravel())
    for index, (ys, xs) in enumerate(boxes, 1):
        h, w = ys.stop - ys.start, xs.stop - xs.start
        if min(w, h) < 12 or not .65 <= w / h <= 1.55:
            continue
        if not .22 <= sizes[index] / (w * h) <= .62:
            continue
        y, x = (ys.start + ys.stop) // 2, (xs.start + xs.stop) // 2
        center = labels[y, x]
        if not center or center == index:
            continue
        cy, cx = boxes[center - 1]
        ch, cw = cy.stop - cy.start, cx.stop - cx.start
        if (.30 <= cw / w <= .55 and .30 <= ch / h <= .55
                and abs(cx.start + cx.stop - 2 * x) <= .15 * w
                and abs(cy.start + cy.stop - 2 * y) <= .15 * h
                and sizes[center] >= .48 * cw * ch):
            return True
    return False
