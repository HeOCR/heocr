# Baseline and polygon post-processing for the handwriting segmenter, written for NumPy, with SciPy as an optional fast path.
#
# It follows the algorithm of Kraken 7.2 (kraken/lib/segmentation.py, Apache-2.0, Copyright 2019 Benjamin Kiessling,
# https://github.com/mittagessen/kraken): the ridge filter, the baseline tracing and the seam-carving polygon are
# Kraken's. The pieces Kraken takes from scikit-image and Shapely (skeleton, flood fill between end points,
# Douglas-Peucker, polygon tests, intersections, offsets) are rewritten here in small plain functions on arrays, so the
# whole module can be ported line by line to Kotlin and Swift. The thinning table, the line drawing, the Douglas-Peucker
# arithmetic, the flood-fill order and the Sobel and affine definitions follow scikit-image 0.26 (BSD-3-Clause,
# Copyright the scikit-image contributors) so that the baselines come out the same as Kraken's. The line polygons are
# computed with simpler operations than Shapely's and agree with Kraken's closely, not exactly. Tests:
# tests/test_handwriting_segmenter_onnx.py.
"""Post-processing of the baseline segmenter's heat maps into baselines, line polygons and regions.

The input is the network's output at page scale: three probability maps (start separator, end separator, baseline)
and a region map. The steps, in order:

1. ``vectorize_lines``: ridge filter of the baseline map (``_sato``), threshold, skeleton (``_skeletonize``), end
   points of the skeleton, flood fill from the end points over the skeleton (``_skeleton_paths``), Douglas-Peucker
   (``_simplify``), extension of the ends to the blob outline (``_extend_boundaries``), orientation by the separator maps.
2. ``vectorize_regions``: connected blobs of the region map, their outline (``boundary_tracing``), Douglas-Peucker.
3. ``calculate_polygonal_environment``: for each baseline, rays up and down to the nearest other line (``_calc_roi``),
   a seam through the image gradient on each side (``_calc_seam``), and the polygon between the two seams
   (``_extract_patch``).

Coordinates are (x, y) unless a function says (row, column).
"""
import heapq
import logging
import math

import numpy as np
from PIL import Image, ImageDraw

try:  # SciPy is the fast path where it is installed (desktop); the NumPy functions below do the same without it (phones)
    import scipy.ndimage as _ndi
    import scipy.signal as _signal
except ImportError:  # pragma: no cover - depends on the environment
    _ndi = _signal = None
USE_SCIPY = _ndi is not None  # one switch for the whole module; tests set it to False to run the NumPy functions

logger = logging.getLogger("heocr.handwriting_blla")
_MOORE_OPS = ((-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1), (-1, -1))


# ---- small geometry helpers ---------------------------------------------------------------------------------------


# ---- array filters (NumPy only, so the module can be ported without an image-processing library) ----------------------


def _shifted(padded, shift, axis, length):
    """`length` entries of `padded` along `axis`, starting at `shift` (a view)."""
    index = [slice(None)] * padded.ndim
    index[axis] = slice(shift, shift + length)
    return padded[tuple(index)]


def _correlate1d(image, weights, axis, mode="reflect"):
    """Correlation along one axis with the odd-length `weights`, reflected ('reflect') or zero ('constant') borders."""
    if USE_SCIPY:
        out = _ndi.correlate1d(image, weights, axis=axis, mode=mode)
        return out if image.dtype.kind == "f" else out.astype(np.float64)
    radius = len(weights) // 2
    length = image.shape[axis]
    pad = [(0, 0)] * image.ndim
    pad[axis] = (radius, radius)
    padded = np.pad(image, pad, mode="symmetric" if mode == "reflect" else "constant")
    if mode == "reflect" and radius > length:  # reflect repeatedly when the kernel is wider than the image
        padded = np.pad(image, pad, mode="reflect")
    weights = np.asarray(weights, dtype=np.float64)
    dtype = np.dtype(np.float32 if image.dtype == np.float32 else np.float64)
    padded = padded.astype(dtype, copy=False)
    centre = len(weights) // 2
    out = np.multiply(_shifted(padded, centre, axis, length), dtype.type(weights[centre]))
    temp = np.empty_like(out)
    # Gaussians and their second derivatives are symmetric, first derivatives antisymmetric: fold the two sides.
    sign = 1 if np.allclose(weights, weights[::-1]) else -1 if np.allclose(weights, -weights[::-1]) else 0
    for k in range(1, centre + 1):
        right, left = _shifted(padded, centre + k, axis, length), _shifted(padded, centre - k, axis, length)
        if sign:
            np.add(right, left, out=temp) if sign > 0 else np.subtract(right, left, out=temp)
            temp *= dtype.type(weights[centre + k])
            out += temp
        else:
            for shift in (centre + k, centre - k):
                if weights[shift]:
                    np.multiply(_shifted(padded, shift, axis, length), dtype.type(weights[shift]), out=temp)
                    out += temp
    return out.astype(image.dtype if image.dtype.kind == "f" else np.float64, copy=False)


def _gaussian_kernel(sigma, order, truncate):
    """Sampled Gaussian (order 0) or its first or second derivative, truncated at `truncate` sigmas."""
    radius = int(truncate * sigma + 0.5)
    x = np.arange(-radius, radius + 1, dtype=np.float64)
    phi = np.exp(-0.5 / sigma ** 2 * x ** 2)
    phi /= phi.sum()
    if order == 1:
        return -x / sigma ** 2 * phi
    if order == 2:
        return (x ** 2 / sigma ** 4 - 1 / sigma ** 2) * phi
    return phi


def gaussian(image, sigma, orders=(0, 0), mode="reflect", truncate=4.0):
    """Gaussian smoothing or derivative along each axis in turn (`orders` per axis: 0, 1 or 2)."""
    if USE_SCIPY:
        return _ndi.gaussian_filter(image, sigma, order=orders, mode=mode, truncate=truncate)
    out = image
    for axis, order in enumerate(orders):
        # correlating with the reversed kernel is a convolution, which gives derivatives their usual sign
        out = _correlate1d(out, _gaussian_kernel(sigma, order, truncate)[::-1], axis, mode)
    return out


def _maximum_filter(image, size):
    """Maximum over a `size` x `size` window (reflected borders), the window reaching one pixel further up and left."""
    if USE_SCIPY:
        return _ndi.maximum_filter(image, size=size)
    out = image
    before = size // 2
    for axis in (0, 1):
        pad = [(0, 0)] * 2
        pad[axis] = (before, size - 1 - before)
        padded = np.pad(out, pad, mode="symmetric")
        length = out.shape[axis]
        out = np.max([_shifted(padded, k, axis, length) for k in range(size)], axis=0)
    return out


def _neighbour_sum(mask, centre_weight=1):
    """For every pixel the number of set pixels among its 8 neighbours, plus `centre_weight` times itself."""
    if USE_SCIPY:
        kernel = np.ones((3, 3), dtype=np.int32)
        kernel[1, 1] = centre_weight
        return _signal.convolve2d(mask, kernel, mode="same")
    padded = np.pad(mask.astype(np.int32), 1)
    rows, cols = mask.shape
    total = centre_weight * padded[1:1 + rows, 1:1 + cols]
    for dr in range(3):
        for dc in range(3):
            if (dr, dc) != (1, 1):
                total = total + padded[dr:dr + rows, dc:dc + cols]
    return total


def _label8(mask):
    """Connected components with 8-neighbourhood: (labels, [(label, coords (row, column) array)]); labels count from 1."""
    mask = np.asarray(mask, dtype=bool)
    if USE_SCIPY:
        labels, _ = _ndi.label(mask, structure=np.ones((3, 3), dtype=int))
        return labels, [
            (index, np.argwhere(labels[box] == index) + (box[0].start, box[1].start))
            for index, box in enumerate(_ndi.find_objects(labels), start=1)
            if box is not None
        ]
    from heocr.handwriting_geometry import _label8_runs

    labels, count = _label8_runs(mask)
    if not count:
        return labels, []
    ys, xs = np.nonzero(labels)  # row-major, so each blob's coordinates come out sorted
    order = np.argsort(labels[ys, xs], kind="stable")
    coords = np.stack([ys[order], xs[order]], axis=1)
    cuts = np.cumsum(np.bincount(labels[ys, xs], minlength=count + 1)[1:])[:-1]
    return labels, list(enumerate(np.split(coords, cuts), start=1))


def _chessboard_distance(mask):
    """For every pixel the number of 8-neighbour steps to the nearest False pixel of `mask` (0 on those pixels)."""
    if USE_SCIPY:
        return _ndi.distance_transform_cdt(mask)
    if mask.all():
        return np.zeros(mask.shape, dtype=np.int32)
    rows, cols = mask.shape
    # Two-pass chamfer transform with the 8-neighbourhood (exact for the chessboard metric); a row at a time, with the
    # propagation along the row done by a running minimum.
    huge = np.int32(rows + cols + 4)
    distance = np.where(mask, huge, 0).astype(np.int32)
    ramp = np.arange(cols, dtype=np.int32)
    for order in (range(rows), range(rows - 1, -1, -1)):
        forward = order.step > 0
        previous = None
        for y in order:
            row = distance[y]
            if previous is not None:
                np.minimum(row, previous + 1, out=row)
                np.minimum(row[1:], previous[:-1] + 1, out=row[1:])
                np.minimum(row[:-1], previous[1:] + 1, out=row[:-1])
            if forward:
                row[:] = np.minimum.accumulate(row - ramp) + ramp
            else:
                row[:] = (np.minimum.accumulate((row + ramp)[::-1])[::-1]) - ramp
            previous = row
    distance[distance >= huge] = 0  # no False pixel to measure from
    return distance


def _erode(mask, iterations):
    """Binary erosion by a plus-shaped element; pixels beyond the border count as set."""
    if USE_SCIPY:
        return _ndi.binary_erosion(mask, border_value=True, iterations=iterations)
    for _ in range(iterations):
        padded = np.pad(mask, 1, constant_values=True)
        rows, cols = mask.shape
        mask = (padded[1:1 + rows, 1:1 + cols] & padded[:rows, 1:1 + cols] & padded[2:, 1:1 + cols]
                & padded[1:1 + rows, :cols] & padded[1:1 + rows, 2:])
    return mask


def _warp_nearest(image, matrix, offset, output_shape, cval):
    """Output pixel o takes the input pixel nearest to matrix @ o + offset (rows, columns); `cval` outside the image."""
    if USE_SCIPY:
        return _ndi.affine_transform(image, matrix, offset=offset, output_shape=output_shape, cval=cval, order=0, mode="grid-constant")
    rows, cols = np.indices(output_shape)
    source = np.stack([rows.ravel(), cols.ravel()]).astype(np.float64)
    mapped = matrix @ source + np.asarray(offset, dtype=np.float64)[:, None]
    r, c = np.floor(mapped[0] + 0.5).astype(int), np.floor(mapped[1] + 0.5).astype(int)
    inside = (r >= 0) & (r < image.shape[0]) & (c >= 0) & (c < image.shape[1])
    out = np.full(output_shape[0] * output_shape[1], cval, dtype=image.dtype)
    out[inside] = image[r[inside], c[inside]]
    return out.reshape(output_shape)



def _simplify(points, tolerance, closed=False):
    """Douglas-Peucker: keep the end points; keep the point farthest from the chord while it is more than `tolerance` away.

    The distance is to the chord as a segment (to the nearer end beyond its ends); the points are (row, column) or (x, y), the
    arithmetic follows scikit-image's approximate_polygon so that borderline points are kept or cut alike. With ``closed`` the ring is first cut at
    the vertex farthest from the first one.
    """
    pts = np.asarray(points, dtype=float)
    n = len(pts)
    if n < 3 or tolerance <= 0:
        return pts
    keep = np.zeros(n, dtype=bool)
    keep[[0, n - 1]] = True
    stack = [(0, n - 1)]
    if closed:
        split = int(np.argmax(np.linalg.norm(pts - pts[0], axis=1)))
        keep[split] = True
        stack = [(0, split), (split, n - 1)]
    while stack:
        i, j = stack.pop()
        if j <= i + 1:
            continue
        a, b = pts[i], pts[j]
        d = _point_segment_distance(pts[i + 1:j], a, b)
        if d.max() > tolerance:
            k = i + 1 + int(np.argmax(d))
            keep[k] = True
            stack += [(i, k), (k, j)]
    return pts[keep]


def _point_segment_distance(points, a, b):
    """Distance of points to the segment a-b: perpendicular to the line through a and b for points whose projection falls
    within the segment, else the distance to the nearer end (same arithmetic as scikit-image's approximate_polygon)."""
    dr, dc = b - a
    angle = -np.arctan2(dr, dc)
    offset = a[1] * np.sin(angle) + a[0] * np.cos(angle)
    d0, d1 = points - a, points - b
    inside = ((d0 @ (dr, dc)) > 0) & ((-(d1 @ (dr, dc))) > 0)
    perpendicular = np.abs(points[:, 0] * np.cos(angle) + points[:, 1] * np.sin(angle) - offset)
    ends = np.minimum(np.hypot(*d0.T), np.hypot(*d1.T))
    return np.where(inside, perpendicular, ends)


def _length(line):
    line = np.asarray(line, dtype=float)
    return float(np.linalg.norm(np.diff(line, axis=0), axis=1).sum())


def _interpolate(line, distances):
    """Points at the given distances along a polyline."""
    line = np.asarray(line, dtype=float)
    steps = np.linalg.norm(np.diff(line, axis=0), axis=1)
    along = np.concatenate(([0.0], np.cumsum(steps)))
    distances = np.clip(np.asarray(distances, dtype=float), 0, along[-1])
    i = np.clip(np.searchsorted(along, distances, side="right") - 1, 0, len(steps) - 1)
    t = (distances - along[i]) / np.where(steps[i] == 0, 1, steps[i])
    return line[i] + t[:, None] * (line[i + 1] - line[i])


def _despike(ring):
    """Remove one-pixel-wide spurs from a traced outline: where the walk goes out along a pixel line and back the same
    way (a, b, a), both steps are cut, until none is left."""
    points = [tuple(p) for p in ring.tolist()]
    while True:
        kept = []
        for p in points:
            if len(kept) >= 2 and kept[-2] == p:
                kept.pop()
            else:
                kept.append(p)
        while len(kept) >= 3 and kept[-2] == kept[0]:
            kept.pop()
        if len(kept) == len(points):
            return np.array(kept)
        points = kept


def _area(polygon):
    """Signed area of a closed ring (shoelace)."""
    x, y = np.asarray(polygon, dtype=float).T
    return float((x * np.roll(y, -1) - np.roll(x, -1) * y).sum() / 2)


def _cross(a, b):
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def _on_boundary(points, polygon, eps=1e-9):
    """Points that lie on the outline of the polygon (within eps)."""
    points = np.atleast_2d(np.asarray(points, dtype=float))
    polygon = np.asarray(polygon, dtype=float)
    a, b = polygon, np.roll(polygon, -1, axis=0)
    seg = b - a
    length2 = (seg * seg).sum(-1)
    safe = np.where(length2 == 0, 1.0, length2)
    t = np.clip(((points[:, None, :] - a[None]) * seg[None]).sum(-1) / safe, 0, 1)
    t = np.where(length2 == 0, 0.0, t)
    nearest = a[None] + t[..., None] * seg[None]
    return (np.linalg.norm(points[:, None, :] - nearest, axis=-1) <= eps).any(axis=1)


def _inside(points, polygon):
    """Even-odd point-in-polygon test, boundary excluded or included as it falls; see `_covers`."""
    points = np.atleast_2d(np.asarray(points, dtype=float))
    polygon = np.asarray(polygon, dtype=float)
    x, y = points[:, 0:1], points[:, 1:2]
    x1, y1 = polygon[:, 0], polygon[:, 1]
    x2, y2 = np.roll(x1, -1), np.roll(y1, -1)
    straddle = ((y1 <= y) & (y2 > y)) | ((y2 <= y) & (y1 > y))
    dy = np.where(y2 == y1, 1.0, y2 - y1)
    crossing = x1 + (y - y1) * (x2 - x1) / dy
    return ((straddle & (x < crossing)).sum(axis=1) % 2) == 1


def _contains(polygon, points):
    """Points strictly inside the polygon (shapely ``contains`` for points)."""
    points = np.atleast_2d(np.asarray(points, dtype=float))
    return _inside(points, polygon) & ~_on_boundary(points, polygon)


def _covers(polygon, points):
    """Points inside the polygon or on its outline."""
    points = np.atleast_2d(np.asarray(points, dtype=float))
    return _inside(points, polygon) | _on_boundary(points, polygon)


def _segments_cross(a0, a1, b0, b1):
    """Boolean matrix: segment i of A (a0[i]-a1[i]) meets segment j of B (touching counts)."""
    a0, a1, b0, b1 = (np.asarray(v, dtype=float) for v in (a0, a1, b0, b1))
    r = (a1 - a0)[:, None, :]
    s = (b1 - b0)[None, :, :]
    d = b0[None, :, :] - a0[:, None, :]
    denom = _cross(r, s)
    parallel = denom == 0
    safe = np.where(parallel, 1.0, denom)
    t = _cross(d, s) / safe
    u = _cross(d, r) / safe
    hit = ~parallel & (t >= 0) & (t <= 1) & (u >= 0) & (u <= 1)
    # collinear overlap
    collinear = parallel & (_cross(d, r) == 0)
    rr = (r * r).sum(-1)
    safe_rr = np.where(rr == 0, 1.0, rr)
    t0 = (d * r).sum(-1) / safe_rr
    t1 = t0 + (s * r).sum(-1) / safe_rr
    overlap = collinear & (np.maximum(t0, t1) >= 0) & (np.minimum(t0, t1) <= 1)
    return hit | overlap


def _polyline_meets_polygon(polygon, line):
    """True when a polyline shares a point with the polygon (shapely ``polygon.intersects(line)``)."""
    polygon = np.asarray(polygon, dtype=float)
    line = np.asarray(line, dtype=float)
    if _covers(polygon, line).any():
        return True
    return bool(_segments_cross(line[:-1], line[1:], polygon, np.roll(polygon, -1, axis=0)).any())


def _is_simple_polygon(points):
    """A closed ring without self-intersection (touching only at neighbouring edges' shared vertices)."""
    pts = np.asarray(points, dtype=float)
    if len(pts) > 1 and (pts[0] == pts[-1]).all():
        pts = pts[:-1]
    n = len(pts)
    if n < 3:
        return False
    a0, a1 = pts, np.roll(pts, -1, axis=0)
    crossing = _segments_cross(a0, a1, a0, a1)
    neighbours = np.zeros((n, n), dtype=bool)
    for i in range(n):
        neighbours[i, i] = neighbours[i, (i + 1) % n] = neighbours[i, (i - 1) % n] = True
    if (crossing & ~neighbours).any():
        return False
    # edges that share a vertex must not overlap each other
    for i in range(n):
        j = (i + 1) % n
        u, v = a1[i] - a0[i], a1[j] - a0[j]
        if _cross(u, v) == 0 and u @ v < 0:
            return False
    twice = (pts[:, 0] * np.roll(pts[:, 1], -1) - np.roll(pts[:, 0], -1) * pts[:, 1]).sum()
    return twice != 0


# ---- step 1: baselines ---------------------------------------------------------------------------------------------


def boundary_tracing(coords):
    """Moore-neighbour trace of the outline of one blob, as (row, column) pixels. ``coords`` are the blob's pixels.

    The blob must not have isolated points. The walk starts at the upper-left pixel and stops when it returns to the
    start pixel arriving from the start's backtrack pixel. Code from
    https://github.com/machine-shop/deepwings (as in Kraken).
    """
    mins = np.amin(coords, axis=0)
    maxs = np.amax(coords, axis=0)
    binary = np.zeros((maxs[0] - mins[0] + 3, maxs[1] - mins[1] + 3), dtype=np.uint8)
    y = coords[:, 0] - mins[0] + 1
    x = coords[:, 1] - mins[1] + 1
    binary[y, x] = 1
    idx_start = 0
    while True:
        start = (int(y[idx_start]), int(x[idx_start]))
        if binary[start[0] - 1:start[0] + 2, start[1] - 1:start[1] + 2].sum() > 1:
            break
        idx_start += 1
    if binary[start[0] + 1, start[1]] == 0 and binary[start[0] + 1, start[1] - 1] == 0:
        backtrack_start = (start[0] + 1, start[1])
    else:
        backtrack_start = (start[0], start[1] - 1)
    rows = binary.tolist()
    current, backtrack, boundary = start, backtrack_start, []
    while True:
        cy, cx = current
        neighbors = [(cy + dy, cx + dx) for dy, dx in _MOORE_OPS]
        i = neighbors.index(backtrack)
        neighbors = neighbors[i:] + neighbors[:i]
        idx = next((k for k, (ny, nx) in enumerate(neighbors) if rows[ny][nx]), 0)
        boundary.append(current)
        backtrack = neighbors[idx - 1]
        current = neighbors[idx]
        if current == start and backtrack == backtrack_start:
            break
    return np.array(boundary) + [mins[0] - 1, mins[1] - 1]


def _gaussian_kernel1d(sigma, order, radius):
    x = np.arange(-radius, radius + 1)
    phi = np.exp(-0.5 / sigma ** 2 * x ** 2)
    phi /= phi.sum()
    return (phi if order == 0 else -x / sigma ** 2 * phi)[::-1].copy()


def _sato(im):
    """Ridge filter (Sato tubeness, bright ridges negated as Kraken does) at scales 1, 3, 5, 7, 9; maximum over scales.

    One scale: Hessian of the Gaussian-smoothed image at sigma / sqrt(2), its larger eigenvalue (clipped at 0) times sigma squared.
    """
    x = -im.astype(np.float32, copy=False)
    best = None
    for sigma in range(1, 10, 2):
        sd = sigma / math.sqrt(2)

        def gauss(t, orders):
            return gaussian(t, sd, orders, mode="constant", truncate=8)

        gr, gc = gauss(x, (1, 0)), gauss(x, (0, 1))
        hrr, hrc, hcc = gauss(gr, (1, 0)), gauss(gr, (0, 1)), gauss(gc, (0, 1))
        largest = (hrr + hcc) / 2 + (hrc ** 2 + ((hrr - hcc) / 2) ** 2) ** 0.5
        scale = sigma ** 2 * largest.clip(min=0)
        best = scale if best is None else np.maximum(best, scale)
    return best


_ZHANG_LUT = np.array([
    0, 0, 0, 1, 0, 0, 1, 3, 0, 0, 3, 1, 1, 0, 1, 3, 0, 0, 0, 0, 0, 0, 0, 0, 2, 0, 2, 0, 3, 0, 3, 3,
    0, 0, 0, 0, 0, 0, 0, 0, 3, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2, 0, 0, 0, 3, 0, 2, 2,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    2, 0, 0, 0, 0, 0, 0, 0, 2, 0, 0, 0, 2, 0, 0, 0, 3, 0, 0, 0, 0, 0, 0, 0, 3, 0, 0, 0, 3, 0, 2, 0,
    0, 0, 3, 1, 0, 0, 1, 3, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1,
    3, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    2, 3, 1, 3, 0, 0, 1, 3, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    2, 3, 0, 1, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 3, 3, 0, 1, 0, 0, 0, 0, 2, 2, 0, 0, 2, 0, 0, 0,
], dtype=np.uint8)


def _skeletonize(mask):
    """Zhang-Suen thinning of a boolean image, as scikit-image does it (so the skeletons agree pixel for pixel).

    Every foreground pixel gets a code from its 8 neighbours (NW 1, N 2, NE 4, E 8, SE 16, S 32, SW 64, W 128); the table
    gives that neighbourhood a class 0 (keep), 1, 2 or 3 (removable). Pass one removes classes 1 and 3, pass two classes
    2 and 3, both judged on the image as it was before the pass; repeat until a round removes nothing.
    """
    img = np.pad(np.asarray(mask, dtype=np.uint8), 1)
    steps = ((-1, -1, 1), (-1, 0, 2), (-1, 1, 4), (0, 1, 8), (1, 1, 16), (1, 0, 32), (1, -1, 64), (0, -1, 128))
    removed = True
    while removed:
        removed = False
        for removable in ((1, 3), (2, 3)):
            r, c = np.nonzero(img)
            code = sum(img[r + dr, c + dc].astype(np.int32) * weight for dr, dc, weight in steps)
            drop = np.isin(_ZHANG_LUT[code], removable)
            if drop.any():
                img[r[drop], c[drop]] = 0
                removed = True
    return img[1:-1, 1:-1].astype(bool)


def _skeleton_paths(skeleton, endpoints):
    """Flood fill from every end point over the skeleton, all fronts growing together; where two fronts meet, the
    two half paths back to their end points form one path. Returns a list of (row, column) paths.

    Every skeleton pixel is taken from a waiting list once. The pixel taken is the first one waiting; the last waiting
    pixel is moved into the place it leaves; its unvisited skeleton neighbours (offsets in raster order) join the end of
    the list and belong to its front. A visited pixel next to a pixel of another front gives a path between the two
    end points; the first such meeting of a pair is kept. Background pixels are put on the list too (they only matter for
    where the list ends). For a single line the order does not matter; where a skeleton branches or loops it picks
    one of several equally short routes, and this order is the one scikit-image's flood fill uses, so the picks agree with Kraken.
    """
    height, width = skeleton.shape
    offsets = ((-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1))
    waiting, place, front, parent = [], {}, {}, {}
    ready = []  # (place, pixel) of waiting skeleton pixels; the smallest place is the next to take
    for index, (r, c) in enumerate(endpoints.tolist()):
        place[(r, c)] = len(waiting)
        waiting.append((r, c))
        heapq.heappush(ready, (place[(r, c)], (r, c)))
        front[(r, c)], parent[(r, c)] = index, None
    visited, best = set(), {}
    while ready:
        slot, u = heapq.heappop(ready)
        if place.get(u) != slot:
            continue
        last = waiting.pop()
        del place[u]
        if last != u:
            waiting[slot] = last
            place[last] = slot
            if skeleton[last]:
                heapq.heappush(ready, (slot, last))
        visited.add(u)
        for dr, dc in offsets:
            n = (u[0] + dr, u[1] + dc)
            if not (0 <= n[0] < height and 0 <= n[1] < width):
                continue
            if n in visited:
                if front[n] != front[u]:
                    best.setdefault((min(front[u], front[n]), max(front[u], front[n])), (u, n))
            elif n not in place:
                place[n] = len(waiting)
                waiting.append(n)
                if skeleton[n]:
                    front[n], parent[n] = front[u], u
                    heapq.heappush(ready, (place[n], n))

    def trace(pos):
        path = []
        while pos is not None:
            path.append(pos)
            pos = parent[pos]
        return path[::-1]

    return [np.array(trace(u) + trace(n)[::-1]) for u, n in best.values()]


def _extend_boundaries(baselines, bin_bl_map):
    """Move the end points of each baseline (row, column) out to the outline of the blob that contains it.

    The outline of every blob with 6 or more pixels is traced. For a baseline inside one outline, each end that lies in
    its interior is pushed backwards along the first (last) segment, up to 10 segment lengths, to the single
    place where that line crosses the outline (truncated to whole pixels). With none or several crossings the end stays.
    """
    _, blobs = _label8(bin_bl_map)
    outlines = []
    for _, coords in blobs:
        if len(coords) < 6:
            continue
        try:
            trace = boundary_tracing(coords)
        except Exception as error:
            logger.warning("Boundary tracing failed in baseline elongation: %s", error)
            continue
        trace = _despike(trace)
        if len(trace) > 3 and _area(trace) != 0:
            outlines.append(trace.astype(float))
    for baseline in baselines:
        pts = np.array(baseline, dtype=float)
        outline = next((o for o in outlines if _within_box(o, pts) and _line_within(o, pts)), None)
        if outline is None:
            continue
        for end, neighbour, index in ((0, 1, 0), (-1, -2, -1)):
            tip = pts[end]
            if not _contains(outline, tip)[0]:
                continue
            hits = _outline_crossings(outline, tip + 10 * (tip - pts[neighbour]), tip)
            if hits is not None and len(hits) == 1:
                baseline[index] = np.array(hits[0], dtype=int).tolist()
    return baselines


def _line_within(polygon, points):
    """True when a polyline stays inside the polygon: its vertices are inside or on the outline and no segment
    crosses the outline from one side to the other."""
    if not _covers(polygon, points).all():
        return False
    a0, a1 = points[:-1], points[1:]
    b0, b1 = polygon, np.roll(polygon, -1, axis=0)

    def side(p, q, r):
        return np.sign(_cross(q - p, r - p))

    s1 = side(a0[:, None], a1[:, None], b0[None])
    s2 = side(a0[:, None], a1[:, None], b1[None])
    s3 = side(b0[None], b1[None], a0[:, None])
    s4 = side(b0[None], b1[None], a1[:, None])
    return not ((s1 * s2 < 0) & (s3 * s4 < 0)).any()


def _within_box(polygon, points):
    return bool((points.min(axis=0) >= polygon.min(axis=0)).all() and (points.max(axis=0) <= polygon.max(axis=0)).all())


def _outline_crossings(outline, p, q):
    """Distinct points where segment p-q meets a closed outline; None when the segment runs along an edge."""
    a0, a1 = outline, np.roll(outline, -1, axis=0)
    r, s = q - p, a1 - a0
    denom = _cross(r, s)
    d = a0 - p
    parallel = denom == 0
    if (parallel & (_cross(d, r) == 0) & _segments_cross(p[None], q[None], a0, a1)[0]).any():
        return None
    safe = np.where(parallel, 1.0, denom)
    t = _cross(d, s) / safe
    u = _cross(d, r) / safe
    ok = ~parallel & (t >= 0) & (t <= 1) & (u >= 0) & (u <= 1)
    points = p + t[ok, None] * r
    if len(points) == 0:
        return points
    _, first = np.unique(np.round(points, 9), axis=0, return_index=True)
    return points[np.sort(first)]


def vectorize_lines(im, threshold=0.17, min_length=5, text_direction="horizontal", max_endpoints=400):
    """Baselines from the maps (start separator, end separator, baseline), each array (H, W).

    Returns a list of polylines of (x, y) points, each oriented by the separator maps (else left to right or top to bottom).
    """
    if text_direction not in ("horizontal", "vertical"):
        raise ValueError(f'Invalid text direction "{text_direction}"')
    st_map, end_map, bl_map = im[0], im[1], _sato(im[2])
    bin_bl_map = bl_map > threshold
    skeleton = _skeletonize(bin_bl_map)
    endpoints = np.transpose(np.where((_neighbour_sum(skeleton, 10) == 11) & skeleton))
    if len(endpoints) > max_endpoints:
        endpoints = _limit_endpoints(skeleton, endpoints, max_endpoints)
    if len(endpoints) < 2:
        return []
    lines = [_simplify(path, 3).astype(int).tolist() for path in _skeleton_paths(skeleton, endpoints)]
    lines = _extend_boundaries(lines, bin_bl_map)
    f_st_map = _maximum_filter(st_map, 20)
    f_end_map = _maximum_filter(end_map, 20)
    oriented = []
    for bl in lines:
        left, right = tuple(bl[0]), tuple(bl[-1])
        if f_st_map[left] - f_end_map[left] > 0.2 and f_st_map[right] - f_end_map[right] < -0.2:
            pass
        elif f_st_map[left] - f_end_map[left] < -0.2 and f_st_map[right] - f_end_map[right] > 0.2:
            bl = bl[::-1]
        elif text_direction == "horizontal":
            if bl[0][1] > bl[-1][1]:
                bl = bl[::-1]
        elif bl[0][0] > bl[-1][0]:
            bl = bl[::-1]
        if _length(bl) >= min_length:
            oriented.append([p[::-1] for p in bl])
    return oriented


def _limit_endpoints(skeleton, endpoints, max_endpoints, per_component=10):
    """Drop noisy skeleton pieces (more than `per_component` end points), then the smallest ones above the budget."""
    labels, _ = _label8(skeleton)
    owner = labels[endpoints[:, 0], endpoints[:, 1]]
    ids, counts = np.unique(owner, return_counts=True)
    count_of = dict(zip(ids.tolist(), counts.tolist()))
    valid = {i for i, n in count_of.items() if n <= per_component}
    if sum(count_of[i] for i in valid) > max_endpoints:
        sizes = np.bincount(labels.ravel())
        budget, chosen = 0, set()
        for i in sorted(valid, key=lambda i: sizes[i], reverse=True):
            if budget + count_of[i] > max_endpoints:
                break
            chosen.add(i)
            budget += count_of[i]
        valid = chosen
    return endpoints[np.isin(owner, list(valid))]


# ---- step 2: regions -----------------------------------------------------------------------------------------------


def vectorize_regions(im, threshold=0.5):
    """Region outlines from one probability map: a list of closed rings of (x, y) points, each simplified at 10 pixels.

    A blob that lies inside the outline of another is merged into it (dropped).
    """
    _, blobs = _label8(im > threshold)
    rings = []
    for _, coords in blobs:
        trace = boundary_tracing(coords)
        if len(trace) > 2:
            rings.append(trace.astype(float))
    kept = [r for i, r in enumerate(rings) if not any(i != j and _contains(o, r[0])[0] for j, o in enumerate(rings))]
    out = []
    for ring in kept:
        closed = np.vstack([ring, ring[:1]])
        out.append(_simplify(closed, 10, closed=True).astype(np.uint)[:, [1, 0]].tolist())
    return out


def is_in_region(line, region):
    """True when the midpoint of a baseline (x, y points) is inside the region polygon."""
    mid = _interpolate(line, [_length(line) / 2])
    return bool(_contains(np.asarray(region, dtype=float), mid)[0])


def scale_regions(regions, scale):
    if isinstance(scale, float):
        scale = (scale, scale)
    return [(np.array(region) * scale).astype("uint").tolist() for region in regions]


def scale_polygonal_lines(lines, scale):
    if isinstance(scale, float):
        scale = (scale, scale)
    return [((np.array(bl) * scale).astype("int").tolist(), (np.array(pl) * scale).astype("int").tolist())
            for bl, pl in lines]


# ---- step 3: polygons ----------------------------------------------------------------------------------------------


def sobel(image):
    """Gradient magnitude of Sobel edges (images in [0, 1] as floats; integers are divided by 255), as scikit-image."""
    image = np.asarray(image)
    image = image.astype(np.float32) / 255 if image.dtype.kind in "ui" else image.astype(np.float32, copy=False)
    smooth, edge = np.array([1, 2, 1]) / 4, np.array([1, 0, -1])
    horizontal = _correlate1d(_correlate1d(image, edge, 0), smooth, 1)
    vertical = _correlate1d(_correlate1d(image, edge, 1), smooth, 0)
    return np.sqrt((horizontal ** 2 + vertical ** 2) / 2)


class _Affine:
    """The scale-then-rotate-then-translate matrix used to level a line patch (scikit-image ``AffineTransform``)."""

    def __init__(self, rotation, scale, translation=(0.0, 0.0)):
        sx, sy = scale
        c, s = math.cos(rotation), math.sin(rotation)
        self.params = np.array([[sx * c, -sy * s, translation[0]], [sx * s, sy * c, translation[1]], [0, 0, 1]])

    def __call__(self, points):
        points = np.asarray(points, dtype=float)
        return points @ self.params[:2, :2].T + self.params[:2, 2]

    def inverse(self, points):
        return (np.asarray(points, dtype=float) - self.params[:2, 2]) @ np.linalg.inv(self.params[:2, :2]).T


def _rotate(image, angle, scale, cval):
    """Rotate a 2-D array by `angle` radians with x scaled by 1 / scale, padded with `cval`; returns (transform, image)."""
    rows, cols = image.shape
    tform = _Affine(angle, (1 / scale, 1))
    corners = tform.inverse(np.array([[0, 0], [0, rows - 1], [cols - 1, rows - 1], [cols - 1, 0]]))
    minc, minr = corners[:, 0].min(), corners[:, 1].min()
    out_rows, out_cols = corners[:, 1].max() - minr + 1, corners[:, 0].max() - minc + 1
    output_shape = tuple(int(o) for o in np.around((out_rows, out_cols)))
    tform = _Affine(angle, (1 / scale, 1), tform([[minc, minr]])[0])
    swapped = tform.params[[1, 0, 2], :][:, [1, 0, 2]]
    return tform, _warp_nearest(image, swapped[:2, :2], swapped[:2, 2], output_shape, cval)


def _ray_intersect_boundaries(rays, direction, aabb):
    """Where rays that start inside the box [0, aabb] leave it."""
    t = np.min([((aabb[i] if d > 0 else 0) - rays[:, i]) / d for i, d in enumerate(direction) if d != 0], axis=0)
    return rays + direction * np.maximum(t, 0)[:, None]


def _bresenham(p0, p1):
    """Pixels (row array, column array) of the integer line from p0 to p1 (both (row, column)); Bresenham's algorithm
    stepping along the longer axis, as scikit-image's ``draw.line``."""
    (r0, c0), (r1, c1) = (int(v) for v in p0), (int(v) for v in p1)
    dr, dc = abs(r1 - r0), abs(c1 - c0)
    sr, sc = (1 if r1 > r0 else -1), (1 if c1 > c0 else -1)
    steep = dr > dc
    r, c = r0, c0
    if steep:
        r, c, dr, dc, sr, sc = c, r, dc, dr, sc, sr
    d = 2 * dr - dc
    rows, cols = [], []
    for _ in range(dc):
        rows.append(c if steep else r)
        cols.append(r if steep else c)
        while d >= 0:
            r += sr
            d -= 2 * dc
        c += sc
        d += 2 * dr
    rows.append(r1)
    cols.append(c1)
    return np.array(rows), np.array(cols)


def make_polygonal_mask(polygon, shape):
    mask = Image.new("L", shape, 0)
    ImageDraw.Draw(mask).polygon([tuple(p) for p in polygon.astype(int).tolist()], fill=255, width=2)
    return mask


def _calc_seam(baseline, polygon, angle, im_feats, bias=150):
    """Cheapest path through the gradient map, left to right along a baseline, inside a polygon.

    The patch around the polygon gets a penalty growing with the distance from the baseline, everything outside the
    polygon is blocked, and the patch is rotated level (and shrunk to at most 600 pixels along the line). A dynamic
    programme then finds, column by column, the path that moves at most one row per column and costs least; its row is
    clipped to one standard deviation around its mean and rotated back.
    """
    MASK_VAL = 99999
    c_min, c_max = int(polygon[:, 0].min()), int(polygon[:, 0].max())
    r_min, r_max = int(polygon[:, 1].min()), int(polygon[:, 1].max())
    patch = im_feats[r_min:r_max + 2, c_min:c_max + 2].copy()
    mask = np.ones_like(patch)
    for a, b in zip(baseline[:-1] - (c_min, r_min), baseline[1:] - (c_min, r_min)):
        rr, cc = _bresenham((a[1], a[0]), (b[1], b[0]))
        ok = (rr >= 0) & (rr < mask.shape[0]) & (cc >= 0) & (cc < mask.shape[1])
        mask[rr[ok], cc[ok]] = 0
    dist_bias = _chessboard_distance(mask.astype(bool))
    mask = np.array(make_polygonal_mask(polygon - (c_min, r_min), patch.shape[::-1])) <= 128
    mask = _erode(mask, 2)
    patch[mask] = MASK_VAL
    patch += dist_bias * (np.mean(patch[patch != MASK_VAL]) / bias)
    extrema = baseline[(0, -1), :] - (c_min, r_min)
    extent = (c_max - c_min) if abs(np.cos(angle)) >= abs(np.sin(angle)) else (r_max - r_min)
    tform, rotated = _rotate(patch, angle, min(1.0, 600 / extent), MASK_VAL)
    x_offsets = np.sort(np.around(tform.inverse(extrema)[:, 0]).astype("int"))
    rotated = rotated[:, x_offsets[0]:x_offsets[1] + 1]
    rotated = np.pad(rotated, ((1, 1), (0, 0)), mode="constant", constant_values=np.inf)
    rows, cols = rotated.shape
    back = np.zeros((cols, rows - 2), dtype=int)
    column = rotated[1:-1, 0].copy()
    for i in range(1, cols):
        window = np.stack([np.concatenate([[np.inf], column[:-1]]), column, np.concatenate([column[1:], [np.inf]])])
        best = window.argmin(0)
        back[i] = best + np.arange(-1, rows - 3)
        column = window.min(0) + rotated[1:-1, i]
    seam = []
    j = int(np.argmin(column))
    for i in range(cols - 1, -1, -1):
        seam.append((i + x_offsets[0], j))
        j = back[i, j]
    seam = np.array(seam)[::-1]
    mean, std = seam[:, 1].mean(), seam[:, 1].std()
    seam[:, 1] = np.clip(seam[:, 1], mean - std, mean + std)
    seam = tform(seam).astype("int")
    seam = seam[seam.min(axis=1) >= 0, :]
    m = (seam < mask.shape[::-1]).T
    seam = seam[np.logical_and(m[0], m[1]), :]
    seam = seam[np.invert(mask[seam.T[1], seam.T[0]])]
    return seam + (c_min, r_min)


def _first_hits(origins, ends, polylines, grow=1.0):
    """For each ray origin -> end, the first point where it meets the outline of the polylines thickened by `grow`
    pixels (the outline on the side of the origin, rounded at the vertices), or the end of the ray when it meets none."""
    walls = [np.asarray(p, dtype=float) for p in polylines]
    a = np.concatenate([p[:-1] for p in walls])
    b = np.concatenate([p[1:] for p in walls])
    vertices = np.concatenate(walls)
    seg = b - a
    length = np.linalg.norm(seg, axis=1)
    live = length > 0
    a, seg, length = a[live], seg[live], length[live]
    normal = np.stack([-seg[:, 1], seg[:, 0]], axis=1) / length[:, None]
    origins = np.asarray(origins, dtype=float)
    ends = np.asarray(ends, dtype=float)
    r = (ends - origins)[:, None, :]
    # straight parts: the segment moved `grow` pixels to either side (a ray that starts within `grow` of the segment
    # leaves its band through the far side)
    rr = np.where((r * r).sum(-1) == 0, 1.0, (r * r).sum(-1))
    eps = 1e-9
    t_line = np.full((len(origins), len(a)), np.inf)
    for sign in (1.0, -1.0):
        d = a[None] + sign * grow * normal[None] - origins[:, None, :]
        denom = _cross(r, seg[None])
        safe = np.where(denom == 0, 1.0, denom)
        t = _cross(d, seg[None]) / safe
        u = _cross(d, r) / safe
        t_line = np.minimum(t_line, np.where((denom != 0) & (t >= -eps) & (t <= 1 + eps) & (u >= -eps) & (u <= 1 + eps), t, np.inf))
        # a ray that runs along the thickened outline meets it where the shared stretch begins
        along = (np.abs(denom) <= eps) & (np.abs(_cross(d, seg[None])) <= eps * length[None])
        t0 = (d * r).sum(-1) / rr
        t1 = ((d + seg[None]) * r).sum(-1) / rr
        overlap = along & (np.maximum(t0, t1) >= -eps) & (np.minimum(t0, t1) <= 1 + eps)
        t_line = np.minimum(t_line, np.where(overlap, np.maximum(np.minimum(t0, t1), 0), np.inf))
    t_line = t_line.min(axis=1)
    # rounded parts: circles of radius `grow` around every vertex; the first crossing into one
    vertices = np.unique(vertices, axis=0)
    w = origins[:, None, :] - vertices[None]
    qa = (r * r).sum(-1)
    qb = 2 * (w * r).sum(-1)
    qc = (w * w).sum(-1) - grow ** 2
    disc = qb ** 2 - 4 * qa * qc
    root = (-qb - np.sqrt(np.maximum(disc, 0))) / np.where(qa == 0, 1.0, 2 * qa)
    t_round = np.where((disc >= 0) & (root >= -eps) & (root <= 1 + eps), root, np.inf).min(axis=1)
    t = np.minimum(t_line, t_round)
    hit = np.isfinite(t)
    out = ends.copy()
    out[hit] = origins[hit] + np.maximum(t[hit], 0)[:, None] * (ends - origins)[hit]
    return out


def _calc_roi(line, bounds, others, p_dir):
    """The region around a baseline: from points every 10 pixels along it, rays up and down (perpendicular to its mean
    direction) end at the page border or at the first other line (baselines, region outlines) met on that side."""
    length = _length(line)
    ip_line = np.vstack([line[0], _interpolate(line, np.arange(10, length - 1, 10)), line[-1]])
    up = _ray_intersect_boundaries(ip_line, (p_dir * (-1, 1))[::-1], bounds + 1).astype("int")
    down = _ray_intersect_boundaries(ip_line, (p_dir * (1, -1))[::-1], bounds + 1).astype("int")
    upper_polygon = np.vstack([ip_line, up[::-1]])
    bottom_polygon = np.vstack([ip_line, down[::-1]])
    in_upper = [_polyline_meets_polygon(upper_polygon, o) for o in others]
    in_bottom = [_polyline_meets_polygon(bottom_polygon, o) and not u for o, u in zip(others, in_upper)]
    walls_up = [up] + [o for o, hit in zip(others, in_upper) if hit]
    walls_down = [down] + [o for o, hit in zip(others, in_bottom) if hit]
    env_up = _first_hits(ip_line, up, walls_up)
    env_down = _first_hits(ip_line, down, walls_down)
    return np.array(env_up, dtype="uint"), np.array(env_down, dtype="uint"), ip_line


def _offset_polyline(points, distance, side):
    """The polyline moved sideways by `distance` (side 'right' of its direction in x-right/y-up axes, or 'left'), with
    neighbouring offset segments joined at their intersection. None when the result would fold back on itself."""
    pts = np.asarray(points, dtype=float)
    keep = np.concatenate([[True], (np.diff(pts, axis=0) != 0).any(axis=1)])
    pts = pts[keep]
    if len(pts) < 2:
        return pts
    seg = np.diff(pts, axis=0)
    unit = seg / np.linalg.norm(seg, axis=1)[:, None]
    normal = np.stack([unit[:, 1], -unit[:, 0]], axis=1) if side == "right" else np.stack([-unit[:, 1], unit[:, 0]], axis=1)
    out = [pts[0] + distance * normal[0]]
    for k in range(1, len(pts) - 1):
        a0, a1 = pts[k - 1] + distance * normal[k - 1], pts[k] + distance * normal[k - 1]
        b0, b1 = pts[k] + distance * normal[k], pts[k + 1] + distance * normal[k]
        denom = _cross(a1 - a0, b1 - b0)
        vertex = pts[k] + distance * (normal[k - 1] + normal[k]) / 2
        if denom != 0:
            vertex = a0 + (a1 - a0) * (_cross(b0 - a0, b1 - b0) / denom)
        if np.linalg.norm(vertex - pts[k]) > 4 * distance:
            vertex = pts[k] + distance * (normal[k - 1] + normal[k]) / 2
        out.append(vertex)
    out.append(pts[-1] + distance * normal[-1])
    out = np.array(out)
    moved = np.diff(out, axis=0)
    if ((moved * seg).sum(axis=1) <= 0).any():
        return None
    return out


def _extract_patch(env_up, env_bottom, baseline, offset_baseline, end_points, dir_vec, offset, im_feats):
    """The polygon of one line: a seam above it, a seam below it, joined at the baseline's ends.

    The upper seam is cut between the offset baseline and the upper boundary, the lower one between the baseline and the
    lower boundary. Both are simplified at 5 pixels and moved 4 pixels outwards; the polygon between them is then cut
    to the region around the baseline (the two polygons from the baseline to the upper and lower boundary).
    """
    upper_polygon = np.concatenate((baseline, env_up[::-1]))
    bottom_polygon = np.concatenate((baseline, env_bottom[::-1]))
    upper_offset_polygon = np.concatenate((offset_baseline, env_up[::-1]))
    angle = np.arctan2(dir_vec[1], dir_vec[0])
    upper_seam = _simplify(_calc_seam(offset_baseline, upper_offset_polygon, angle, im_feats), 5)
    bottom_seam = _simplify(_calc_seam(baseline, bottom_polygon, angle, im_feats), 5)
    if offset:
        shifted = _offset_polyline(upper_seam, offset // 2, "right")
        upper_seam = upper_seam if shifted is None else shifted
        shifted = _offset_polyline(bottom_seam, offset // 2, "left")
        bottom_seam = bottom_seam if shifted is None else shifted
    upper_seam, bottom_seam = upper_seam.astype(int), bottom_seam.astype(int)
    polygon = np.concatenate(([end_points[0]], upper_seam, [end_points[-1]], bottom_seam[::-1]))
    if not _is_simple_polygon(polygon):
        polygon = np.concatenate(([end_points[-1]], upper_seam, [end_points[0]], bottom_seam))
    if not _is_simple_polygon(polygon):
        raise ValueError("Invalid bounding polygon computed")
    return _clip_to_region(polygon, (upper_polygon, bottom_polygon))


def _clip_to_region(polygon, regions, tolerance=1.0):
    """The part of `polygon` inside the union of `regions`, as a closed outline of (x, y) integer points.

    Both are filled as pixel masks in a window around them, the masks are combined, and the outline of the largest blob
    left is traced and simplified at `tolerance` pixels.
    """
    everything = np.vstack([polygon, *regions])
    x0, y0 = np.maximum(np.floor(everything.min(axis=0)).astype(int) - 1, 0)
    x1, y1 = np.ceil(everything.max(axis=0)).astype(int) + 2

    def fill(points):
        image = Image.new("L", (x1 - x0, y1 - y0), 0)
        ImageDraw.Draw(image).polygon([(float(x - x0), float(y - y0)) for x, y in points], fill=1)
        return np.array(image, dtype=bool)

    inside = fill(polygon) & (fill(regions[0]) | fill(regions[1]))
    _, blobs = _label8(inside)
    if not blobs:
        raise ValueError("Empty line polygon")
    coords = max((b for _, b in blobs), key=len)
    outline = boundary_tracing(coords)[:, ::-1] + (x0, y0)
    return _simplify(np.vstack([outline, outline[:1]]), tolerance, closed=True).astype(int)


def line_polygon(baseline, others, im_feats, offset=8):
    """The polygon around one baseline (x, y points) given the other lines (`others`, polylines of x, y points that
    must not be crossed) and the gradient map of the page. None when it cannot be computed."""
    try:
        bounds = np.array(im_feats.shape[::-1], dtype=float) - 1
        end_points = (baseline[0], baseline[-1])
        line = np.array(baseline, dtype=float)
        lengths = np.linalg.norm(np.diff(line.T), axis=0)
        p_dir = np.mean(np.diff(line.T) * lengths / lengths.sum(), axis=1)
        p_dir = p_dir.T / np.sqrt(np.sum(p_dir ** 2, axis=-1))
        env_up, env_bottom, ip_line = _calc_roi(line, bounds, others, p_dir)
        normal = np.array((p_dir[1], -p_dir[0]))
        depth = np.linalg.norm(env_up - ip_line, axis=1)
        offset_line = ip_line + np.clip(np.minimum(offset, depth - 2), 0, None)[:, None] * normal
        return _extract_patch(env_up, env_bottom, line.astype("int"), offset_line.astype("int"), end_points, p_dir,
                              offset, im_feats)
    except Exception as error:
        logger.warning("Polygonizer failed: %s", error)
        return None
