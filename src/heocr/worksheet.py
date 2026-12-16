"""Array operations for ruled sheets and QR finder detection. No optional geometry runtime."""

import numpy as np


def extreme(a, width, axis=0, origin=0, *, op=np.maximum):
    """Centered window over one axis with reflected edges and an optional offset."""
    left = width // 2 + origin
    pad = [(0, 0)] * a.ndim
    pad[axis] = left, width - 1 - left
    view = np.pad(a, pad, mode="symmetric")
    # Double the window at each step. A final overlap costs nothing for min/max.
    span = 1
    while span < width:
        step = min(span, width - span)
        head, tail = [slice(None)] * a.ndim, [slice(None)] * a.ndim
        head[axis], tail[axis] = slice(None, -step), slice(step, None)
        view = op(view[tuple(head)], view[tuple(tail)])
        span += step
    return view


def peaks(signal):
    """Centers of strong ridges, separated by 1.4% of page height and prominent on both sides."""
    edges = np.r_[0, np.flatnonzero(np.diff(signal)) + 1, len(signal)]
    start, end = edges[1:-2], edges[2:-1]
    high = (signal[start] >= .40) & (signal[start] > signal[start - 1]) & (signal[start] > signal[end])
    centers = ((start + end - 1) // 2)[high]
    blocked = np.zeros(len(signal), dtype=bool)
    gap = max(1, int(np.ceil(len(signal) * .014)))
    result = []
    for center in centers[np.argsort(signal[centers])[::-1]]:
        if blocked[center]:
            continue
        blocked[max(0, center - gap + 1):center + gap] = True
        height = signal[center]
        for side in (signal[center::-1], signal[center:]):
            higher = np.flatnonzero(side > height)
            base = side[:higher[0]] if len(higher) else side
            if float(height) - float(base.min()) < .17:
                break
        else:
            result.append(center)
    return np.array(sorted(result), dtype=int)


def sample_rows(tile, positions):
    """Linear interpolation down each column. Outside the crop is white."""
    valid = (positions >= 0) & (positions <= len(tile) - 1)
    pos = positions.clip(0, len(tile) - 1)
    row = pos.astype(np.intp)
    col = np.arange(tile.shape[1])
    f = pos - row
    values = tile[row, col] * (1 - f) + tile[(row + 1).clip(max=len(tile) - 1), col] * f
    return np.where(valid, values + .5, 255).astype(np.uint8)


def regions(ink):
    """4-connected foreground components by contiguous runs. Bound work on noisy images."""
    y, edge = np.nonzero(np.diff(np.pad(ink, ((0, 0), (1, 1))), axis=1))
    y, left, right = y[::2], edge[::2], edge[1::2]
    if len(y) > 200_000:
        return None
    parent = list(range(len(y)))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    # Each run joins all overlapping runs in the row above it.
    starts = np.searchsorted(y, np.arange(len(ink) + 1)).tolist()
    for row in range(1, len(ink)):
        prev, curr, end = starts[row - 1:row + 2]
        for i in range(curr, end):
            while prev < curr and right[prev] <= left[i]:
                prev += 1
            j = prev
            while j < curr and left[j] < right[i]:
                parent[root(i)] = root(j)
                j += 1
    roots = [root(i) for i in range(len(y))]
    _, labels = np.unique(roots, return_inverse=True)
    n = int(labels.max(initial=-1)) + 1
    if n > 100_000:
        return None
    h, w = ink.shape
    top, bottom = np.full(n, h), np.zeros(n, int)
    x0, x1 = np.full(n, w), np.zeros(n, int)
    np.minimum.at(top, labels, y)
    np.maximum.at(bottom, labels, y + 1)
    np.minimum.at(x0, labels, left)
    np.maximum.at(x1, labels, right)
    image = np.zeros((h, w + 1), dtype=np.int32)
    image[y, left] = labels + 1
    image[y, right] = -(labels + 1)
    np.cumsum(image, axis=1, out=image)
    return image[:, :w], [(slice(a, b), slice(c, d)) for a, b, c, d in zip(top, bottom, x0, x1)]
