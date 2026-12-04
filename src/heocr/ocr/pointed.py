"""Detect sustained niqqud in raster Hebrew print before OCR chooses its reader."""
from __future__ import annotations


WIDTH = 576
LINE_HEIGHT = 48
LINE_MARGIN = 6
LINE_STEP = LINE_HEIGHT + 2 * LINE_MARGIN


def _line_bands(ink):
    import numpy as np

    density = ink.mean(axis=1)
    rows = np.flatnonzero((density >= 0.022) & (density < 0.65))
    if not len(rows):
        return []
    runs = np.split(rows, np.flatnonzero(np.diff(rows) > 3) + 1)
    return [(int(run[0]), int(run[-1]) + 1) for run in runs if 3 <= run[-1] - run[0] + 1 <= 70]


def _columns(ink):
    """Split only on a genuine central gutter. Keep an unsplit page otherwise."""
    import numpy as np

    width = ink.shape[1]
    left, right = width // 3, 2 * width // 3
    empty = np.flatnonzero(ink[:, left:right].mean(axis=0) < 0.006) + left
    if not len(empty):
        return [(0, width)]
    runs = np.split(empty, np.flatnonzero(np.diff(empty) > 1) + 1)
    gutter = max(runs, key=len)
    if len(gutter) >= max(12, width // 42):
        return [(0, int(gutter[0])), (int(gutter[-1]) + 1, width)]
    return [(0, width)]


def _components(mask):
    """Bounding boxes and areas of 8-connected ink, joined a row at a time."""
    import numpy as np

    padded = np.pad(mask, ((0, 0), (1, 1)))
    y, edge = np.nonzero(padded[:, 1:] != padded[:, :-1])
    rows = y[::2].tolist()
    left = edge[::2].tolist()
    right = edge[1::2].tolist()
    parent = list(range(len(rows)))

    def root(index):
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    previous, start = 0, 0
    for i, row in enumerate(rows):
        if row != rows[start]:
            previous, start = start, i
        if previous == start or rows[previous] != row - 1:
            continue
        while previous < start and right[previous] < left[i]:
            previous += 1
        j = previous
        while j < start and left[j] <= right[i]:
            parent[root(j)] = root(i)
            j += 1
    boxes = {}
    for i, (row, lo, hi) in enumerate(zip(rows, left, right)):
        group = root(i)
        if group not in boxes:
            boxes[group] = [row, row + 1, lo, hi, hi - lo]
        else:
            box = boxes[group]
            box[1] = row + 1
            box[2] = min(box[2], lo)
            box[3] = max(box[3], hi)
            box[4] += hi - lo
    return boxes.values()


def _marked_line(pixels):
    import numpy as np

    paper = max(32., float(np.percentile(pixels[::8, ::8], 85)))
    dark = np.clip(1. - pixels.astype(np.float32) / paper, 0., 1.)
    level = max(.13, min(.30, float(np.quantile(dark, .96)) * .46))
    boxes = _components(dark >= level)
    body = [b for b in boxes if b[1] - b[0] >= 15 and 4 <= b[3] - b[2] <= 105 and b[4] >= 45]
    if len(body) < 5:
        return False
    letters = np.asarray(body)
    cap, baseline = np.median(letters[:, :2], axis=0)
    height = baseline - cap
    if height < 13:
        return False
    matched = set()
    for top, bottom, left, right, size in boxes:
        dy, dx = bottom - top, right - left
        if not (2 <= dy <= .47 * height and 2 <= dx <= .48 * height and 4 <= size <= .13 * height ** 2):
            continue
        x, y = (left + right) / 2, (top + bottom) / 2
        if baseline - .03 * height <= y <= baseline + .52 * height:
            distances = abs(letters[:, 1] - y)
        elif cap - .37 * height <= y <= cap + .02 * height:
            distances = abs(letters[:, 0] - y)
        else:
            continue
        near = np.flatnonzero((letters[:, 2] - 1 <= x) & (letters[:, 3] + 1 >= x)
                              & (distances <= .57 * height))
        if len(near):
            matched.add(int(near[np.argmin(distances[near])]))
    return len(matched) / len(letters) >= .18
