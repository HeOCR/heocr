"""A bounded raster hint for Hebrew print with sustained vowel marks."""
from __future__ import annotations

EDGE = 920
SOURCE_EDGE = 2400  # sampled lines are cut from the page at up to this size: at 920 px a phone photo's vowel dots are 1-2 px
MIN_MARKED = 4  # niqqud DEV photos: 4 -> 8 of 15 pages (A33), unpointed DEV (84 pages) at most 2 of 9 lines
SAMPLE_LINES = 9
MIN_LINES = 7
MIN_MARKED_SHARE = .33
WIDTH = 576
LINE_HEIGHT = 48
LINE_MARGIN = 6
LINE_STEP = LINE_HEIGHT + 2 * LINE_MARGIN


def page_indexes(count: int) -> tuple[int, ...]:
    if count < 3:
        return tuple(range(count))
    return (0, count // 2, count - 1)


def preview_pdf(page, edge):
    """Decode a simple scanned page at preview size when its JPEG covers it exactly."""
    from io import BytesIO
    from itertools import islice
    from PIL import Image
    from pypdfium2 import PdfImage

    if page.get_rotation() == 0:
        objects = tuple(islice(page.get_objects(max_depth=2), 2))
        if len(objects) == 1 and isinstance(image := objects[0], PdfImage):
            matrix = image.get_matrix()
            if (matrix.a > 0 and matrix.d > 0 and matrix.b == matrix.c == 0
                    and all(abs(a - b) < .1 for a, b in zip(page.get_bbox(), image.get_bounds()))
                    and image.get_filters() == ['DCTDecode']):
                try:
                    with Image.open(BytesIO(image.get_data())) as jpeg:
                        scale = min(1.0, edge / max(jpeg.size))
                        jpeg.draft('L', tuple(max(1, round(n * scale)) for n in jpeg.size))
                        return jpeg.copy()
                except (OSError, ValueError, Image.DecompressionBombError):
                    pass
    width, height = page.get_size()
    if min(width, height) <= 0:
        return None  # the PDF reader recovers the page's visible box
    scale = min(2.0, edge / max(width, height))
    return page.render(scale=scale, grayscale=True).to_pil()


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


def _line_windows(ink):
    """Use the strongest single column if the center of a double page is blank."""
    import numpy as np

    width = ink.shape[1]
    pad = width // 24
    columns = _columns(ink[:, pad:width-pad])
    groups = []
    for left, right in columns:
        left, right = left + pad, right + pad
        bands = []
        for top, bottom in _line_bands(ink[:, left:right]):
            columns_with_ink = np.flatnonzero(ink[top:bottom, left:right].sum(axis=0) >= 2)
            if len(columns_with_ink) < 32 or columns_with_ink[-1] - columns_with_ink[0] < 74:
                continue
            if bottom - top < 5:
                continue
            bands.append((top, bottom, left + int(columns_with_ink[0]), left + int(columns_with_ink[-1]) + 1))
        groups.append(bands)
    return max(groups, key=len, default=[])


def sample(image) -> tuple[int, int]:
    import numpy as np
    from PIL import Image, ImageFilter

    source = image.convert('L') if image.mode != 'L' else image.copy()
    source.thumbnail((SOURCE_EDGE, SOURCE_EDGE), Image.Resampling.BILINEAR)
    gray = source.copy()
    gray.thumbnail((EDGE, EDGE), Image.Resampling.BILINEAR)
    width, height = gray.size
    if min(width, height) < 100:
        return 0, 0
    ratio = source.width / width
    pixels = np.asarray(gray, dtype=np.int16)
    background = np.asarray(gray.filter(ImageFilter.BoxBlur(8)), dtype=np.int16)
    bands = _line_windows((pixels < background - 18) & (pixels < 215))
    if len(bands) < 3:
        return 0, 0
    n = min(SAMPLE_LINES, len(bands))
    marked = 0
    for index in range(n):
        pos = index * (len(bands)-1) // (n-1)
        top, bottom, left, right = bands[pos]
        height_of_body = bottom - top
        scale = LINE_HEIGHT / height_of_body
        margin = max(1, round(LINE_MARGIN / scale))
        left = max(0, left-3, right-round(WIDTH / scale))
        y0, y1 = max(0, top-margin), min(height, bottom+margin)
        raw = source.crop((round(left*ratio), round(y0*ratio), round(right*ratio), round(y1*ratio)))
        size = (min(WIDTH, max(1, round((right-left)*scale))),
                min(LINE_STEP, max(1, round((y1-y0)*scale))))
        line = raw.resize(size, Image.Resampling.LANCZOS if ratio > 1 else Image.Resampling.BILINEAR)
        marked += _marked_line(np.asarray(line, dtype=np.uint8))
    return n, marked
