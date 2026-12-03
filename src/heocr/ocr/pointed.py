"""Detect sustained niqqud in raster Hebrew print before OCR chooses its reader."""
from __future__ import annotations


HEIGHT, WIDTH = 320, 576
LINE_HEIGHT = 48
LINE_MARGIN = 6
LINE_STEP = LINE_HEIGHT + 2 * LINE_MARGIN
MAX_SAMPLE_EDGE = 1400
MAX_PAGES = 5
MIN_CROPS = 3


def page_indexes(pages: int) -> tuple[int, ...]:
    """Sample the ends and evenly spaced pages in between."""
    if pages <= MAX_PAGES:
        return tuple(range(pages))
    return tuple(i * (pages - 1) // (MAX_PAGES - 1) for i in range(MAX_PAGES))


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


def _pack_lines(original, x0, x1, lines, scale_x, scale_y):
    """Map layout coordinates back to source pixels and preserve line aspect ratio."""
    import numpy as np
    from PIL import Image

    left, right = round(x0 * scale_x), round(x1 * scale_x)
    samples = []
    paper_samples = []
    for top, bottom in lines:
        top, bottom = round(top * scale_y), round(bottom * scale_y)
        size = bottom - top
        if size <= 0 or right <= left:
            return None
        scale = LINE_HEIGHT / size
        extra = max(1, round(LINE_MARGIN / scale))
        y0, y1 = max(0, top - extra), min(original.height, bottom + extra)
        # Keep the rightmost text on long Hebrew lines. Limit the crop before
        # resizing rather than squashing an entire wide line into the input.
        x0 = max(left, right - round(WIDTH / scale))
        raw = original.crop((x0, y0, right, y1))
        width = max(1, min(WIDTH, round(raw.width * scale)))
        height = max(1, min(LINE_STEP, round(raw.height * scale)))
        resized = raw.resize((width, height), Image.Resampling.LANCZOS)
        paper_samples.append(float(np.percentile(np.asarray(resized), 80)))
        samples.append((resized, max(0, LINE_MARGIN - round((top - y0) * scale))))
    paper = round(float(np.median(paper_samples)))
    canvas = Image.new("L", (WIDTH, HEIGHT), paper)
    origin = (HEIGHT - len(samples) * LINE_STEP) // 2
    for i, (image, offset) in enumerate(samples):
        canvas.paste(image, (WIDTH - image.width, origin + i * LINE_STEP + offset))
    canvas.info['line_slots'] = tuple(origin + i * LINE_STEP for i in range(len(samples)))
    return canvas


def _strips(image):
    """Find disjoint strips of three to five adjacent text lines by ink geometry."""
    import numpy as np
    from PIL import Image, ImageFilter

    original = image if image.mode == "L" else image.convert("L")
    gray = original.copy()
    gray.thumbnail((MAX_SAMPLE_EDGE, MAX_SAMPLE_EDGE), Image.Resampling.BILINEAR)
    width, height = gray.size
    scale_x, scale_y = original.width / width, original.height / height
    if width < 100 or height < 100:
        return []
    # A local brightness comparison tolerates dull and uneven backgrounds.
    pixels = np.asarray(gray, dtype=np.int16)
    background = np.asarray(gray.filter(ImageFilter.BoxBlur(14)), dtype=np.int16)
    ink = (pixels < background - 19) & (pixels < 210)
    pad_x = max(3, width // 36)
    columns = [(x0 + pad_x, x1 + pad_x) for x0, x1 in _columns(ink[:, pad_x:width - pad_x])]
    windows = _strip_windows(original, ink, columns, scale_x, scale_y)
    if len(windows) < MIN_CROPS and width >= 300:
        # In a commentary layout, different columns have different baselines
        # and no uninterrupted gutter. Sampling narrow, disjoint bands recovers
        # lines that merge in a full-width projection.
        usable = width - 2 * pad_x
        columns = [(pad_x + i * usable // 3, pad_x + (i + 1) * usable // 3) for i in range(3)]
        alternate = _strip_windows(original, ink, columns, scale_x, scale_y)
        if len(alternate) > len(windows):
            windows = alternate
    # Cap work while covering the first, middle and last text on the page.
    windows.sort(key=lambda window: window[:2])
    if len(windows) > 9:
        windows = [windows[i * (len(windows) - 1) // 8] for i in range(9)]
    return [cut for _, _, cut in windows]


def _strip_windows(original, ink, columns, scale_x, scale_y):
    import numpy as np

    height = ink.shape[0]
    windows = []
    for x0, x1 in columns:
        column = ink[:, x0:x1]
        bands = _line_bands(column)
        if len(bands) < 3:
            continue
        # Avoid combining isolated titles, footers and separated panels.
        steps = [b[0] - a[0] for a, b in zip(bands, bands[1:])]
        regular = max(12, float(np.median(steps)) * 2.1)
        groups = [[]]
        for band in bands:
            if groups[-1] and band[0] - groups[-1][-1][0] > regular:
                groups.append([])
            groups[-1].append(band)
        for group in groups:
            for offset in range(0, len(group), 4):
                lines = group[offset:offset + 4]
                if len(lines) < 3:
                    continue
                top = max(0, lines[0][0] - 4)
                bottom = min(height, lines[-1][1] + 4)
                cols = np.flatnonzero(column[top:bottom].sum(axis=0) >= 2)
                if len(cols) < 45 or int(cols[-1] - cols[0]) < 90:
                    continue
                xl = max(x0, x0 + int(cols[0]) - 5)
                xr = min(x1, x0 + int(cols[-1]) + 6)
                packed = _pack_lines(original, xl, xr, lines, scale_x, scale_y)
                if packed is not None:
                    windows.append((top, xl, packed))
    return windows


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


def evidence(pages):
    """Test line marks until the final majority is determined."""
    import numpy as np

    strips = 0
    lines = []
    for image in pages:
        for crop in _strips(image):
            strips += 1
            pixels = np.asarray(crop, dtype=np.uint8)
            lines.extend(pixels[top:top + LINE_STEP] for top in crop.info['line_slots'])
    total = len(lines)
    if strips < MIN_CROPS:
        return strips, total, 0, 0
    needed = (total + 1) // 2
    marked = 0
    for checked, pixels in enumerate(lines, 1):
        marked += _marked_line(pixels)
        if marked >= needed or marked + total - checked < needed:
            return strips, total, marked, checked
    return strips, total, marked, total


def decision(strips, lines, marked, _checked):
    if strips < MIN_CROPS:
        return False, 'too_few_strips'
    if marked * 2 >= lines:
        return True, 'sustained_vowel_marks'
    return False, 'sparse_vowel_marks'
