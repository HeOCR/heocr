"""Light text on dark boxes of a scanned page: section numbers in filled squares, white headings on a coloured bar.

A page is thresholded once for OCR, so the light letters inside a small dark box are taken for holes in a mark and
nothing is read there. Read each turned box separately after the original page has been read. The ink outside a box,
the page layout and the table grids keep their original readings.
"""
from __future__ import annotations

TILE_PT = 1.5  # the fill is looked for in square tiles this many points wide
FILL_BELOW = 60  # grey levels below the paper: the fill is at least this much darker
FLAT = 20  # grey levels over a tile of the fill: flat, as the dark parts of a photo are not
MIN_SIDE_PT = 9  # a box is at least this high and wide: a thick rule or a bold letter is less
LIGHTER = 60  # grey levels: the text is at least this much lighter than the fill
MIN_FILL = 0.35  # of the box is flat fill: the rest is its text and the soft edges
STEADY = 12  # grey levels between the box's own tiles: one fill, not shading, nor the fill of the box beside it
MOST_FILLS = 8  # different fills looked at on a page
MIN_EDGE = 0.9  # of each side of the box is fill: a rectangle, not a drawn shape
RIM_PT = 2.0  # the rim around the box, in points
RIM_PLAIN = 0.7  # of the rim is paper or another flat fill: a box on the page, not a part of a picture ...
LARGE_PT = (72.0, 24.0)  # ... unless it is this wide and high: no picture has so large a flat rectangle
LETTER_PT = (4.0, 60.0)  # the height of a light mark that can be a letter or a digit
LETTER_SHARE = 0.6  # of the light pixels are in such marks
LIGHT_SHARE = (0.01, 0.5)  # of the box is light: its text
ISLAND_PT = 12.0  # a light area this high and wide inside a box is paper of its own, as a button: it stays as it is
ISLAND_FILL = 0.75  # of its bounding box is flat: a large letter is less
ONE_HOLE = 0.8  # of its bounding box: one light mark this full, and not narrow, is the hole of a large letter as ם
UNEVEN = 0.06  # of the box is neither a flat fill nor beside its text: more is a picture
OWN_FILL = 0.6  # of the box's flat tiles have its own fill: a picture's go over into others
DARKER = 0.1  # of the light pixels: more pixels than this darker than the fill are print of its own, which turning would lose


def preview(image, scale: float) -> int | None:
    """Estimate paper on a small copy only if light ink has dark fill around it."""
    import numpy as np
    from PIL import Image

    from heocr.ocr.regions import paper_level
    from heocr.ocr.tickboxes import _blobs

    step = max(1, round(scale * TILE_PT))
    size = image.width // step, image.height // step
    if min(size) < 6:
        return None
    small = image.resize(size, Image.Resampling.NEAREST).convert("L")
    gray = np.asarray(small)

    # Join adjacent samples of a dark fill. Ignore isolated print and thin
    # rules. Leave room for the edges lost when sampling at tile spacing.
    high = np.maximum(gray[:-1], gray[1:])
    low = np.minimum(gray[:-1], gray[1:])
    high = np.maximum(high[:, :-1], high[:, 1:])
    low = np.minimum(low[:, :-1], low[:, 1:])
    flat = (high < 255 - FILL_BELOW + FLAT) & (high - low < LIGHTER // 2)
    solid = flat[:-1, :-1] & flat[1:, :-1] & flat[:-1, 1:] & flat[1:, 1:]
    # A small section number can split the fill into thin strips. Look
    # also for an isolated square containing a lighter stroke.
    if _number_square(gray, flat):
        return paper_level(small)
    for x, y, r, b in _blobs(solid, 1):
        if min(r - x, b - y) < 5:
            continue
        fill = solid[y:b, x:r]
        share = fill.mean()
        if share < MIN_FILL:
            continue
        part = gray[y:b + 2, x:r + 2]
        level = float(np.median(part[1:-1, 1:-1][fill]))
        light = part > level + LIGHTER - FLAT / 2
        area = light.mean()
        if area < LIGHT_SHARE[0] or light[1:-1, 1:-1].sum() < 2:
            continue
        # A long bar may fade from end to end. Its margins can be
        # much lighter than the median even though both are solid.
        if (r - x >= 4 * (b - y) and abs(int(part[0, 0]) - int(part[0, -1])) > STEADY
                and np.all(np.abs(part[0].astype(int) - part[-1]) <= 2 * STEADY)):
            return paper_level(small)
        if (part < level - LIGHTER).mean() > DARKER * area:
            continue
        # A few highlights in a textured patch are not a row of strokes.
        if min(part.shape) < 12 and (light.sum() < 5 or share < .5):
            continue
        if share < OWN_FILL and (np.abs(part - level) < FLAT).mean() < .75:
            continue
        broad = min(part.shape) * step > 2 * LETTER_PT[1] * scale
        if broad and area > .12:
            # A dense panel of print or a photo. Joined boxes of different
            # shades can also form a single region in the small copy.
            if share < .85:
                continue
        else:
            edges = (light[:2], light[-2:], light.T[:2], light.T[-2:])
            if any(edge.mean(axis=1).min() > (.3 if broad else .2) for edge in edges):
                continue
        return paper_level(small)
    return None


def _number_square(gray, dark):
    """An isolated square can be smaller than the wider heading search."""
    import numpy as np

    paper = gray > 255 - FILL_BELOW // 2
    for gap in (4, 6):
        if min(dark.shape) <= gap + 6:
            continue
        corners = dark[:-gap, :-gap] & dark[gap:, :-gap] & dark[:-gap, gap:] & dark[gap:, gap:]
        width = gap + 7
        isolated = (paper[:-width, :-width] & paper[width:, :-width]
                    & paper[:-width, width:] & paper[width:, width:])
        candidates = corners[3:-3, 3:-3] & isolated
        if not candidates.any():
            continue
        for y, x in zip(*np.nonzero(candidates)):
            patch = gray[y + 3:y + width - 2, x + 3:x + width - 2]
            edge = np.concatenate((patch[0], patch[-1], patch[1:-1, 0], patch[1:-1, -1]))
            if np.ptp(edge) > FLAT:
                continue
            surrounding = paper[y:y + width + 1, x:x + width + 1]
            if (surrounding[0].all() and surrounding[-1].all()
                    and surrounding[:, 0].all() and surrounding[:, -1].all()
                    and int(patch.max()) > int(edge.min()) + LIGHTER // 2):
                return True
    return False


def turn(image, scale: float, paper: int, *, warning_only=None):
    """``(the image with its dark boxes of light text turned, their pixel boxes)``; the image itself when there is none.
    ``scale`` is pixels per point, ``paper`` the paper's grey level. Pass the same warning_only set to recover."""
    import numpy as np
    from PIL import Image

    gray = np.asarray(image if image.mode == "L" else image.convert("L"))
    boxes = find(gray, scale, paper, warning_only=warning_only)
    if not boxes:
        return image, []
    out = gray.copy()
    turned = {}
    for box, fill in boxes:
        bar = _whole_bar(gray, box, scale, paper)
        if bar is not None:
            box, fill = bar
        key = tuple(box)
        if key not in turned:
            _turn(out, gray, box, scale, fill, paper)
            if warning_only and key in warning_only and not _letter_row(Image.fromarray(out).crop(key), scale):
                continue
            turned[key] = box
    return Image.fromarray(out), list(turned.values())


def find(gray, scale: float, paper: int, *, warning_only=None) -> list[tuple[list[int], float]]:
    """``(pixel box, grey level of its fill)`` of the flat dark fills that hold light letters."""
    import numpy as np

    tile = max(3, round(TILE_PT * scale))
    rows, cols = gray.shape[0] // tile, gray.shape[1] // tile
    least = MIN_SIDE_PT * scale
    if rows < 3 or cols < 3:
        return []
    tiles = gray[:rows * tile, :cols * tile].reshape(rows, tile, cols, tile)
    # A solid tile must be dark at both corners. Gather only those
    # candidates before computing the exact range, mean and deviation.
    limit = paper - FILL_BELOW + FLAT
    possible = (tiles[:, 0, :, 0] < limit) & (tiles[:, -1, :, -1] < limit)
    if not possible.any():
        return []
    y, x = np.nonzero(possible)
    values = tiles[y, :, x, :].reshape(len(y), -1)
    dark = values.max(axis=1) < limit
    values, y, x = values[dark], y[dark], x[dark]
    levels = np.zeros((rows, cols))
    levels[y, x] = values.mean(axis=1)
    solid = np.zeros_like(possible)
    solid[y, x] = (levels[y, x] < paper - FILL_BELOW) & (values.std(axis=1) <= FLAT)
    found = []
    for c0, r0, c1, r1, own in _fills(solid, levels, (least / tile - 2) ** 2):
        if (r1 - r0 + 2) * tile < least or (c1 - c0 + 2) * tile < least:
            continue
        mine = own[r0:r1, c0:c1]
        if mine.mean() < MIN_FILL:
            continue
        fill = float(np.median(levels[r0:r1, c0:c1][mine]))
        box = _edges(gray, [c0 * tile, r0 * tile, c1 * tile, r1 * tile], tile, (fill + paper) / 2)
        if box is None or min(box[2] - box[0], box[3] - box[1]) < least:
            continue
        large = box[2] - box[0] >= LARGE_PT[0] * scale and box[3] - box[1] >= LARGE_PT[1] * scale
        if not _even(solid, own, gray, box, tile, fill):
            continue
        if (large or _on_the_page(gray, solid, box, tile, scale, paper)) and _holds_letters(gray, box, scale, fill, paper):
            found.append((box, fill))
    if warning_only is not None:
        for box, profile in _faded_bars(gray, solid, levels, tile, scale, paper, found):
            warning_only.add(tuple(box))
            found.append((box, profile))
    return sorted(found, key=lambda item: -(item[0][2] - item[0][0]) * (item[0][3] - item[0][1]))  # a box on a box after it


def _fills(solid, levels, fewest: float):
    """``(first column, first row, end column, end row, the tiles of that fill)`` of the areas of one fill."""
    import numpy as np

    from heocr.ocr.tickboxes import _blobs

    left = solid.copy()
    for _ in range(MOST_FILLS):
        if left.sum() < max(1, fewest):
            return
        counts = np.bincount(levels[left].astype(int), minlength=256)
        most = int(np.convolve(counts, np.ones(5, dtype=int), mode="same").argmax())
        own = left & (np.abs(levels - most) <= STEADY)
        if not own.any():
            return
        left &= ~own
        for box in _blobs(own, 1):
            yield (*box, own)


def _edges(gray, box, tile: int, middle: float):
    """The box out to the edge of its fill, or None when a side is not a straight edge of fill."""
    import numpy as np

    x0, y0, x1, y1 = box
    left, top = max(0, x0 - tile), max(0, y0 - tile)
    window = gray[top:y1 + tile, left:x1 + tile] < middle
    ys = np.flatnonzero(window[:, x0 - left:x1 - left].mean(axis=1) >= MIN_EDGE)
    xs = np.flatnonzero(window[y0 - top:y1 - top].mean(axis=0) >= MIN_EDGE)
    if not ys.size or not xs.size or ys[0] > 2 * tile or xs[0] > 2 * tile:
        return None
    if ys[-1] < window.shape[0] - 1 - 2 * tile or xs[-1] < window.shape[1] - 1 - 2 * tile:
        return None
    return [int(left + xs[0]), int(top + ys[0]), int(left + xs[-1]) + 1, int(top + ys[-1]) + 1]


def _on_the_page(gray, solid, box, tile: int, scale: float, paper: int) -> bool:
    """Whether paper, or another flat fill, is around the box."""
    import numpy as np

    rim, gap = max(2, round(RIM_PT * scale)), max(1, round(0.5 * scale))
    x0, y0, x1, y1 = box
    top, left = max(0, y0 - gap - rim), max(0, x0 - gap - rim)
    part = gray[top:y1 + gap + rim, left:x1 + gap + rim]
    around = np.ones(part.shape, dtype=bool)
    around[max(0, y0 - gap - top):y1 + gap - top, max(0, x0 - gap - left):x1 + gap - left] = False
    if not around.any():
        return True  # the whole image
    light = part >= paper - FILL_BELOW / 2
    other = np.kron(solid[top // tile:(top + part.shape[0]) // tile + 1, left // tile:(left + part.shape[1]) // tile + 1],
                    np.ones((tile, tile), dtype=bool))[top % tile:, left % tile:][:part.shape[0], :part.shape[1]]
    plain = np.zeros(part.shape, dtype=bool)
    plain[:other.shape[0], :other.shape[1]] = other
    plain &= around & ~light
    if plain.any() and part[plain].std() > STEADY:
        return False  # fills of several levels: the box is a part of a picture
    return float((light | plain)[around].mean()) >= RIM_PLAIN


def _even(solid, own, gray, box, tile: int, fill: float) -> bool:
    """Whether the box is flat fill but for its light marks and what is right beside them."""
    import numpy as np

    c0, r0, c1, r1 = -(-box[0] // tile), -(-box[1] // tile), box[2] // tile, box[3] // tile
    flat, mine = solid[r0:r1, c0:c1], own[r0:r1, c0:c1]
    if not flat.any() or mine.sum() < OWN_FILL * flat.sum():
        return False
    tiles = gray[r0 * tile:r1 * tile, c0 * tile:c1 * tile].reshape(r1 - r0, tile, c1 - c0, tile)
    near = np.pad((tiles > fill + LIGHTER).any(axis=(1, 3)), 1)
    near = near | np.roll(near, 1, 0) | np.roll(near, -1, 0)
    near = (near | np.roll(near, 1, 1) | np.roll(near, -1, 1))[1:-1, 1:-1]
    return float((~flat & ~near).mean()) <= UNEVEN


def _inside(part, middle: float):
    """The pixels with fill on all four sides: not the paper at a round corner of the box."""
    import numpy as np

    dark = part < middle
    # The first and last dark pixel in each row and column delimit the
    # interior. An empty row or column cannot enclose any light marks.
    def between(rows):
        xs = np.arange(rows.shape[1], dtype=np.int32)
        left = rows.argmax(axis=1)
        right = rows.shape[1] - rows[:, ::-1].argmax(axis=1)
        return (xs >= left[:, None]) & (xs < right[:, None]) & rows.any(axis=1)[:, None]

    return between(dark) & between(dark.T).T


def _islands(light, scale: float):
    """The light areas inside a box that are no letters: a mask, or None."""
    import numpy as np

    from heocr.ocr.tickboxes import _blobs

    tile = max(3, round(TILE_PT * scale))
    rows, cols = light.shape[0] // tile, light.shape[1] // tile
    if min(rows, cols) * tile < ISLAND_PT * scale:
        return None
    solid = light[:rows * tile, :cols * tile].reshape(rows, tile, cols, tile).all(axis=(1, 3))
    mask = None
    for a, b, c, d in _blobs(solid, 1):
        if min(c - a, d - b) * tile >= ISLAND_PT * scale and solid[b:d, a:c].mean() >= ISLAND_FILL:
            mask = np.zeros(light.shape, dtype=bool) if mask is None else mask
            mask[max(0, b - 1) * tile:(d + 1) * tile, max(0, a - 1) * tile:(c + 1) * tile] = True
    return mask


def _holds_letters(gray, box, scale: float, fill: float, paper: int) -> bool:
    """Whether the light marks inside the box are as large as letters and stand clear of its edge."""
    from heocr.ocr.tickboxes import _blobs

    x0, y0, x1, y1 = box
    inset = max(2, round(0.75 * scale))
    part = gray[y0:y1, x0:x1]
    middle = (fill + paper) / 2
    light = (part > fill + LIGHTER) & _inside(part, middle)
    dark = part < fill - LIGHTER
    if (islands := _islands(light, scale)) is not None:
        light, dark = light & ~islands, dark & ~islands
    light = light[inset:-inset, inset:-inset]
    if not light.size or dark.sum() > DARKER * light.sum() or not LIGHT_SHARE[0] <= light.mean() <= LIGHT_SHARE[1]:
        return False
    letters = total = 0
    marks = _blobs(light, 1)
    if len(marks) == 1:
        a, b, c, d = marks[0]
        if light[b:d, a:c].mean() > ONE_HOLE and max(c - a, d - b) < 2.2 * min(c - a, d - b):
            return False
    height, width = light.shape
    for a, b, c, d in marks:
        ink = int(light[b:d, a:c].sum())
        total += ink
        if (LETTER_PT[0] * scale <= d - b <= LETTER_PT[1] * scale and (c - a) <= max(3 * (d - b), 0.8 * width)
                and not (a == 0 and c == width) and not (b == 0 and d == height)):
            letters += ink
    return total > 0 and letters >= LETTER_SHARE * total


def _faded_bars(gray, solid, levels, tile, scale, paper, found):
    """A steep fade may have no single shade wide enough to find a label.

    Look for a long strip with a gradual change across its width. Require
    paper on both ends and matching ramps above and below a row of letters.
    These extra candidates can only warn, never supply text.
    """
    import numpy as np

    from heocr.ocr.tickboxes import _blobs

    span = max(3, round(LETTER_PT[0] * 4 * scale / tile))
    if solid.shape[1] <= 2 * span:
        return
    change = np.abs(levels[:, :-span] - levels[:, span:])
    slope = solid[:, :-span] & solid[:, span:] & (change > 2) & (change < STEADY * 2)
    ramp = slope[:, :-span] & slope[:, span:]
    if not (ramp[:, 1:] & ramp[:, :-1]).any():
        return
    for x, y, r, b in _blobs(solid, 1):
        if not MIN_SIDE_PT * scale <= (b - y + 2) * tile <= 42 * scale or r - x < 4 * (b - y):
            continue
        if abs(levels[y, r - 1] - levels[y, x]) < STEADY:
            continue
        bounds = [x * tile, y * tile, r * tile, b * tile]
        if any(_overlap(bounds, box) for box, _ in found):
            continue
        box = _edges(gray, bounds, tile, paper - FILL_BELOW / 2)
        if box is None:
            continue
        bar = _whole_bar(gray, box, scale, paper, full=True)
        if bar is not None:
            yield bar


def _whole_bar(gray, box, scale, paper, *, full=False):
    """Join bands of one smooth horizontal fade only between two clear paper edges.

    Both long margins must trace the same fill across the whole bar. A
    neighbouring cell, a break or a picture leaves the original crop suspect.
    """
    import numpy as np

    x, y, r, b = box
    h = b - y
    inset = max(2, round(.7 * scale))
    if h < 4 * inset or h > 40 * scale or r - x < h:
        return None
    top = np.median(gray[y + inset:y + 2 * inset], axis=0)
    bottom = np.median(gray[b - 2 * inset:b - inset], axis=0)
    light = (top > paper - FILL_BELOW / 2) & (bottom > paper - FILL_BELOW / 2)
    left, right = np.flatnonzero(light[:x]), np.flatnonzero(light[r:])
    if not left.size or not right.size:
        return None
    a, c = int(left[-1]) + 1, int(right[0]) + r
    if c - a < 4 * h or (not full and x - a + c - r < inset * 2):
        return None
    top, bottom = top[a:c], bottom[a:c]
    profile = (top + bottom) / 2
    if (profile.max() >= paper - FILL_BELOW or abs(profile[0] - profile[-1]) < STEADY
            or np.max(np.abs(top - bottom)) > STEADY
            or np.max(np.abs(profile - np.linspace(profile[0], profile[-1], c - a))) > STEADY):
        return None
    return [a, y, c, b], profile.astype(np.float32)


def _turn(out, gray, box, scale: float, fill, paper: int) -> None:
    """Paint the box as paper with its light marks as ink."""
    import numpy as np

    x0, y0, x1, y1 = box
    part = gray[y0:y1, x0:x1].astype(np.float32)
    if isinstance(fill, np.ndarray):
        # Remove the changing background before applying the usual ink test.
        part = np.clip((part - fill) * (paper / (paper - fill)), 0, paper)
        fill = 0.
    inside = _inside(part, (fill + paper) / 2)
    light = part[inside & (part > fill + LIGHTER)]
    text = float(np.percentile(light, 75)) if light.size else 255.0
    share = np.clip((part - fill) / max(1.0, text - fill), 0, 1)
    islands = _islands(inside & (part > fill + LIGHTER), scale)
    share[(share < 0.15) | ~inside] = 0  # the grain of the fill, and the paper around it
    edge = max(1, round(0.4 * scale))  # the soft edge of the box would stay as a frame
    share[:edge] = share[-edge:] = 0
    share[:, :edge] = share[:, -edge:] = 0
    a, b, c, d = max(0, y0 - edge), y1 + edge, max(0, x0 - edge), x1 + edge
    rim = np.ones((min(b, gray.shape[0]) - a, min(d, gray.shape[1]) - c), dtype=bool)
    rim[y0 - a:y1 - a, x0 - c:x1 - c] = False
    out[a:b, c:d][rim] = paper
    done = np.round(paper * (1 - share)).astype(np.uint8)
    out[y0:y1, x0:x1] = done if islands is None else np.where(islands, gray[y0:y1, x0:x1], done)


NUMBER = r"\d{1,3}(?:[.\-/]\d{1,3})*[.)]?"
MOST_READ = 60  # bound the number of separate crops on a page


def _alone(image, box):
    """The box on a piece of paper of its own."""
    from PIL import Image

    from heocr.ocr.regions import paper_level

    part = image.crop(tuple(box)).convert("L")
    pad = max(20, part.height // 3)
    out = Image.new("L", (part.width + 2 * pad, part.height + 2 * pad), paper_level(part))
    out.paste(part, (pad, pad))
    return out


def _overlap(a, b):
    return max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))


def _inside_box(a, b, slack=1.0):
    return a[0] >= b[0] - slack and a[1] >= b[1] - slack and a[2] <= b[2] + slack and a[3] <= b[3] + slack


def _union(a, b):
    return [min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3])]


def _size(text):
    return sum(not c.isspace() for c in text)


def _beside(blocks, box, tick):
    """One Hebrew line starts just to the left. Only a tick at this exact position can be replaced."""
    from heocr.ocr.tickboxes import SIGNS

    x, y, right, bottom = box
    height = bottom - y
    found = []
    for block in blocks:
        for line in block.lines or ():
            a, b, c, d = line.bbox
            if not b - height * .2 <= (y + bottom) / 2 <= d + height * .2:
                continue
            if (block.kind != "text" or block.source != "ocr" or block.repairs or block.checks
                    or line.direction != "rtl" or sum("א" <= s <= "ת" for s in line.text) < 3
                    or not .3 * height <= d - b <= 1.8 * height or a >= x):
                continue
            if tick:
                if (not line._inserted or not tick.state or not line.text.startswith(tick.state + " ")
                        or abs(c - right) > .25 * height):
                    continue
            elif not 0 <= x - c <= 2 * height or line.text[:1] in SIGNS or line.text[:1].isdigit():
                continue
            if block.text == "\n".join(l.text for l in block.lines):
                found.append((block, line))
    return found[0] if len(found) == 1 else None


def _sections(blocks, image, boxes, scale, ticks, numbers, stop):
    """Read only aligned compact boxes. One mark, or repetitions of the same mark, may be a tick."""
    import re

    from heocr.ocr import OcrUnavailable

    candidates = []
    for pixels, box in boxes:
        x, y, right, bottom = box
        if not .6 <= (right - x) / (bottom - y) <= 3 or bottom - y > 36:
            continue
        if any(b.cells and b.bbox and _overlap(b.bbox, box) for b in blocks):
            continue
        nearby = [t for t in ticks if _overlap(t.bbox, pixels)]
        if nearby and (len(nearby) > 1 or not _inside_box(nearby[0].bbox, pixels, scale)):
            continue
        tick = nearby[0] if nearby else None
        target = _beside(blocks, box, tick)
        if target and not any(l is not target[1] and l.text and _overlap(l.bbox, box) for b in blocks for l in b.lines or ()):
            candidates.append((pixels, box, tick, *target))

    def aligned(a, b):
        h = a[3] - a[1]
        return (abs(a[2] - b[2]) <= .4 * h and abs(h - (b[3] - b[1])) <= .2 * h and abs(a[1] - b[1]) > h)

    readings = []
    for pixels, box, tick, block, line in candidates:
        if stop():
            break
        if not any(aligned(box, other[1]) for other in candidates):
            continue
        try:
            result = numbers().recognize(_alone(image, pixels), dpi=round(scale * 72), psm=7)
        except OcrUnavailable:
            return []
        if len(result.lines) == 1 and re.fullmatch(NUMBER, text := result.lines[0].text.strip()):
            readings.append((box, tick, block, line, text))
    return [item for item in readings if any(aligned(item[0], other[0]) and item[4].rstrip(".)") != other[4].rstrip(".)")
                                            for other in readings)]


def _prefix(block, line, box, tick, text):
    """Keep the ordinary line reading and move its word and number spans with it."""
    prefix = text + " "
    shift = len(prefix) - (2 if tick else 0)
    line.text = prefix + line.text[2 if tick else 0:]
    line.bbox = _union(line.bbox, box)
    line._inserted = True
    if line.number_boxes:
        line.number_boxes = [dict(item, start=item["start"] + shift, end=item["end"] + shift) for item in line.number_boxes]
    line._align_words()
    block.text = "\n".join(l.text for l in block.lines)
    block.bbox = _union(block.bbox, box)
    return len(text) - int(tick is not None)


def _heading(reader, image, scale, seen):
    """A short Hebrew heading, with the same reading on tight and padded line crops."""
    import re

    import numpy as np
    from PIL import ImageOps

    gray = np.asarray(image)
    mask = gray < 140
    rows = np.flatnonzero(mask.sum(axis=1) >= max(2, scale))
    if not len(rows):
        return None
    bands = np.split(rows, np.flatnonzero(np.diff(rows) > max(2, .8 * scale)) + 1)
    if len(bands) > 3:
        return None
    crops = []
    for band in bands:
        y, end = int(band[0]), int(band[-1]) + 1
        xs = np.flatnonzero(mask[y:end].sum(axis=0) >= 2)
        if not len(xs) or not 4 * scale <= end - y <= 36 * scale:
            return None
        part = image.crop((int(xs[0]), y, int(xs[-1]) + 1, end))
        if not 1.4 <= part.width / part.height <= 65:
            return None
        crops.extend(ImageOps.expand(part, max(2, round(pad * part.height)), fill=255) for pad in (.10, .22))
    readings = reader.read_many(crops)
    seen.extend(r.text for r in readings if r and r.text and sum(c.isalpha() for c in r.text) >= 3)
    result = []
    for a, b in zip(readings[::2], readings[1::2], strict=True):
        if (not a or not b or a.text != b.text or min(a.confidence or 0, b.confidence or 0) < .94
                or not re.fullmatch(r"""[א-ת "'״׳|.,:()־–-]+""", a.text) or not re.search("[א-ת]{2}", a.text)):
            return None
        result.append(a.text.strip())
    return "\n".join(result)


def _header(tables, box):
    """The box must line up with a single first-row cell. Grid detection may split a multi-line heading."""
    if len(tables) != 1 or not tables[0].cells or tables[0].source != "ocr":
        return None
    x, y, right, bottom = box
    matches = []
    for cell in tables[0].cells[0]:
        if not cell or not cell.bbox:
            continue
        a, b, c, d = cell.bbox
        if (max(abs(a - x), abs(c - right), abs(b - y)) <= 2 and d <= bottom + 2
                and not cell.readings and not cell.number_boxes and not cell._scan_digits
                and set(cell.flags) <= {"ocr_empty_with_ink", "crnn_cell_read", "ocr_word_order"}):
            matches.append(cell)
    return matches[0] if len(matches) == 1 else None


def _already_read(blocks, readings):
    """An independent line can carry the label even when its recorded box misses the fill."""
    def key(text):
        return "".join(c for c in text if c.isalnum()).casefold()

    labels = {key(text) for text in readings if text}
    return bool(labels) and any(key(line.text) in labels for block in blocks for line in block.lines or ())


def _placed_letters(blocks, cell_lines, box):
    """Locate surviving pieces in unruled cells, including headings spanning rows."""
    import re

    live = {id(c) for block in blocks for row in block.cells or () for c in row if c and c.text}
    placed = []
    for cell, text, rect in cell_lines:
        if id(cell) not in live or not _overlap(rect, box) or sum(c.isalpha() for c in text) < 2:
            continue
        if text not in cell.text.splitlines():
            continue
        # Keep the warning if a word switches script mid-word or the lines
        # came out in the opposite order to the ink.
        if re.search("[a-zA-Z][א-ת]|[א-ת][a-zA-Z]", text):
            return []
        if any(other is cell and prev[1] > rect[1] for other, prev in placed):
            return []
        placed.append((cell, rect))
    return [rect for _, rect in placed]


def _letter_row(part, scale, covered=(), origin=(0, 0)):
    """Require separate glyphs of comparable height on a baseline. A single icon is not a missing word."""
    import numpy as np

    from heocr.ocr.tickboxes import _blobs

    mask = np.asarray(part) < 140
    glyphs = []
    for x, y, r, b in _blobs(mask, 1):
        h = b - y
        if (4 * scale <= h <= 36 * scale and .1 * h <= r - x <= 1.6 * h
                and .1 <= mask[y:b, x:r].mean() <= .9):
            if covered:
                cx = (origin[0] + (x + r) / 2) / scale
                cy = (origin[1] + (y + b) / 2) / scale
                if any(left <= cx <= right and top <= cy <= bottom for left, top, right, bottom in covered):
                    continue
            glyphs.append((x, b, r, h))
    if len(glyphs) > 300:  # dense texture or a panel of prose, not a short label
        return False
    for _, b, _, h in glyphs:
        row = [(a, c) for a, d, c, height in glyphs if abs(d - b) <= .25 * h and .65 * h <= height <= 1.4 * h]
        if len(row) >= 3 and max(c for a, c in row) - min(a for a, c in row) >= 1.6 * h:
            return True
    return False


def _uncertain_edge(gray, pixels, scale):
    """Check the untouched scan. Turning a crop erases strokes that run into its frame.

    On a shaded bar the detector can stop between two letters where the fill
    changes shade. A strip of the same fill beyond the cut is not a boundary.
    """
    import numpy as np

    x, y, r, b = pixels
    margin = max(2, round(1.25 * scale))
    rim = max(2, round(.65 * scale))
    for plane, start, end, top, bottom in ((gray, x, r, y, b), (gray.T, y, b, x, r)):
        strip = plane[top:bottom]
        for edge, step in ((start, 1), (end - 1, -1)):
            if not 0 <= edge - step * margin < strip.shape[1]:
                return True
            inside = strip[:, edge + step * np.arange(min(2 * margin, end - start))]
            outside = strip[:, edge - step * margin].astype(float)
            fill = float(np.median(inside))
            # A continuous rule, dark or light, separates same-coloured cells.
            # Ignore the continuous strip of paper at a soft edge as well.
            dark_rule = (inside < fill - 2 * STEADY).mean(axis=0) >= MIN_EDGE
            light_rule = (inside > fill + 2 * STEADY).mean(axis=0) >= MIN_EDGE
            if not (dark_rule | light_rule).any() and np.mean(np.abs(outside - fill) <= STEADY) >= .4:
                return True
            bright = inside[:, :rim] > fill + LIGHTER
            if np.count_nonzero(bright[:, ~light_rule[:rim]].any(axis=1)) >= max(2, scale):
                return True
    return False


def _label(blocks, first, page, box, pixels, image, scale, reader, seen, uncertain):
    """Recover an unoccupied label or a header. Never replace the text of a line crossing the box."""
    from PIL import Image

    from heocr.contract import Block, Line

    here = blocks[first:]
    tables = [block for block in here if block.cells and block.bbox and _overlap(box, block.bbox)]
    occupied = [block for block in here if any(l.text and _overlap(l.bbox, box) for l in block.lines or ())]
    vertical = box[3] - box[1] > 6 * (box[2] - box[0])
    cell = _header(tables, box) if tables else None
    if tables and (not cell or occupied or vertical):
        return None
    if occupied:
        # A vertical caption can be broken up into a stack of detached single glyphs.
        if not vertical or sum(len(b.lines) for b in occupied) < 4:
            return None
        for block in occupied:
            if (block.kind != "text" or block.source != "ocr" or block.checks or block.repairs
                    or any(not _inside_box(l.bbox, box) or len(l.text.strip()) > 2 or l._inserted or l.number_boxes
                           for l in block.lines)):
                return None
    part = image.crop(tuple(pixels))
    if vertical:
        views = [part.transpose(angle) for angle in (Image.Transpose.ROTATE_90, Image.Transpose.ROTATE_270)]
        choices = [text for view in views if (text := _heading(reader, view, scale, seen))]
        text = choices[0] if len(choices) == 1 else None
    else:
        text = _heading(reader, part, scale, seen)
    if uncertain or not text or _size(text) < 3 or _already_read(here, [text]):
        return None
    if cell:
        # Only the header may change, even when its fill extends into the next row.
        if text == cell.text or any(ch.isdigit() for ch in cell.text):
            return None
        old = cell.text.strip()
        if old and not text.startswith(old + " ") and not text.startswith(old + "\n"):
            from difflib import SequenceMatcher

            # Do not trade a complete header for another plausible reading of the same length.
            if "\n" not in text or SequenceMatcher(None, old, text.splitlines()[0]).ratio() < .8:
                return None
        if any(c and c.bbox and c.text.strip() and _overlap(c.bbox, box) and c.text.strip() in text
               for row in tables[0].cells[1:] for c in row):
            return None  # another row already owns part of that reading
        delta = _size(text) - _size(cell.text)
        cell.text = text
        cell.flags = ["crnn_cell_read", "ocr_dark_box_read"]
        return delta
    if "\n" in text:
        return None  # a text block needs a separate location for each line
    replace = {id(b) for b in occupied}
    delta = _size(text) - sum(_size(b.text) for b in occupied)
    at = next((i for i, b in enumerate(here) if id(b) in replace or
               (not vertical and b.bbox and b.bbox[1] > box[1])), len(here))
    label = Block(kind="text", text=text, lines=[Line(text, box)], source="ocr", tool=reader.version, page=page,
                  bbox=list(box), direction="rtl", flags=["ocr_unverified"],
                  ocr={"engine": "crnn", "model_sha256": reader.sha256, "status": "unverified", "dpi": round(scale * 72, 1)})
    here.insert(at, label)
    blocks[first:] = [b for b in here if id(b) not in replace]
    return delta


def recover(blocks, first, page, image, boxes, scale, ticks, numbers, reader, stop, *, original, cell_lines=None, warning_only=()):
    """Read only the turned crops. Return successful boxes, character delta, remaining ticks and unplaced ink."""
    import numpy as np

    gray = np.asarray(original)
    pairs = [(pixels, [v / scale for v in pixels]) for pixels in boxes]
    uncertain = {tuple(pixels) for pixels in boxes[:MOST_READ]
                 if tuple(pixels) in warning_only or _uncertain_edge(gray, pixels, scale)}
    complete = [pair for pair in pairs[:MOST_READ] if tuple(pair[0]) not in uncertain]
    sections = _sections(blocks[first:], image, complete, scale, ticks, numbers, stop)
    done, claimed = set(), set()
    delta = 0
    for box, tick, block, line, text in sections:
        if id(line) in claimed:
            continue
        delta += _prefix(block, line, box, tick, text)
        claimed.add(id(line))
        done.add(tuple(box))
        if tick:
            ticks = [other for other in ticks if other is not tick]
    missed = []
    for pixels, box in pairs[:MOST_READ]:
        if tuple(box) in done or any(_overlap(t.bbox, pixels) for t in ticks):
            continue
        width, height = box[2] - box[0], box[3] - box[1]
        if any(c and "redaction_box" in c.flags and c.bbox and _overlap(c.bbox, box)
               for b in blocks[first:] for row in b.cells or () for c in row):
            continue
        seen = []
        clipped = tuple(pixels) in uncertain
        if stop():
            break
        if reader and (width >= 1.2 * height or height > 6 * width):
            change = _label(blocks, first, page, box, pixels, image, scale, reader, seen, clipped)
            if change is not None:
                done.add(tuple(box))
                delta += change
                continue
        if (not seen and not clipped) or _already_read(blocks[first:], seen):
            continue
        if any(l.text and _overlap(l.bbox, box) for b in blocks[first:] for l in b.lines or ()) or any(
                c and c.text and c.bbox and _overlap(c.bbox, box) for b in blocks[first:] for row in b.cells or () for c in row):
            continue
        covered = _placed_letters(blocks[first:], cell_lines, box) if cell_lines else ()
        if _letter_row(image.crop(tuple(pixels)), scale, covered, pixels):
            missed.append(box)
    return len(done), delta, ticks, missed
