"""Light text on dark boxes of a scanned page: section numbers in filled squares, white headings on a coloured bar.

A page is thresholded once for OCR, so the light letters inside a small dark box are taken for holes in a mark and
nothing is read there. The boxes are turned (dark letters on paper) in the image that OCR reads. Rules, tables and
blacked-out fields are still looked for on the page as it was.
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


def turn(image, scale: float, paper: int):
    """``(the image with its dark boxes of light text turned, their pixel boxes)``; the image itself when there is none.
    ``scale`` is pixels per point, ``paper`` the paper's grey level."""
    import numpy as np
    from PIL import Image

    gray = np.asarray(image.convert("L"))
    boxes = find(gray, scale, paper)
    if not boxes:
        return image, []
    out = gray.copy()
    for box, fill in boxes:
        _turn(out, gray, box, scale, fill, paper)
    return Image.fromarray(out), [box for box, _ in boxes]


def find(gray, scale: float, paper: int) -> list[tuple[list[int], float]]:
    """``(pixel box, grey level of its fill)`` of the flat dark fills that hold light letters."""
    import numpy as np

    from heocr.ocr.tickboxes import _blobs

    tile = max(3, round(TILE_PT * scale))
    rows, cols = gray.shape[0] // tile, gray.shape[1] // tile
    least = MIN_SIDE_PT * scale
    if rows < 3 or cols < 3:
        return []
    tiles = gray[:rows * tile, :cols * tile].reshape(rows, tile, cols, tile)
    dark = tiles.max(axis=(1, 3)) < paper - FILL_BELOW + FLAT
    if not dark.any():
        return []
    levels = tiles.mean(axis=(1, 3))
    solid = dark & (levels < paper - FILL_BELOW) & (tiles.std(axis=(1, 3)) <= FLAT)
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
    ways = [np.logical_or.accumulate(turned, axis=axis) for turned, axis in ((dark, 0), (dark[::-1], 0), (dark, 1), (dark[:, ::-1], 1))]
    return ways[0] & ways[1][::-1] & ways[2] & ways[3][:, ::-1]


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


def _turn(out, gray, box, scale: float, fill: float, paper: int) -> None:
    """Paint the box as paper with its light marks as ink."""
    import numpy as np

    x0, y0, x1, y1 = box
    part = gray[y0:y1, x0:x1].astype(np.float32)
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
MOST_READ = 60  # boxes of a page read to tell numbers from ticks


def without_numbers(engine, image, ticks: list, boxes: list[list[int]], dpi: float) -> list:
    """The tick boxes that are not a number in a dark square. ``image`` is the page with its dark boxes turned.

    A dark square with a light mark is a ticked box as well as the number of a section. The marks of ticked boxes are
    all alike, the numbers of sections differ: they count as numbers when two or more different ones are read."""
    import re

    from heocr.ocr import OcrUnavailable

    read = {}
    for i, tick in enumerate(ticks):
        x0, y0, x1, y1 = tick.bbox
        if len(read) >= MOST_READ:
            break
        box = next((b for b in boxes if b[0] <= (x0 + x1) / 2 <= b[2] and b[1] <= (y0 + y1) / 2 <= b[3]), None)
        if box is None:
            continue
        try:
            read[i] = "".join(line.text for line in engine.recognize(_alone(image, box), dpi=round(dpi), psm=7).lines).strip()
        except OcrUnavailable:
            return ticks
    numbers = {i: text for i, text in read.items() if re.fullmatch(NUMBER, text)}
    if len(set(numbers.values())) < 2:
        return ticks
    return [tick for i, tick in enumerate(ticks) if i not in numbers]


def _alone(image, box):
    """The box on a piece of paper of its own."""
    from PIL import Image

    from heocr.ocr.regions import paper_level

    part = image.convert("L").crop(tuple(box))
    pad = max(20, part.height // 3)
    out = Image.new("L", (part.width + 2 * pad, part.height + 2 * pad), paper_level(part))
    out.paste(part, (pad, pad))
    return out
