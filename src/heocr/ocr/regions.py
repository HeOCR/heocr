"""Shared accounting for images and image regions read by OCR: ink, masking and limits.

Used by the PDF route (image regions on text-layer pages, and whole pages) and by the DOCX route
(embedded images). Every threshold is a named constant. They are provisional, tuned on
open synthetic data and the development split, and not measured on a held-out set yet.
"""

from __future__ import annotations

import math
from array import array

RENDER_DPI = 300
# Rendering is capped at this many pixels (heocr-engine uses 40 M); the dpi drops to fit.
MAX_RENDER_PIXELS = 40_000_000
# After masking the layer's characters, a region needs this much ink (grey level below INK_LEVEL)
# to be worth OCR: at least MIN_INK_PIXELS, and MIN_INK_SHARE of its area.
INK_LEVEL = 160
MIN_INK_PIXELS = 50
MIN_INK_SHARE = 0.0005
# Within a page sent to region OCR, regions under this share of the page are counted, not recognized.
REGION_MIN_PAGE_SHARE = 0.01
# OCR is "short for its ink" when at least this many dark pixels, and this share of all dark
# pixels, lie outside every line it read (provisional; tuned on D-bench and dev only).
SHORT_INK_MIN_PX = 5000
SHORT_INK_SHARE = 0.5
# Image regions smaller than this (in rendered pixels, either side) are icons, not text.
MIN_REGION_PX = 24
# Region OCR below this mean word confidence is stray marks from logos and drawings: such readings are
# single characters and punctuation, while real labels are read with high confidence.
REGION_MIN_CONFIDENCE = 50.0


def paper_level(image) -> int:
    """The paper's grey level: the most common level in the lighter half of the image.

    Masks painted before OCR use it, never pure white: on a scan whose paper is grey, a white
    patch is the lightest thing in the image, and a global threshold (Tesseract's Otsu) then puts
    the whole paper on the ink side, and the text around the patch disappears with it.
    """
    histogram = image.convert("L").histogram()
    if not any(histogram[128:]):
        return 255  # no paper to match (a dark photo, a solid fill): white, as before
    return max(range(128, 256), key=lambda v: histogram[v])


def mask_layer_text(crop, origin: tuple[float, float], scale: float, boxes) -> tuple[object, int]:
    """Paint the text layer's character boxes in the paper's grey inside an image crop.

    ``origin`` is the crop's top-left corner in page points; ``boxes`` are character boxes in
    points. Returns the masked image and the number of characters masked.
    """
    from PIL import ImageDraw

    image = crop.convert("L")
    paper = paper_level(image)
    draw = ImageDraw.Draw(image)
    width, height = image.size
    masked = 0
    for x0, y0, x1, y1 in boxes:
        left, top = (x0 - origin[0]) * scale - 1, (y0 - origin[1]) * scale - 1
        right, bottom = (x1 - origin[0]) * scale + 1, (y1 - origin[1]) * scale + 1
        if right <= 0 or bottom <= 0 or left >= width or top >= height:
            continue
        draw.rectangle([left, top, right, bottom], fill=paper)
        masked += 1
    return image, masked


def has_ink(image) -> bool:
    """Whether a grey image holds anything darker than paper, beyond a few stray pixels."""
    histogram = image.histogram()
    dark = sum(histogram[:INK_LEVEL])
    return dark >= max(MIN_INK_PIXELS, MIN_INK_SHARE * image.size[0] * image.size[1])


def ink_outside(image, boxes_px, pad: int = 2) -> tuple[int, int]:
    """Dark pixels in a grey image, in total and outside the given boxes (OCR line boxes)."""
    from PIL import ImageDraw

    total = sum(image.histogram()[:INK_LEVEL])
    if not total:
        return 0, 0
    rest = image.copy()
    draw = ImageDraw.Draw(rest)
    for x0, y0, x1, y1 in boxes_px:
        draw.rectangle([x0 - pad, y0 - pad, x1 + pad, y1 + pad], fill=255)  # counting only: never sent to OCR
    return total, sum(rest.histogram()[:INK_LEVEL])


def dense_ink_outside(image, boxes_px, pad: int, tile_px: int, density: float) -> tuple[int, int]:
    """Dark pixels in a grey image, in total and outside the given boxes **in dense areas only**:
    tiles of ``tile_px`` whose uncovered ink is at least ``density`` of the tile. Text left
    uncovered fills its tiles; rulings (straight or skewed) and specks fill a few percent of any
    tile, and are not counted."""
    from PIL import Image, ImageDraw

    gray = image.convert("L")
    total = sum(gray.histogram()[:INK_LEVEL])
    if not total:
        return 0, 0
    rest = gray.point(lambda v: 0 if v < INK_LEVEL else 255)
    draw = ImageDraw.Draw(rest)
    for x0, y0, x1, y1 in boxes_px:
        draw.rectangle([x0 - pad, y0 - pad, x1 + pad, y1 + pad], fill=255)
    w, h = rest.size
    tiles = rest.resize((max(1, w // tile_px), max(1, h // tile_px)), Image.BOX)
    dense = tiles.point(lambda v: 255 if v <= 255 * (1 - density) else 0)  # mean white at most 1 - density
    mask = dense.resize((w, h), Image.NEAREST)
    kept = Image.new("L", (w, h), 255)
    kept.paste(rest, (0, 0), mask)
    return total, sum(kept.histogram()[:INK_LEVEL])


def short_for_ink(image, result) -> tuple[bool, float]:
    """Whether OCR left much of an image's ink outside every line it read (region accounting)."""
    total, outside = ink_outside(image, [line.bbox for line in result.lines])
    share = outside / total if total else 0.0
    return outside >= SHORT_INK_MIN_PX and share >= SHORT_INK_SHARE, round(share, 4)


SKEW_MAX_DEG = 3.0  # skew searched within this many degrees either way
SKEW_STEP_DEG = 0.1
SKEW_MIN_DEG = 0.3  # a smaller skew is left alone: OCR and ruling detection cope with it
SKEW_WIDTH_PX = 600  # the skew is measured on a copy this wide


def skew_angle(image) -> float:
    """The angle (degrees, counter-clockwise, as ``Image.rotate`` takes it) that makes a scanned
    page's text rows and rulings horizontal: the one whose row profile of ink is sharpest (highest
    variance), searched within ``SKEW_MAX_DEG``. 0.0 below ``SKEW_MIN_DEG``, or for a blank page."""
    from PIL import Image

    gray = image.convert("L")
    w, h = gray.size
    if w < 50 or h < 50:
        return 0.0
    small = gray.resize((SKEW_WIDTH_PX, max(1, round(h * SKEW_WIDTH_PX / w))), Image.BILINEAR)
    ink = small.point(lambda v: 255 if v < INK_LEVEL else 0)  # ink white, paper black: rotation fills with paper
    if not ink.getbbox():
        return 0.0

    def sharpness(angle: float) -> float:
        turned = ink.rotate(angle, resample=Image.NEAREST, fillcolor=0)
        rows = turned.resize((1, turned.size[1]), Image.BOX).tobytes()  # one byte per row ("L")
        mean = sum(rows) / len(rows)
        return sum((v - mean) ** 2 for v in rows)

    steps = round(SKEW_MAX_DEG / SKEW_STEP_DEG)
    best = max((k * SKEW_STEP_DEG for k in range(-steps, steps + 1)), key=lambda a: (sharpness(a), -abs(a)))
    if abs(best) >= SKEW_MAX_DEG - SKEW_STEP_DEG / 2:
        # At the edge of the search: no peak was found within it. On dev, pages that are mostly
        # pictures came out at exactly 3 degrees, and turning them lost most of their words.
        return 0.0
    return 0.0 if abs(best) < SKEW_MIN_DEG else round(best, 2)


TEXT_BAND_WIDTH_PX = 1000  # text size is measured on a copy this wide
TEXT_BAND_STRIPS = 4  # in this many vertical strips, so columns and a little skew keep their bands apart
TEXT_BAND_RADIUS_PX = 8  # ink is darker than the mean of this neighbourhood ...
TEXT_BAND_DELTA = 18  # ... by this many grey levels
TEXT_BAND_ROW_INK = 0.04  # a row of a strip is inky from this share of ink pixels
TEXT_BAND_DROP = 0.3  # the thinnest bands (rulings, leaders, underlines) are left out
TEXT_BAND_MIN = 8  # fewer bands than this: no estimate


def text_band_height(image) -> float | None:
    """The median height, in the image's pixels, of its text lines' ink bands: in each vertical strip
    the row profile of ink is cut into runs of inky rows, one per text line. Ink is found against each
    pixel's own neighbourhood, so a dim photo or a grey scan is measured alike. None when there are
    fewer than TEXT_BAND_MIN bands (a page with little text)."""
    from PIL import Image, ImageChops, ImageFilter

    gray = image.convert("L")
    w, h = gray.size
    if w < 50 or h < 50:
        return None
    f = TEXT_BAND_WIDTH_PX / w
    small = gray.resize((TEXT_BAND_WIDTH_PX, max(1, round(h * f))), Image.BILINEAR)
    local = small.filter(ImageFilter.BoxBlur(TEXT_BAND_RADIUS_PX))
    ink = ImageChops.subtract(local, small).point(lambda v: 255 if v >= TEXT_BAND_DELTA else 0)
    sw, sh = ink.size
    step = sw // TEXT_BAND_STRIPS
    heights = []
    for k in range(TEXT_BAND_STRIPS):
        rows = ink.crop((k * step, 0, (k + 1) * step, sh)).resize((1, sh), Image.BOX).tobytes()
        inky = [v >= 255 * TEXT_BAND_ROW_INK for v in rows]
        i = 0
        while i < sh:
            if not inky[i]:
                i += 1
                continue
            j = i
            while j < sh and inky[j]:
                j += 1
            if 2 <= j - i <= sh // 8:
                heights.append(j - i)
            i = j
    if len(heights) < TEXT_BAND_MIN:
        return None
    heights.sort()
    heights = heights[int(TEXT_BAND_DROP * len(heights)):]
    return heights[len(heights) // 2] / f


PHOTO_LIGHT = 12  # grey levels: the paper of a photographed page varies at least this much


def is_photo(image) -> bool:
    """Whether a page image is a photo by its light: the paper of a photo is brighter here and darker there, with a desk
    beside it; a scan's, and a photo's that an app has cleaned, is one level. Text is filled in before the paper is measured."""
    from PIL import Image, ImageFilter

    small = image.convert("L").resize((192, 256), Image.Resampling.BOX).filter(ImageFilter.MaxFilter(9))
    paper = small.resize((24, 32), Image.Resampling.BOX).crop((2, 2, 22, 30))
    levels = sorted(paper.tobytes())
    return levels[int(0.95 * (len(levels) - 1))] - levels[int(0.05 * (len(levels) - 1))] >= PHOTO_LIGHT


PHOTO_SKEW_MAX_DEG = 44.0  # a photo's turn is searched this far either way; nearer 45 a quarter turn looks the same
PHOTO_SKEW_WIDTH_PX = 800  # the turn is measured on a copy this wide
PHOTO_INK_RADIUS_PX = 6  # on that copy: ink is darker than the mean of this neighbourhood ...
PHOTO_INK_DELTA = 18  # ... by this many grey levels, whatever the paper's or the surroundings' own level
PHOTO_SKEW_PEAK = 1.6  # the best angle's score must stand this far above the median score of the search


def photo_skew_angle(image) -> float:
    """The angle (degrees, counter-clockwise, as ``Image.rotate`` takes it) that makes the text rows
    of a photographed page horizontal, searched far beyond ``SKEW_MAX_DEG``. It returns 0.0 when no
    angle stands out, or when the turn is within ``SKEW_MAX_DEG`` (``skew_angle`` covers that).

    Ink is found against each pixel's own neighbourhood, so a dim sheet or a bright table doesn't
    hide it. The score of an angle is how sharply the row profile changes from row to row: it peaks
    when the rows of text line up. It can't tell a page turned by a quarter or half turn.
    """
    from PIL import Image, ImageChops, ImageFilter

    gray = image.convert("L")
    w, h = gray.size
    if w < 50 or h < 50:
        return 0.0
    small = gray.resize((PHOTO_SKEW_WIDTH_PX, max(1, round(h * PHOTO_SKEW_WIDTH_PX / w))), Image.BILINEAR)
    darker = ImageChops.subtract(small.filter(ImageFilter.BoxBlur(PHOTO_INK_RADIUS_PX)), small)
    ink = darker.point(lambda v: 255 if v >= PHOTO_INK_DELTA else 0)
    if not ink.getbbox():
        return 0.0
    side = math.ceil(math.hypot(*ink.size))  # a square that holds the copy at any angle, so nothing is cut off
    canvas = Image.new("L", (side, side), 0)
    canvas.paste(ink, ((side - ink.width) // 2, (side - ink.height) // 2))

    def score(angle: float) -> float:
        turned = canvas.rotate(angle, resample=Image.BILINEAR, fillcolor=0)
        rows = array("f", turned.convert("F").resize((1, side), Image.BOX).tobytes())  # mean ink of each row
        return sum((b - a) ** 2 for a, b in zip(rows, rows[1:]))

    reach = int(PHOTO_SKEW_MAX_DEG)
    coarse = {float(a): score(a) for a in range(-reach, reach + 1)}
    nearest = max(coarse, key=lambda a: (coarse[a], -abs(a)))
    fine = {a: score(a) for a in (nearest + k * 0.2 for k in range(-5, 6)) if abs(a) <= PHOTO_SKEW_MAX_DEG}
    best = max(fine, key=lambda a: (fine[a], -abs(a)))
    if abs(best) <= SKEW_MAX_DEG or abs(best) >= PHOTO_SKEW_MAX_DEG:
        return 0.0
    if fine[best] < PHOTO_SKEW_PEAK * sorted(coarse.values())[len(coarse) // 2]:
        return 0.0
    return round(best, 2)


def border_level(image) -> int:
    """The median grey level of a grey image's outer rim: what surrounds the page in a photo."""
    w, h = image.size
    rim = max(1, min(w, h) // 100)
    strips = [image.crop(box) for box in ((0, 0, w, rim), (0, h - rim, w, h), (0, 0, rim, h), (w - rim, 0, w, h))]
    histogram = [sum(values) for values in zip(*(strip.histogram() for strip in strips))]
    seen, half = 0, sum(histogram) / 2
    for level, count in enumerate(histogram):
        seen += count
        if seen >= half:
            return level
    return 255


def unrotate_box(box, angle: float, center: tuple[float, float]) -> list[float]:
    """A box found in an image turned by ``angle`` (``Image.rotate``, counter-clockwise, about
    ``center``), as a box in the image before it was turned: its corners turned back, enclosed."""
    import math

    a = math.radians(angle)
    ca, sa = math.cos(a), math.sin(a)
    cx, cy = center
    points = []
    for x, y in ((box[0], box[1]), (box[2], box[1]), (box[0], box[3]), (box[2], box[3])):
        dx, dy = x - cx, y - cy
        points.append((cx + dx * ca - dy * sa, cy + dx * sa + dy * ca))
    return [min(p[0] for p in points), min(p[1] for p in points), max(p[0] for p in points), max(p[1] for p in points)]


TEXT_ROW_INK = 0.02  # a pixel row is inked when this share of it is dark
TEXT_ROWS_MIN = 2  # bands of inked rows, separated by blank rows, that make a region look like text
TEXT_ROW_MAX_SHARE = 0.6  # no band taller than this share of the region: one solid blob is a picture


def text_rows(image) -> int:
    """Bands of inked pixel rows, separated by blank rows, in a grey image, when it looks like lines
    of text: at least ``TEXT_ROWS_MIN`` bands, none taller than ``TEXT_ROW_MAX_SHARE`` of the image.
    0 when it does not (a logo, a photograph, a blob)."""
    from PIL import Image

    gray = image.convert("L")
    w, h = gray.size
    if w < 8 or h < 8:
        return 0
    ink = gray.point(lambda v: 255 if v < INK_LEVEL else 0)
    rows = ink.resize((1, h), Image.BOX).tobytes()
    bands, run = [], 0
    for v in rows:
        if v / 255 >= TEXT_ROW_INK:
            run += 1
        elif run:
            bands.append(run)
            run = 0
    if run:
        bands.append(run)
    if len(bands) < TEXT_ROWS_MIN or max(bands) > TEXT_ROW_MAX_SHARE * h:
        return 0
    return len(bands)
