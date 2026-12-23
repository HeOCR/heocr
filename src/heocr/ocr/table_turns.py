"""Estimate the orientation of a dense numeric scan before page segmentation."""

from __future__ import annotations

import re

from heocr.ocr.orientation import turned
from heocr.ocr.regions import painted_bands
from heocr.ocr.tesseract import OcrUnavailable

NUMBERS = 8  # in the sample of a page: enough to say which way it stands ...
# ... and so are these few of a sparse table, when the page reads this many times better as it stands
UPRIGHT_NUMBERS, UPRIGHT_TIMES = 4, 2.0
SURE_TIMES = 1.7  # a sideways turn that reads this many times better than the next best is sure, however few its numbers ...
SURE_SCORE = 300.0  # ... when it reads at least this well ...
STANDING_NUMBERS = 8  # ... and the page as it stands has fewer cells than this that are numbers ...
STANDING_SHARE = 1 / 3  # ... and less than this share of its filled cells


def projection(image):
    """Return the small deskew angle and the strength of horizontal and vertical glyph bands."""
    import numpy as np
    from PIL import Image

    small = image.convert("L")
    small.thumbnail((1800, 1800), Image.Resampling.BOX)
    mask = np.asarray(small) < 177
    # Ignore edge shadows and long solid rulings. A table frame alone gives no orientation.
    mask[:12] = mask[-12:] = False
    mask[:, :12] = mask[:, -12:] = False
    for axis in (0, 1):
        runs = np.cumsum(mask, axis=axis, dtype=np.int32)
        a = runs if axis == 0 else runs.T
        solid = a[48:] - a[:-48] == 48
        view = mask if axis == 0 else mask.T
        view[24:-24] &= ~solid
    y, x = np.nonzero(mask)
    if len(x) < 200:
        return None
    stride = max(1, len(x) // 60000)
    x, y = x[::stride], y[::stride]

    def sharpness(angle, vertical):
        slope = np.tan(np.deg2rad(angle))
        values = x + slope * y if vertical else y - slope * x
        hist = np.bincount(np.rint(values - values.min()).astype(int))
        smooth = np.convolve(hist, np.ones(19) / 19, mode="same")
        if len(hist) < 19:
            return 0.
        return float(np.square(hist - smooth).sum() / max(1, np.square(smooth).sum()))

    def best(vertical):
        _, coarse = max((sharpness(a, vertical), a) for a in np.arange(-4, 4.01, .2))
        return max((sharpness(a, vertical), float(a)) for a in np.arange(coarse - .2, coarse + .201, .025))

    horizontal, vertical = best(False), best(True)
    return max(horizontal, vertical)[1], horizontal[0], vertical[0]


def _patch(image, angle, dpi=None):
    """The densest part of the page. With ``dpi``, a painted band is no text: next to it the numbers would never be looked at."""
    import numpy as np
    from PIL import Image, ImageFilter

    gray = image.convert("L")
    size = 16
    letters = gray
    if dpi and (bands := painted_bands(gray, dpi)) is not None:
        letters = gray.copy()
        letters.paste(255, mask=bands.filter(ImageFilter.MaxFilter(3)).resize(gray.size))
    density = np.asarray(letters.point(lambda v: 255 if v < 150 else 0).resize((size, size), Image.Resampling.BOX)).copy()
    density[[0, -1]] = 0
    density[:, [0, -1]] = 0
    windows = np.lib.stride_tricks.sliding_window_view(density, (5, 7)).sum(axis=(2, 3))
    y, x = np.unravel_index(windows.argmax(), windows.shape)
    left, top = int(x) * gray.width // size, int(y) * gray.height // size
    patch = gray.crop((left, top, left + gray.width * 7 // size, top + gray.height * 5 // size))
    return patch.rotate(angle, resample=Image.Resampling.BICUBIC, fillcolor=255)


def _quality(result):
    score = numbers = 0
    for line in result.lines:
        for word in line.words:
            if word.confidence < 45 or not any(c.isalnum() for c in word.text):
                continue
            numeric = bool(re.fullmatch(r"[0-9,.%()+−/-]+", word.text))
            numbers += numeric
            score += (1 + word.confidence / 25) * min(6, len(word.text)) * (1.8 if numeric else 1)
    return score, numbers


def numbers_stand(blocks) -> bool:
    """Whether the tables of a page's reading hold numbers already. A table read on its side gives next to none."""
    cells = [text for block in blocks if block.kind == "table" for row in block.cells for cell in row if (text := cell.text.strip())]
    numbers = sum(bool(re.fullmatch(r"[+−-]?[0-9][0-9,.%()+−/-]*", text)) for text in cells)
    return numbers >= STANDING_NUMBERS or numbers > STANDING_SHARE * len(cells)


def table_turn(engine, image, dpi, stop):
    """Explicit orientation check. Preserve the original page when unsure."""
    return numeric_turn(engine, image, dpi, stop) or 0


def numeric_turn(engine, image, dpi, stop, sure: list[int] | None = None, sparse=False) -> int | None:
    """Distinguish supported upright numbers from a page with no numeric evidence. ``sure`` takes a quarter turn that
    reads far better than every other, with or without enough numbers for a sheet. ``sparse``: look beside painted bands, and
    let few numbers do for a page that reads far better as it stands."""
    if min(image.size) < 160 or stop():
        return None
    bands = projection(image)
    if not bands:
        return None
    angle, horizontal, vertical = bands
    patch = _patch(image, angle, dpi if sparse else None)
    scores = []
    previous = engine.hebrew_page
    try:
        for degrees in (0, 180, 90, 270):
            if stop():
                return None
            engine.hebrew_page = None
            sample = turned(patch, degrees) if degrees else patch
            quality, numbers = _quality(engine.recognize(sample, dpi=dpi, psm=6))
            # Give both polarities of the better supported axis the same small prior.
            strength = vertical if degrees % 180 else horizontal
            weight = 1 + .1 * strength / max(horizontal, vertical, 1e-6)
            scores.append((quality * weight, numbers, degrees))
    except OcrUnavailable:
        return None
    finally:
        engine.hebrew_page = previous
    scores.sort(reverse=True)
    score, count, degrees = scores[0]
    if sure is not None and degrees % 180 and score >= max(SURE_SCORE, SURE_TIMES * scores[1][0]):
        sure.append(degrees)
    supported = (count >= NUMBERS and score > 1.15 * scores[1][0]
                 or sparse and not degrees and count >= UPRIGHT_NUMBERS and score > UPRIGHT_TIMES * scores[1][0])
    return degrees if supported and not stop() else None
