"""Short printed labels below the normal mixed-page OCR threshold."""

import numpy as np
from PIL import Image

from heocr.pdf.regiontext import read_uncovered_band


def candidates(boxes, large, drawn, width, height):
    """A row of matching section tabs or a page-wide strip. A lone badge,
    letterhead or small picture gives no evidence of a label.
    """
    tabs, strips = [], []
    for box in boxes:
        x, y, right, bottom = box
        w, h = right - x, bottom - y
        if not (9 <= h <= 50 and w >= 55 and y > height * .09 and bottom < height * .94):
            continue
        if box in large:
            continue
        if any(x < (l + r) / 2 < right and y < (t + b) / 2 < bottom for l, t, r, b in drawn):
            continue
        if w >= width * .55 and w >= 12 * h:
            strips.append((box, False))
        elif 2.2 * h <= w <= 6 * h and w < .4 * width:
            tabs.append(box)
    for box in tabs:
        x, y, right, bottom = box
        if any(abs(l - x) <= 5 and abs(r - right) <= 5 and (b <= y or t >= bottom)
               and .75 <= (b - t) / (bottom - y) <= 1.33 for l, t, r, b in tabs):
            strips.append((box, True))
    return strips


def _runs(mask):
    ends = np.diff(np.r_[False, mask, False].astype(int))
    return list(zip(np.flatnonzero(ends == 1), np.flatnonzero(ends == -1)))


def label_row(image, tab):
    """Return an isolated dark-on-white row and its ink bounds, or None."""
    gray = np.asarray(image.convert("L"))
    h, w = gray.shape
    if min(h, w) < 24:
        return None
    if tab:
        # A folded tab may have paper above and below its rectangular face.
        level = int(np.median(gray[h // 3:2 * h // 3]))
        if not 30 <= level <= 200:
            return None
        flat = np.abs(gray.astype(int) - level) < 14
        spans = _runs(flat.mean(axis=1) > .48)
        top, bottom = max(spans, key=lambda s: s[1] - s[0], default=(0, 0))
        if bottom - top < h * .42:
            return None
        ink = gray > (level + 255) // 2
        ink[:top + 2] = ink[bottom - 2:] = False
        ink[:, :w // 12] = ink[:, w - w // 12:] = False
    else:
        # Require a rule or several solid legend swatches, not just a wide logo.
        ink = gray < 185
        rules = ink.mean(axis=1) > .75
        ink[rules] = False
        groups = _runs(ink.any(axis=0))
        swatches = [(a, b) for a, b in groups if h * .28 < b - a < h and ink[:, a:b].mean() > .45]
        if len(groups) < 8 or (not rules.any() and len(swatches) < 2):
            return None
        if len(swatches) >= 2:
            # Do not merge different legend entries into an unlabelled sentence.
            return image, None
    ys, xs = np.nonzero(ink)
    if not len(xs):
        return None
    l, t, r, b = map(int, (xs.min(), ys.min(), xs.max() + 1, ys.max() + 1))
    if not (.13 * h < b - t < .85 * h and r - l > 1.2 * (b - t)):
        return None
    if not .08 < ink[t:b, l:r].mean() < .60 or len(_runs(ink.any(axis=0))) < 3:
        return None
    if tab and (l <= w // 12 or r >= w - w // 12 or abs((r + l) - w) > w * .3):
        return None
    return Image.fromarray(np.where(ink, 0, 255).astype("uint8")), [l, t, r, b]


def confirmed(engine, image, dpi, band):
    """Both sizes must cover the whole ink row and agree on every letter."""
    line = read_uncovered_band(engine, image, dpi, band)
    if not line or not any("א" <= c <= "ת" for c in line.text) or min(line.confidences, default=0) < 80:
        return None
    scale = .8
    small = image.resize((round(image.width * scale), round(image.height * scale)), Image.Resampling.LANCZOS)
    again = read_uncovered_band(engine, small, round(dpi * scale), [round(v * scale) for v in band])
    if again and line.text == again.text and min(again.confidences, default=0) >= 80:
        return line
    return None
