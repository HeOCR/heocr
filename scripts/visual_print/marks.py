"""A measurement of vowel-like marks near print baselines, using pixels alone."""
import numpy as np
from scipy import ndimage

from heocr.ocr.print_kind import LINE_STEP, ink_plane


def line_marks(pixels):
    """Return the share of letters with a detached mark next to their cap or base."""
    dark = ink_plane(pixels)
    level = max(.13, min(.30, float(np.quantile(dark, .96)) * .46))
    mask = dark >= level
    labels, count = ndimage.label(mask, structure=np.ones((3, 3)))
    area = np.bincount(labels.ravel(), minlength=count + 1)
    boxes = [(obj[0].start, obj[0].stop, obj[1].start, obj[1].stop, area[i])
             for i, obj in enumerate(ndimage.find_objects(labels), 1) if obj is not None]
    body = [b for b in boxes if b[1] - b[0] >= 15 and 4 <= b[3] - b[2] <= 105 and b[4] >= 45]
    if len(body) < 5:
        return 0.0
    letters = np.asarray(body)
    cap, baseline = np.median(letters[:, :2], axis=0)
    h = baseline - cap
    if h < 13:
        return 0.0
    matched = set()
    for top, bottom, left, right, size in boxes:
        dy, dx = bottom - top, right - left
        if not (2 <= dy <= .47*h and 2 <= dx <= .48*h and 4 <= size <= .13*h*h):
            continue
        x = (left+right) / 2
        y = (top+bottom) / 2
        if baseline - .03*h <= y <= baseline + .52*h:
            distances = abs(letters[:, 1] - y)
        elif cap - .37*h <= y <= cap + .02*h:
            distances = abs(letters[:, 0] - y)
        else:
            continue
        # Marks cluster over or under letter columns. Punctuation usually falls in a gap.
        letters_near = np.flatnonzero((letters[:, 2] - 1 <= x) & (letters[:, 3] + 1 >= x)
                                      & (distances <= .57*h))
        if len(letters_near):
            matched.add(int(letters_near[np.argmin(distances[letters_near])]))
    return len(matched) / len(letters)


def crop_marks(crop):
    pixels = np.asarray(crop, dtype=np.uint8)
    return [line_marks(pixels[top:top + LINE_STEP]) for top in crop.info['line_slots']]
