"""Check single-line amounts before accepting the table reader's digits."""

from __future__ import annotations

import re

CANDIDATE = "3ff5ffeef167e775695c917f26a790f8b34f9cf32ea8329029587d55716d9587"
FLAG = "table_cell_sign_unconfirmed"
_DASH = str.maketrans("–—−", "---")
_RANGE = re.compile(r"(\d+(?:\.\d+)?)-(\d+(?:\.\d+)?)")


def _compact(s):
    return re.sub(r"[\s\u200e\u200f]", "", s.translate(_DASH))


def _bar(image, share):
    """A long horizontal stroke between endpoints, including one touching a digit."""
    import numpy as np

    ink = np.asarray(image.convert("L")) < 155
    y, x = np.nonzero(ink)
    if not len(y):
        return False
    h = int(y.max() - y.min() + 1)
    if h < 8:
        return False
    mid = int(x.min() + share * (x.max() - x.min()))
    band = ink[y.min() + h // 3:y.min() + 2 * h // 3, max(0, mid - h):mid + h]
    for row in band:
        edges = np.flatnonzero(np.diff(np.r_[False, row, False]))
        if any(b - a >= h * .8 for a, b in zip(edges[::2], edges[1::2])):
            return True
    return False


def _descender(image):
    """A section mark can look like a digit, but extends below the digit line."""
    from statistics import median

    import numpy as np

    from heocr.ocr.plusminus import _components

    # A faint leading glyph may vanish at the threshold that separates the digits.
    gray = np.asarray(image.convert("L"))
    ink = gray < 155
    if ink.any():
        y, x = np.nonzero(ink)
        height = int(y.max() - y.min() + 1)
        edge = int(x.min())
        if height >= 10 and edge >= height // 2:
            prefix = gray[y.min():y.max() + 1 + height // 2, max(0, edge - 2 * height):edge] < 215
            if (prefix.any(axis=1).sum() > height and prefix[height + 1:].sum() >= 3
                    and prefix.sum() >= height * height * .12):
                return True
    marks = sorted((x, y, X, Y) for y, x, Y, X, area in _components(ink) if area >= 8 and Y - y >= 8)
    if len(marks) < 2:
        return False
    x, y, right, bottom = marks[0]
    peers = [(top, base) for _, top, _, base in marks[1:] if base - top >= .6 * (bottom - y)]
    if not peers:
        return False
    top, base = (median(v) for v in zip(*peers))
    height = base - top
    return (.4 * height <= right - x <= height and abs(y - top) <= .2 * height
            and .15 * height <= bottom - base <= .5 * height)


def _faint_bar(image):
    """A pale stroke before the digits or in a gap. Do not infer its meaning."""
    import numpy as np

    gray = np.asarray(image.convert("L"))
    dark = gray < 155
    y, x = np.nonzero(dark)
    if not len(x):
        return False
    h = int(y.max() - y.min() + 1)
    if h < 10:
        return False
    columns = np.flatnonzero(dark.any(axis=0))
    left = max(0, int(columns[0]) - h)
    for start, end in zip([left, *(columns[:-1] + 1)], columns, strict=True):
        if end - start < .35 * h:
            continue
        gap = gray[y.min():y.max() + 1, start:end] < 220
        middle = gap[h // 3:3 * h // 4]
        if (middle.sum(axis=1).max() >= .3 * h and gap.any(axis=1).sum() <= h * .35
                and not gap[:h // 4].any() and not gap[4 * h // 5:].any()):
            return True
    return False


def check(image, text, first, raw="", *, isolated=False):
    """Keep the earlier range only with matching digits and ink. Otherwise warn on uncertain signs."""
    value = _compact(text)
    if "\n" in text or "\n" in first or not re.fullmatch(r"[§Ss+.,\d-]+", value) or not re.search(r"\d", value):
        return text, False
    prior = _compact(first)
    if (m := _RANGE.fullmatch(prior)) and value == m[1] + m[2]:
        if _bar(image, len(m[1]) / len(value)):
            return first, False
        return text, True
    digits = re.sub(r"\D", "", value)
    if value.startswith("§"):
        return text, any(other.count("§") > value.count("§") for other in (prior, raw))
    for other in (prior, _compact(raw)):
        if not other or other == value:
            continue
        figures = re.sub(r"\D", "", other)
        if "§" in other and "§" not in value:
            return text, True
        if digits == figures:
            if ("-" in other and "-" not in value or re.search(r"\d\.\d", other) and "." not in value):
                return text, True
        elif figures and (figures[1:] == digits or digits[1:] == figures or
                          len(digits) >= 2 and figures[1:] == digits[1:]):
            return text, True
    if isolated and "-" not in value and _faint_bar(image):
        return text, True
    return text, value.startswith(("5", "8")) and _descender(image)
