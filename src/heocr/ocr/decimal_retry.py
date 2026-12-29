"""A number retry must account for a decimal point in the first reading."""

from __future__ import annotations

import re

from heocr.ocr.plusminus import _components

_AMOUNT = re.compile(r"[+−-]?(?P<whole>[0-9]+|[0-9]{1,3}(?:,[0-9]{3})+)\.(?P<fraction>[0-9]{1,2})%?")


def dropped(first: str, retry: str) -> tuple[int, int] | None:
    """Digit counts on either side when only a decimal point went missing."""
    match = _AMOUNT.fullmatch(first.strip())
    if not match or match[0].replace(".", "") != retry.strip():
        return None
    return len(match["whole"].replace(",", "")), len(match["fraction"])


def visible(crop, before: int, after: int) -> bool:
    """Look between the indicated digits, away from grouping commas and the percent sign."""
    import numpy as np

    gray = np.asarray(crop.convert("L"))
    if not gray.size:
        return False
    dark, paper = np.percentile(gray, [1, 90])
    if paper - dark < 60:
        return False

    def components(mask):
        return sorted((x, y, right, bottom) for y, x, bottom, right, area in _components(mask)
                      if area >= 4 and x > 0 and right < crop.width and y > 0 and bottom < crop.height)

    # Soft scans join adjacent digits before a faint point becomes visible.
    # Locate digit cores in dark ink and test the gap in lighter ink.
    marks = components(gray < paper - .65 * (paper - dark))
    height = max((b - t for _, t, _, b in marks), default=0)
    if height < 10:
        return False
    # In a percentage, the slash may be as tall as a digit. Only the
    # leading run of digits establishes the point's position.
    digits = [m for m in marks if m[3] - m[1] >= .75 * height][:before + after]
    if len(digits) != before + after or any(r - x > height for x, _, r, _ in digits):
        return False
    if any(not 0 <= b[0] - a[2] <= height for a, b in zip(digits, digits[1:])):
        return False
    left, right = digits[before - 1], digits[before]
    base = min(left[3], right[3])
    if abs(left[3] - right[3]) > .15 * height:
        return False
    ink = gray < paper - .4 * (paper - dark)
    between = [m for m in components(ink) if left[2] <= m[0] and m[2] <= right[0]]
    if len(between) != 1:
        return False
    x, y, end, bottom = between[0]
    return bool(abs(bottom - base) <= .12 * height and .07 * height <= bottom - y <= .30 * height
                and .65 <= (end - x) / (bottom - y) <= 1.5 and ink[y:bottom, x:end].mean() >= .6)


def empty_retry(crop, retry: str) -> bool:
    """An integer read from an empty first pass has no witness to supply a point."""
    match = re.fullmatch(r"[+−-]?([0-9]{2,8})%?", retry.strip())
    if not match:
        return False
    count = len(match[1])
    return any(visible(crop, count - fraction, fraction) for fraction in (1, 2) if fraction < count)
