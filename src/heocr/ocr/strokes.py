"""How high a printed stroke stands in a line's picture: a maqaf at the top of the letters, a hyphen at their middle."""

from __future__ import annotations

import unicodedata

HIGH = 0.65  # of the letters' height: in real print hyphens stand lower and maqafs higher
_LETTER = 12  # the least height of a letter, in pixels of a picture 48 high


def opening_dash(image, box) -> bool:
    """A long, flat stroke at the right edge of a Hebrew line, away from its top and bottom."""
    import numpy as np

    from heocr.handwriting_geometry import _find_boxes, _label8

    left, top, right, bottom = box
    height = bottom - top
    edge = image.crop((max(left, right - 2 * height), top, right, bottom)).convert("L")
    edge.thumbnail((256, 128))  # bound the component search even for a box covering much of a page
    height = edge.height
    dark, paper = edge.getextrema()
    if paper - dark < 50:
        return False
    ink = np.asarray(edge) < (dark + paper) / 2
    labels, count = _label8(ink)
    for y0, y1, x0, x1 in _find_boxes(labels, count):
        if (edge.width - x1 <= 0.3 * height and 0.35 * height <= x1 - x0 <= 1.5 * height
                and x1 - x0 >= 4 * (y1 - y0) and 0.25 * height <= (y0 + y1) / 2 <= 0.75 * height):
            return True
    return False


def stroke_height(ink, x: float) -> float | None:
    """Where the stroke at ``x`` stands between the foot (0) and the top (1) of the letters beside it, in a line's picture 48
    pixels high with ink near 1 and paper near 0. None where no single flat stroke is there, or too little to compare it with."""
    import numpy as np

    from heocr.handwriting_geometry import _find_boxes, _label8

    paper, dark = np.percentile(ink, 10), np.percentile(ink, 98)
    if dark - paper < 0.16:
        return None
    left = max(0, int(x) - 70)
    labels, count = _label8(ink[:, left:int(x) + 70] > (paper + dark) / 2)
    letters, strokes = [], []
    for top, bottom, start, end in ([int(v) for v in box] for box in (_find_boxes(labels, count) if count else ())):
        height, width, away = bottom - top, end - start, abs((start + end) / 2 + left - x)
        if height >= _LETTER:
            letters.append((top, bottom, start, end))
        elif width >= 4 and height <= 10 and width >= 1.2 * height and away <= 10:
            strokes.append((away, top, bottom, start, end))
    if not strokes or len(letters) < 2:
        return None
    _, top, bottom, start, end = min(strokes)
    beside = sorted(letters, key=lambda box: max(0, box[2] - end, start - box[3]))[:6]
    head, foot = (float(np.median([box[k] for box in beside])) for k in (0, 1))
    return (foot - (top + bottom) / 2) / (foot - head) if foot - head >= _LETTER else None


def beside(text: str, k: int) -> str:
    """The sign at ``k`` of a text without marks, with the character on each side: what a line's strokes are known by."""
    return text[max(0, k - 1):k + 2]


def high_hyphens(ink, text: str, places) -> frozenset[str]:
    """The hyphens of a line that stand as high as a maqaf (``beside``). ``places`` has the x of each of the text's characters.
    One that is there twice, high and low, is left out."""
    seen = [(c, x) for c, x in zip(text, places, strict=True) if unicodedata.category(c) != "Mn"]
    plain = "".join(c for c, _ in seen)
    heights = [(beside(plain, k), stroke_height(ink, x)) for k, (c, x) in enumerate(seen)
               if c == "-" and 0 < k < len(seen) - 1 and "א" <= plain[k - 1] <= "ת"]
    return frozenset(key for key, _ in heights) - {key for key, height in heights if height is None or height < HIGH}


def quote_shape(ink, x: float) -> str | None:
    """Which ends of two high comma strokes carry the ink, in a 48-pixel line."""
    import numpy as np

    from heocr.handwriting_geometry import _find_boxes, _label8

    left = max(0, int(x) - 36)
    patch = ink[:, left:int(x) + 36]
    if not patch.size:
        return None
    paper, dark = np.percentile(patch, (15, 97))
    if dark - paper < 0.2:
        return None
    labels, count = _label8(patch > (paper + dark) / 2)
    stems = []
    for k, (top, bottom, start, end) in enumerate(_find_boxes(labels, count) if count else (), 1):
        height, width = bottom - top, end - start
        dx = (start + end) / 2 + left - x
        if abs(dx) > 13 or top < 1 or top > 19 or bottom > 29 or not (7 <= height <= 15 and 2 <= width <= 8 and height > width):
            continue
        ys, _ = np.where(labels[top:bottom, start:end] == k)
        stems.append((dx, top, height, width, (ys.mean() + 0.5) / height))
    if len(stems) != 2:
        return None
    (x0, y0, h0, w0, m), (x1, y1, h1, w1, n) = sorted(stems)
    if not (3 <= x1 - x0 <= 11 and abs(x0 + x1) <= 14 and abs(y0 - y1) <= 2 and abs(h0 - h1) <= 2 and abs(w0 - w1) <= 2):
        return None
    # In a left quote the two bulbs are below the middle, in a right quote above it.
    # Require both to agree and their mean to clear the middle by more than a straight stroke.
    if min(m, n) > 0.51 and m + n >= 1.08:
        return "“"
    if max(m, n) < 0.49 and m + n <= 0.92:
        return "”"
    return None
