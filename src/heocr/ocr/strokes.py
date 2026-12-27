"""How high a printed stroke stands in a line's picture: a maqaf at the top of the letters, a hyphen at their middle."""

from __future__ import annotations

import unicodedata

HIGH = 0.65  # of the letters' height. On real print hyphens stood at 0.3-0.6 (621 of 622) and maqafs from there up (1,334 of 1,340)
_LETTER = 12  # the least height of a letter, in pixels of a picture 48 high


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
