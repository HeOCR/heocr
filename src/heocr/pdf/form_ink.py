"""Locate short ink entries beside a form's transcribed answers without guessing what they say."""

from __future__ import annotations

from heocr.ocr.regions import INK_LEVEL
from heocr.ocr.tickboxes import _blobs
from heocr.pdf.ocrtables import image_rulings

MIN_RULE_PT = 100
END_SLOP_PT = 5  # successive prompts have varying lengths but their answer lines end together
MIN_STEP_PT, MAX_STEP_PT = 16, 32
MAX_RULES = 120  # dense grids have a separate cell check
MAX_ENTRIES = 2


def _entry(gray, scale, left, top, right, bottom):
    """Require a small, isolated group of strokes. Ignore ruled edges, specks and long flourishes."""
    import numpy as np

    x, y, x1, y1 = [round(v * scale) for v in (left, top, right, bottom)]
    ink = np.asarray(gray.crop((x, y, x1, y1))) < INK_LEVEL
    parts = [(a, b, c, d) for a, b, c, d in _blobs(ink, max(1, round(scale / 2)))
             if c - a >= 2 * scale and d - b >= 3 * scale]
    if not 1 <= len(parts) <= 5:
        return None
    xs, ys, ends, bottoms = zip(*parts)
    a, b, c, d = min(xs), min(ys), max(ends), max(bottoms)
    w, h = (c - a) / scale, (d - b) / scale
    if min(a, x1 - x - c) < 12 * scale or b == 0:  # white space on both sides and above
        return None
    if not (9 <= w <= 45 and 5 <= h <= 19 and 0.9 < w / h < 4):
        return None
    patch = ink[b:d, a:c]
    if not 0.06 <= patch.mean() <= 0.45 or patch.mean(axis=1).max() > 0.85:
        return None
    return [(x + a) / scale, (y + b) / scale, (x + c) / scale, (y + d) / scale]


def entries(gray, scale, lines, rules=None):
    """Look at the untranscribed end of a row of an upright form, in either writing direction."""
    if scale < 1 or len(lines) > 1000:  # too little detail, or a crowded page
        return []
    horizontal, vertical = image_rulings(gray, scale) if rules is None else rules
    if not 3 <= len(horizontal) <= MAX_RULES or len(vertical) > MAX_RULES:
        return []
    seen = []
    for r in horizontal:
        if r.end - r.start < MIN_RULE_PT or r.pos * scale > gray.height * 0.65:
            continue  # stay away from the signing area at the foot
        if any(r.start - 3 < v.pos < r.end + 3 and v.start - 3 < r.pos < v.end + 3 for v in vertical):
            continue  # crossed ruling, possibly a table
        for side in (1, -1):
            edge = r.end if side == 1 else r.start
            steps = [abs(a.pos - r.pos) for a in horizontal if a.end - a.start >= MIN_RULE_PT
                     and abs((a.end if side == 1 else a.start) - edge) <= END_SLOP_PT
                     and MIN_STEP_PT <= abs(a.pos - r.pos) <= 2 * MAX_STEP_PT]
            if len(steps) < 2 or min(steps) > MAX_STEP_PT:
                continue
            top = r.pos - min(23, min(steps) - 2)
            row = [b for b in lines if b[0] < r.end and b[2] > r.start and top < (b[1] + b[3]) / 2 < r.pos]
            if not row:
                continue
            left, right = (max(b[2] for b in row), edge) if side == 1 else (edge, min(b[0] for b in row))
            if right - left < 38:
                continue
            box = _entry(gray, scale, left, top, right, r.pos - 2)
            if box and not any(a < box[2] and b < box[3] and c > box[0] and d > box[1] for a, b, c, d in lines + seen):
                seen.append(box)
                if len(seen) == MAX_ENTRIES:
                    return seen
    return seen
