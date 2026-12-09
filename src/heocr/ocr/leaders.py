"""Opt-in removal of dotted leaders before OCR (``ocr_drop_leaders``).

A fill-in form's dotted leader can keep Tesseract's layout step from boxing the label, value or caption beside it,
and the dots come out as junk. A leader is a long row of small, round, evenly spaced marks. Only such rows are
painted over, with the paper around them, in the image Tesseract reads: table rules are found on the page as it
was. The thresholds are provisional, set on made-up pages, and not measured on a held-out set yet.
"""
from __future__ import annotations

import re
from statistics import median

DOT_MAX_IN = 0.045  # a dot is at most this wide and high (inches): larger marks may be letters
DOT_MIN_PX = 2
MIN_DOTS = 12  # a row shorter than this stays: an ellipsis, a number's points, a few bullets
GAP_MAX_DOTS = 6.0  # the gap between neighbours is at most this many dot widths
REGULAR = 0.35  # a gap within this share of the row's usual one is regular ...
REGULAR_SHARE = 0.8  # ... and this share of a row's gaps must be
LOCAL_RADIUS_IN = 0.04  # ink is darker than the mean of this neighbourhood ...
LOCAL_DELTA = 24  # ... by this many grey levels, whatever the paper's own level
MAX_INK_SHARE = 0.15  # above this share of ink the image is noise or texture, not a form: it is left alone
_RUN = re.compile(rb"\xff+")


def _small_marks(ink: bytes, width: int, height: int, largest: int) -> list[tuple[int, int, int, int, int]]:
    """Bounding box and pixel count ``(x0, y0, x1, y1, n)`` of every connected mark no wider or taller than
    ``largest``, in a 0/255 image given as bytes. Runs of ink are joined row by row; a run wider than ``largest``
    makes its whole mark too large."""
    parent: list[int] = []
    box: list[list[int]] = []  # per root: x0, y0, x1, y1, pixels, too large

    def root(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    above: list[tuple[int, int, int]] = []  # (first, end, label) of the row before
    for y in range(height):
        row = ink[y * width:(y + 1) * width]
        here = []
        j = 0
        for match in _RUN.finditer(row):
            first, end = match.span()
            label = len(parent)
            parent.append(label)
            box.append([first, y, end, y + 1, end - first, end - first > largest])
            while j < len(above) and above[j][1] < first:
                j += 1
            k = j
            while k < len(above) and above[k][0] <= end:  # touching, corners included
                a, b = root(above[k][2]), root(label)
                if a != b:
                    parent[a] = b
                    p, q = box[b], box[a]
                    p[0], p[1], p[2], p[3] = min(p[0], q[0]), min(p[1], q[1]), max(p[2], q[2]), max(p[3], q[3])
                    p[4] += q[4]
                    p[5] = p[5] or q[5] or p[2] - p[0] > largest or p[3] - p[1] > largest
                k += 1
            here.append((first, end, label))
        above = here
    marks = []
    for i in range(len(parent)):
        if parent[i] == i:
            x0, y0, x1, y1, count, large = box[i]
            if not large and x1 - x0 <= largest and y1 - y0 <= largest:
                marks.append((x0, y0, x1, y1, count))
    return marks


def _round_dot(mark) -> bool:
    x0, y0, x1, y1, count = mark
    w, h = x1 - x0, y1 - y0
    return w >= DOT_MIN_PX and h >= DOT_MIN_PX and 0.5 <= w / h <= 2.0 and count >= 0.55 * w * h


def leader_rows(marks: list, minimum: int = MIN_DOTS) -> list[list]:
    """The rows of dots among small marks: left to right, on one baseline, alike in size, evenly spaced."""
    dots = sorted((m for m in marks if _round_dot(m)), key=lambda m: m[0])
    open_rows: list[list] = []
    closed: list[list] = []
    for dot in dots:
        w, cy = dot[2] - dot[0], (dot[1] + dot[3]) / 2
        best = None
        keep = []
        for row in open_rows:
            last = row[-1]
            lw = last[2] - last[0]
            gap = dot[0] - last[2]
            if gap > GAP_MAX_DOTS * max(lw, w):
                closed.append(row)
                continue
            keep.append(row)
            # A slightly tilted leader drifts: each dot is compared with the one before it, not with the first.
            if (gap > 0 and abs(cy - (last[1] + last[3]) / 2) <= max(2.0, 0.6 * lw)
                    and max(w, lw) <= 1.8 * min(w, lw) + 1 and (best is None or gap < dot[0] - best[-1][2])):
                best = row
        open_rows = keep
        if best is None:
            open_rows.append([dot])
        else:
            best.append(dot)
    found = []
    for row in closed + open_rows:
        if len(row) < minimum:
            continue
        gaps = [b[0] - a[0] for a, b in zip(row, row[1:])]
        usual = median(gaps)
        if sum(abs(g - usual) <= max(1.5, REGULAR * usual) for g in gaps) >= REGULAR_SHARE * len(gaps):
            found.append(row)
    return found


def printed_rows(gray, dpi: float) -> list[list]:
    """Find rows of small regular ink marks in a grayscale image."""
    from PIL import ImageChops, ImageFilter

    largest = max(4, round(DOT_MAX_IN * dpi))
    local = gray.filter(ImageFilter.BoxBlur(max(3, round(LOCAL_RADIUS_IN * dpi))))
    ink = ImageChops.subtract(local, gray).point(lambda v: 255 if v >= LOCAL_DELTA else 0)
    if ink.histogram()[255] > MAX_INK_SHARE * gray.width * gray.height:
        return []
    return leader_rows(_small_marks(ink.tobytes(), gray.width, gray.height, largest))


def drop_leaders(image, dpi: float):
    """``(image without its dotted leaders, number of rows removed)``. The image is returned as it is when it has
    none."""
    from PIL import ImageDraw

    gray = image.convert("L")
    rows = printed_rows(gray, dpi)
    if not rows:
        return image, 0
    cleaned = image.convert("RGB") if image.mode not in ("L", "RGB") else image.copy()
    pen = ImageDraw.Draw(cleaned)
    pad = max(2, round(0.006 * dpi))  # a dot's soft edge, lighter than the ink threshold
    for row in rows:
        for x0, y0, x1, y1, _ in row:
            around = gray.crop((max(0, x0 - 3 * pad), max(0, y0 - 3 * pad), min(gray.width, x1 + 3 * pad), min(gray.height, y1 + 3 * pad)))
            histogram = around.histogram()
            seen, half = 0, sum(histogram) * 0.75  # paper is what most of the surroundings is
            for level, count in enumerate(histogram):
                seen += count
                if seen >= half:
                    break
            pen.rectangle((x0 - pad, y0 - pad, x1 - 1 + pad, y1 - 1 + pad), fill=level if cleaned.mode == "L" else (level,) * 3)
    return cleaned, len(rows)
