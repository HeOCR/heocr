"""Printed tick boxes on a scanned page (``ocr_tick_boxes``): where they are and which are marked.

OCR has no sign for a tick box: an empty one comes out as a letter that looks like it, or as nothing, and a marked one
no better. The frames are found here by their shape, painted out of the image Tesseract reads, and given back as the
signs ☐ (empty), ☑ (ticked) and ☒ (crossed) at their place in the line. A frame whose state is not clear gets no sign;
it is counted and reported, not guessed.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from itertools import groupby

from heocr.ocr.tesseract import OcrLine, OcrResult, OcrWord

EMPTY, TICKED, CROSSED = "☐", "☑", "☒"
SIGNS = EMPTY + TICKED + CROSSED
MIN_SIDE_PT, MAX_SIDE_PT = 5.5, 20.0  # smaller is a letter, larger is a table cell or an entry field
MAX_RATIO = 1.22  # longer side over shorter
EDGE_INK = 0.86  # share of a side (or of a circle) that is drawn
MAX_STROKE = 0.24  # of the side: a black square is no frame
MAX_EMPTY_STROKE, MAX_MARKED_STROKE = 0.15, 0.2  # of the side: a frame's thickest side; 0, O and ם in heavy type have more
OVER_LETTERS = {"square": 1.25, "round": 1.4}  # a frame is this much taller than the letters beside it: ם and ס are not
SMALL_FRAME = 0.75  # a square of about the letters' height (the character ☐) counts when it also ...
ALONE_SIDE = 0.28  # ... has a word space on both sides, where no ם can stand, and ...
THIN_STROKE = 0.7  # ... has four sides drawn this much thinner than the letters beside it
ALIKE = 0.14  # heights that differ by at most this share are one letter height
SMALL_PAIR = 0.12  # ... and another such box of its size on the page: a lone one stays unread
BESIDE_PT = 70.0  # how far those letters may be
MARK_OUT = 0.5  # of the frame's height: a tick drawn over a corner goes on at most this far past it, in the edge's own row
ROW_GAP = 0.6  # of the side: boxes this near each other, with nothing written between them, are one row ...
ROW_BOXES = 2  # ... and this many of a size hold a number, a digit to a box
LIKE_OTHERS = 0.06  # sides that differ by at most this share: a frame that is in doubt by itself is a box when a sure one is like it
OVER_LETTERS_LIKE = 1.1  # ... and it is still this much taller than the letters beside it
CLEAR_SIDE = 0.16  # of the side: paper between the frame and whatever stands beside it
EMPTY_INK = 0.02  # share of ink inside, up to which a frame is empty
MARKED_INK = 0.07  # from here it is marked ...
DENSE_INK = 0.4  # ... from here it counts only with another box of its size on the page: a printer's mark is dense too ...
FILLED_INK = 0.58  # ... and above this it is a printed block, not a box, unless ...
SCRIBBLED_INK = 0.9  # ... it has less than this, and the page has an empty box of its size: someone filled it in
JOIN_PT = 36.0  # two lines this near a box, on either side of it, are one
NEAR_PT = 60.0  # a sign joins a line at most this far from it
LOOK_DPI = 300
INK_DELTA = 28  # grey levels darker than the neighbourhood
NEIGHBOURHOOD_IN = 0.05
MAX_INK_SHARE = 0.2  # above this the page is texture, not print


@dataclass
class TickBox:
    bbox: tuple[int, int, int, int]  # pixels, top-left origin
    state: str | None  # one of SIGNS; None: not clear
    ink: float
    shape: str  # square or round


def _ink(image, dpi: float):
    import numpy as np
    from PIL import ImageChops, ImageFilter

    gray = image.convert("L")
    local = gray.filter(ImageFilter.BoxBlur(max(3, round(NEIGHBOURHOOD_IN * dpi))))
    return np.asarray(ImageChops.subtract(local, gray)) >= INK_DELTA


def _runs(mask, shortest: int, longest: int, gap: int):
    """``(row, first, end)`` of every horizontal run of ink of a length in the range; breaks up to ``gap`` are closed."""
    import numpy as np

    height, width = mask.shape
    padded = np.zeros((height, width + 2), dtype=bool)
    padded[:, 1:-1] = mask
    turns = np.flatnonzero(padded[:, 1:] != padded[:, :-1])  # in and out of the ink by turns, row by row
    if not len(turns):
        return []
    rows, first = np.divmod(turns[::2], width + 1)
    end = turns[1::2] - rows * (width + 1)
    joined = (rows[1:] == rows[:-1]) & (first[1:] - end[:-1] <= gap)
    opens = np.concatenate(([True], ~joined))
    closes = np.concatenate((~joined, [True]))
    rows, first, end = rows[opens], first[opens], end[closes]
    keep = (end - first >= shortest) & (end - first <= longest)
    return list(zip(rows[keep].tolist(), first[keep].tolist(), end[keep].tolist()))


def _edges(runs, slack: int):
    """Runs on neighbouring rows that cover the same stretch, as one edge ``[top, bottom, first, end]``."""
    open_, done = [], []
    for row, first, end in runs:
        still = []
        for edge in open_:
            (still if row - edge[1] <= 2 else done).append(edge)
        open_ = still
        for edge in open_:
            if abs(edge[2] - first) <= slack and abs(edge[3] - end) <= slack:
                edge[1], edge[2], edge[3] = row, min(edge[2], first), max(edge[3], end)
                break
        else:
            open_.append([row, row, first, end])
    return sorted(done + open_)


def _drawn(band, axis: int) -> float:
    return float(band.any(axis=axis).mean()) if band.size else 0.0


def _stands_alone(mask, box, side: float) -> bool:
    """A word space on both sides, over the whole height and a little more: a yod is short, and a ם may follow it."""
    x0, y0, x1, y1 = box
    reach, more = max(3, round(ALONE_SIDE * side)), round(0.1 * side)
    left = mask[max(0, y0 - more):y1 + more, max(0, x0 - 2 - reach):max(0, x0 - 2)]
    right = mask[max(0, y0 - more):y1 + more, x1 + 2:x1 + 2 + reach]
    return left.mean() <= 0.004 and right.mean() <= 0.004 if left.size and right.size else False


def _beside_is_clear(mask, box, side: float) -> bool:
    x0, y0, x1, y1 = box
    reach = max(2, round(CLEAR_SIDE * side))
    cut = round(0.2 * side)  # a tick may leave the frame at a corner
    left = mask[y0 + cut:y1 - cut, max(0, x0 - 1 - reach):max(0, x0 - 2)]
    right = mask[y0 + cut:y1 - cut, x1 + 2:x1 + 1 + reach]
    return (not left.size or left.any(axis=1).mean() <= 0.25) and (not right.size or right.any(axis=1).mean() <= 0.25)


def _squares(mask, shortest: int, longest: int, dpi: float):
    slack = max(2, round(0.012 * dpi))
    edges = _edges(_runs(mask, shortest, longest, gap=max(1, round(0.007 * dpi))), slack)
    for i, (top, top_end, first, end) in enumerate(edges):
        for low, low_end, low_first, low_last in edges[i + 1:]:
            tall = low_end + 1 - top
            if tall > longest * 1.1:
                break
            if tall < shortest * 0.9 or max(abs(low_first - first), abs(low_last - end)) > max(2 * slack, MARK_OUT * tall):
                continue
            # A tick that leaves the frame at a corner makes that edge look longer: then the other one ends where the frame does.
            outer, inner = (min(first, low_first), max(end, low_last)), (max(first, low_first), min(end, low_last))
            stroke = max(top_end - top, low_end - low) + 1
            for x0, x1 in dict.fromkeys((outer, inner) if max(inner[0] - outer[0], outer[1] - inner[1]) > 2 else (outer,)):
                if x1 - x0 - (inner[1] - inner[0]) > 4 * slack or not _framed(mask, (x0, top, x1, low_end + 1), stroke, slack):
                    continue
                if (x0, x1) != outer and any(_goes_on(mask, *edge[:2], x0, x1, slack) for edge in (
                        (top, top_end, first, end), (low, low_end, low_first, low_last)) if edge[2] >= x0 - 2 and edge[3] <= x1 + 2):
                    continue  # the shorter edge goes on too: one of several boxes that share their sides
                yield (x0, top, x1, low_end + 1), stroke
                break


def _goes_on(mask, top: int, bottom: int, x0: int, x1: int, slack: int) -> bool:
    """Whether an edge that ends at the frame's corners is drawn on beyond one of them, a little higher or lower."""
    rows, reach = slice(max(0, top - slack), bottom + slack + 1), 4 * slack
    left, right = mask[rows, max(0, x0 - 2 - reach):max(0, x0 - 2)], mask[rows, x1 + 2:x1 + 2 + reach]
    return any(part.size and part.any(axis=0).mean() > 0.5 for part in (left, right))


def _framed(mask, box, stroke: int, slack: int) -> bool:
    """Whether two edges and the sides between them are a square frame."""
    x0, y0, x1, y1 = box
    side = min(x1 - x0, y1 - y0)
    if side <= 0 or max(x1 - x0, y1 - y0) > MAX_RATIO * side or stroke > max(3, MAX_STROKE * side):
        return False
    band = max(stroke, slack) + 1
    left, right = mask[y0:y1, x0:x0 + band], mask[y0:y1, max(0, x1 - band):x1]
    # Sides as thin as the edges: a closed letter has full ones.
    return (min(_drawn(left, 1), _drawn(right, 1)) >= EDGE_INK
            and min(left.mean(), right.mean()) * band <= max(3.5, 1.35 * MAX_STROKE * side))


def _blobs(mask, factor: int):
    """Bounding boxes of the connected marks of the ink mask, seen at a lower resolution."""
    import numpy as np

    height, width = mask.shape[0] // factor * factor, mask.shape[1] // factor * factor
    small = mask[:height, :width].reshape(height // factor, factor, width // factor, factor).any(axis=(1, 3))
    parent, boxes, above = [], [], []

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    previous_row = -2
    for row, runs in groupby(_runs(small, 1, small.shape[1], gap=0), key=lambda run: run[0]):
        if row != previous_row + 1:
            above = []
        here = []
        first_above = 0
        for _, first, end in runs:
            label = len(parent)
            parent.append(label)
            boxes.append([first, row, end, row + 1])
            # Both rows' runs are in x order. Visit the same overlapping
            # labels in the same order, including diagonal neighbours.
            while first_above < len(above) and above[first_above][1] < first:
                first_above += 1
            for j in range(first_above, len(above)):
                a, _, other = above[j]
                if a > end:
                    break
                p, q = root(other), root(label)
                if p != q:
                    parent[q] = p
                    boxes[p] = [min(boxes[p][0], boxes[q][0]), min(boxes[p][1], boxes[q][1]),
                                max(boxes[p][2], boxes[q][2]), max(boxes[p][3], boxes[q][3])]
            here.append((first, end, label))
        above = here
        previous_row = row
    return [[v * factor for v in boxes[i]] for i in range(len(parent)) if parent[i] == i]


def _letters_beside(mask, blobs, box, dpi: float) -> tuple[float, float] | None:
    """The full height and usual stroke width of the marks of letter size in the frame's row, or None without any."""
    from statistics import median

    import numpy as np

    x0, y0, x1, y1 = box
    reach, low, high = max(BESIDE_PT * dpi / 72, 9 * (y1 - y0)), 3.5 * dpi / 72, 24 * dpi / 72
    near = [(a0, b0, a1, b1) for a0, b0, a1, b1 in blobs
            if low <= b1 - b0 <= high and a1 - a0 <= 2 * high and max(a0 - x1, x0 - a1) <= reach
            and min(b1, y1) - max(b0, y0) >= 0.5 * min(b1 - b0, y1 - y0)
            and not (a0 < x1 and x0 < a1 and b0 < y1 and y0 < b1)]
    if not near:
        return None
    strokes = []
    for a0, b0, a1, b1 in near:
        patch = np.pad(mask[b0:b1, a0:a1], ((0, 0), (1, 1))).astype(np.int8)
        step = np.diff(patch, axis=1)
        runs = np.nonzero(step == -1)[1] - np.nonzero(step == 1)[1]
        if len(runs):
            strokes.append(float(np.median(runs)))
    heights = sorted(b1 - b0 for _, b0, _, b1 in near)
    return heights[int(0.75 * (len(heights) - 1) + 0.5)], median(strokes) if strokes else 0.0  # a yod is no measure


def _among_letters(blobs, box) -> bool:
    """Whether the frame is one letter of a word or of a spaced-out title: the mark next to it is of its own height, and
    stands no further from it than from the mark after that."""
    x0, y0, x1, y1 = box
    tall = y1 - y0
    row = [b for b in blobs if min(b[3], y1) - max(b[1], y0) >= 0.5 * min(b[3] - b[1], tall) and 0.3 * tall <= b[3] - b[1] <= 2 * tall
           and not (b[0] < x1 and x0 < b[2])]
    for near, far in ((sorted((b for b in row if b[0] >= x1), key=lambda b: b[0]), lambda a, b: b[0] - a[2]),
                      (sorted((b for b in row if b[2] <= x0), key=lambda b: -b[2]), lambda a, b: a[0] - b[2])):
        if len(near) < 2:
            continue
        gap, next_gap = far(box, near[0]), far(near[0], near[1])
        alike = abs((near[0][3] - near[0][1]) - tall) <= ALIKE * tall or abs((near[1][3] - near[1][1]) - tall) <= ALIKE * tall
        if alike and gap <= 1.5 * max(next_gap, 0.08 * tall):
            return True
    return False


def _thickest_side(mask, box) -> float:
    """The mean ink depth of the frame's thickest side, away from the corners: a letter has at least one full stroke."""
    x0, y0, x1, y1 = box
    side = min(x1 - x0, y1 - y0)
    cut, deep = round(0.25 * side), max(3, round(0.3 * side))
    bands = (mask[y0:y0 + deep, x0 + cut:x1 - cut].sum(axis=0), mask[y1 - deep:y1, x0 + cut:x1 - cut].sum(axis=0),
             mask[y0 + cut:y1 - cut, x0:x0 + deep].sum(axis=1), mask[y0 + cut:y1 - cut, x1 - deep:x1].sum(axis=1))
    import numpy as np

    return max(float(np.median(b)) for b in bands)


def _is_box(mask, blobs, box, stroke: float, shape: str, dpi: float) -> str | None:
    """Which kind of box a frame is, or None for a letter: "large", clearly taller than the letters beside it, "small", about
    their height but drawn thinner and standing alone, or "like", a square between the two: one when a sure box is like it."""
    side = min(box[2] - box[0], box[3] - box[1])
    if not _beside_is_clear(mask, box, side):
        return None
    letters = _letters_beside(mask, blobs, box, dpi)
    if letters is None or _among_letters(blobs, box):
        return None
    height, width = letters
    if side >= OVER_LETTERS[shape] * height:
        return "large" if side >= 7.0 * dpi / 72 else None
    if (shape == "square" and side >= SMALL_FRAME * height and _stands_alone(mask, box, side)
            and max(stroke, _thickest_side(mask, box)) <= THIN_STROKE * width):
        return "small"
    return "like" if shape == "square" and side >= max(OVER_LETTERS_LIKE * height, 7.0 * dpi / 72) else None


def _circles(mask, blobs, shortest: int, longest: int, dpi: float):
    import numpy as np

    angles = np.linspace(0, 2 * np.pi, 72, endpoint=False)
    horizontal, vertical = np.cos(angles), np.sin(angles)
    shares = np.linspace(1.02, 0.7, 14)
    outer = shares >= 0.84
    for x0, y0, x1, y1 in blobs:
        wide, tall = x1 - x0, y1 - y0
        if not (shortest * 0.95 <= min(wide, tall) and max(wide, tall) <= longest * 1.1 and max(wide, tall) <= MAX_RATIO * min(wide, tall)):
            continue
        patch = mask[y0:y1, x0:x1]
        rows, columns = np.nonzero(patch.any(axis=1))[0], np.nonzero(patch.any(axis=0))[0]
        y0, y1, x0, x1 = y0 + int(rows[0]), y0 + int(rows[-1]) + 1, x0 + int(columns[0]), x0 + int(columns[-1]) + 1
        cx, cy, rx, ry = (x0 + x1 - 1) / 2, (y0 + y1 - 1) / 2, (x1 - x0) / 2, (y1 - y0) / 2
        xs = np.clip(np.round(cx + (rx * shares)[:, None] * horizontal).astype(int), 0, mask.shape[1] - 1)
        ys = np.clip(np.round(cy + (ry * shares)[:, None] * vertical).astype(int), 0, mask.shape[0] - 1)
        samples = mask[ys, xs]
        hit = samples[outer].any(axis=0)
        depth = samples.sum(axis=0)
        side = min(x1 - x0, y1 - y0)
        stroke = float(np.median(depth)) * 0.32 / 13 * side / 2
        if hit.mean() >= EDGE_INK + 0.05 and stroke <= max(3.0, 0.2 * side):
            yield (x0, y0, x1, y1), max(2, round(stroke))


def _state(mask, box, stroke: int, shape: str) -> tuple[str | None, float]:
    import numpy as np

    x0, y0, x1, y1 = box
    side = min(x1 - x0, y1 - y0)
    inset = stroke + max(2, round((0.12 if shape == "square" else 0.2) * side))
    inner = mask[y0 + inset:y1 - inset, x0 + inset:x1 - inset]
    if min(inner.shape) < 4:
        return None, 0.0
    share = float(inner.mean())
    if share <= EMPTY_INK:
        return EMPTY, share
    if share < MARKED_INK:
        return None, share
    height, width = inner.shape
    quarters = [inner[:height // 2, :width // 2], inner[:height // 2, width // 2:],
                inner[height // 2:, :width // 2], inner[height // 2:, width // 2:]]
    weights = np.array([q.mean() for q in quarters])
    return (CROSSED if weights.min() >= 0.45 * weights.max() else TICKED), share


def _number_boxes(frames) -> set:
    """The frames that stand in a row of ``ROW_BOXES`` or more of one size, close together: the digits of a number, each in its
    box. The options of a form have words between them."""
    frames = sorted(set(frames))
    row_of = {}
    for i, a in enumerate(frames):
        wide, tall = a[2] - a[0], a[3] - a[1]
        for b in frames[i + 1:]:
            if b[0] - a[2] > ROW_GAP * wide:
                break
            if b[0] >= a[2] - 0.2 * wide and abs(b[1] - a[1]) <= 0.25 * tall and max(abs(b[2] - b[0] - wide), abs(b[3] - b[1] - tall)) <= 0.2 * tall:
                row = row_of.get(a, {a}) | row_of.get(b, {b})
                for frame in row:
                    row_of[frame] = row
    return {frame for frame, row in row_of.items() if len({round(f[0] / max(1, 0.5 * (f[2] - f[0]))) for f in row}) >= ROW_BOXES}


def find_boxes(image, dpi: float, *, ink=None) -> list[TickBox]:
    """The tick boxes of a page image that stands straight, top to bottom."""
    import numpy as np

    if 50 <= dpi < LOOK_DPI:  # a frame's line is a pixel or two there: too few to tell it from a letter's stroke
        from PIL import Image

        grow = LOOK_DPI / dpi
        larger = image.convert("L").resize((round(image.width * grow), round(image.height * grow)), Image.Resampling.LANCZOS)
        return [replace(b, bbox=tuple(round(v / grow) for v in b.bbox)) for b in find_boxes(larger, LOOK_DPI)]
    mask = _ink(image, dpi) if ink is None else ink
    if mask.mean() > MAX_INK_SHARE:
        return []
    shortest, longest = round(MIN_SIDE_PT * dpi / 72), round(MAX_SIDE_PT * dpi / 72)
    blobs = _blobs(mask, max(1, round(dpi / 150)))
    found: list[TickBox] = []
    small: list[bool] = []
    like: list[TickBox] = []
    frames_of = (("square", list(_squares(mask, shortest, longest, dpi))), ("round", list(_circles(mask, blobs, shortest, longest, dpi))))
    if not any(frames for _, frames in frames_of):
        return []
    alone = [box for _, frames in frames_of for box, _ in frames if _stands_alone(mask, box, min(box[2] - box[0], box[3] - box[1]))]
    blobs = [b for b in blobs if not any(b[0] < x1 and x0 < b[2] and b[1] < y1 and y0 < b[3] for x0, y0, x1, y1 in alone)]
    if not blobs:
        return []  # a box needs nearby letters to establish its size
    _, tops, _, bottoms = np.asarray(blobs).T
    written = _number_boxes([box for box, _ in frames_of[0][1]])
    for shape, frames in frames_of:
        for box, stroke in frames:
            x0, y0, x1, y1 = box
            if box in written:
                continue
            if any(x0 < b.bbox[2] and b.bbox[0] < x1 and y0 < b.bbox[3] and b.bbox[1] < y1 for b in found):
                continue
            nearby = [blobs[i] for i in np.flatnonzero((tops < y1) & (bottoms > y0))]
            kind = _is_box(mask, nearby, box, stroke, shape, dpi)
            if kind is None:
                continue
            slack = max(2, round(0.012 * dpi))
            if shape == "square" and all(_goes_on(mask, y, y + stroke, x0, x1, slack) for y in (y0, y1 - stroke)):
                continue  # one of several boxes that share their sides
            state, ink = _state(mask, box, stroke, shape)
            if _thickest_side(mask, box) > (MAX_EMPTY_STROKE if state == EMPTY else MAX_MARKED_STROKE) * min(x1 - x0, y1 - y0):
                if kind != "large" or state not in (TICKED, CROSSED):
                    continue
                kind = "like"  # what is drawn over a side says nothing of how thick it is
            if kind == "like" or ink > FILLED_INK:
                if kind != "small" and ink <= SCRIBBLED_INK:
                    like.append(TickBox(box, state, ink, shape))
            else:
                found.append(TickBox(box, state, ink, shape))
                small.append(kind == "small" or ink > DENSE_INK)
    sides = [min(b.bbox[2] - b.bbox[0], b.bbox[3] - b.bbox[1]) for b in found]
    found = [b for i, b in enumerate(found) if not small[i] or any(
        j != i and abs(sides[j] - sides[i]) <= max(2, SMALL_PAIR * sides[i]) for j in range(len(found)))]
    sure = [(min(b.bbox[2] - b.bbox[0], b.bbox[3] - b.bbox[1]), b.state) for b in found if b.ink <= DENSE_INK]
    for b in like:
        side = min(b.bbox[2] - b.bbox[0], b.bbox[3] - b.bbox[1])
        if any(abs(side - other) <= max(2, (LIKE_OTHERS if b.ink <= FILLED_INK else SMALL_PAIR) * side) and (b.ink <= FILLED_INK or state == EMPTY)
               for other, state in sure) and not any(
                b.bbox[0] < f.bbox[2] and f.bbox[0] < b.bbox[2] and b.bbox[1] < f.bbox[3] and f.bbox[1] < b.bbox[3] for f in found):
            found.append(b)
    return sorted(found, key=lambda b: (b.bbox[1], b.bbox[0]))


def without_boxes(image, boxes: list[TickBox], dpi: float):
    """A copy of the image with the frames and their marks painted over with the paper around them."""
    import numpy as np
    from PIL import ImageDraw

    if not boxes:
        return image
    gray = np.asarray(image.convert("L"))
    cleaned = image.copy() if image.mode in ("L", "RGB") else image.convert("RGB")
    pen = ImageDraw.Draw(cleaned)
    pad = max(2, round(0.01 * dpi))
    for box in boxes:
        x0, y0, x1, y1 = box.bbox
        around = gray[max(0, y0 - 4 * pad):y1 + 4 * pad, max(0, x0 - 4 * pad):x1 + 4 * pad]
        level = int(np.percentile(around, 75))
        pen.rectangle((x0 - pad, y0 - pad, x1 + pad, y1 + pad), fill=level if cleaned.mode == "L" else (level,) * 3)
    return cleaned


def _rtl(line) -> bool:
    hebrew = sum("א" <= ch <= "ת" for ch in line.text)
    return hebrew >= sum(ch.isascii() and ch.isalpha() for ch in line.text)


def _whole(line) -> bool:
    return bool(line.words) and line.text == " ".join(w.text for w in line.words) and len(line.confidences) == len(line.words)


def _join_over(lines: list, box, dpi: float, place) -> None:
    """Make one line of the two that end and begin at a box: with the box painted out, Tesseract can see two columns."""
    x0, y0, x1, y1 = box
    reach, tall = JOIN_PT * dpi / 72, y1 - y0
    level = [place(line.bbox) for line in lines]
    row = [i for i, line in enumerate(lines) if _whole(line) and level[i][3] - level[i][1] <= 2.5 * tall
           and level[i][1] - 0.2 * tall <= (y0 + y1) / 2 <= level[i][3] + 0.2 * tall]
    right = [i for i in row if -2 <= level[i][0] - x1 <= reach]
    left = [i for i in row if -2 <= x0 - level[i][2] <= reach]
    if len(right) != 1 or len(left) != 1 or not _rtl(lines[right[0]]) or not _rtl(lines[left[0]]):
        return
    a, b = lines[right[0]], lines[left[0]]
    aa, bb = level[right[0]], level[left[0]]
    if min(aa[3], bb[3]) - max(aa[1], bb[1]) < 0.5 * min(aa[3] - aa[1], bb[3] - bb[1]):
        return
    lines[right[0]] = replace(a, text=f"{a.text} {b.text}", words=[*a.words, *b.words], confidences=[*a.confidences, *b.confidences],
                              bbox=[min(a.bbox[0], b.bbox[0]), min(a.bbox[1], b.bbox[1]), max(a.bbox[2], b.bbox[2]), max(a.bbox[3], b.bbox[3])])
    del lines[left[0]]


def put_back(result: OcrResult, boxes: list[TickBox], dpi: float, *, place=lambda box: box) -> OcrResult:
    """The reading with each clear box's sign as a word at its place in its line."""
    lines = list(result.lines)
    for box in boxes:
        if box.state is None:
            continue
        level = place(box.bbox)
        x0, y0, x1, y1 = level
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        _join_over(lines, level, dpi, place)
        best = None
        for i, line in enumerate(lines):
            a0, b0, a1, b1 = place(line.bbox)
            if not (b0 - 0.3 * (y1 - y0) <= cy <= b1 + 0.3 * (y1 - y0)) or b1 - b0 > 3 * (y1 - y0):
                continue
            away = max(0.0, a0 - x1, x0 - a1)
            rank = away, abs(cy - (b0 + b1) / 2)
            if away <= NEAR_PT * dpi / 72 and (best is None or rank < best[0]):
                best = rank, i
        word = OcrWord(box.state, [float(v) for v in box.bbox], 100.0, inserted=True)
        if best is None:
            lines.append(OcrLine(box.state, list(word.bbox), [100.0], words=[word]))
            continue
        line = lines[best[1]]
        if not _whole(line):
            continue
        rtl = _rtl(line)
        at = next((k for k, w in enumerate(line.words)
                   if ((w.bbox[0] + w.bbox[2]) / 2 < cx if rtl else (w.bbox[0] + w.bbox[2]) / 2 > cx)), len(line.words))
        words = [*line.words[:at], word, *line.words[at:]]
        x0, y0, x1, y1 = box.bbox
        lines[best[1]] = replace(line, text=" ".join(w.text for w in words), words=words,
                                 confidences=[*line.confidences[:at], 100.0, *line.confidences[at:]],
                                 bbox=[min(line.bbox[0], x0), min(line.bbox[1], y0), max(line.bbox[2], x1), max(line.bbox[3], y1)])
    return replace(result, lines=lines)


def outside(boxes: list[TickBox], tables, scale: float) -> list[TickBox]:
    """The boxes that stand in none of the tables (points)."""
    return [b for b in boxes if not any(
        t[0] * scale <= (b.bbox[0] + b.bbox[2]) / 2 <= t[2] * scale and t[1] * scale <= (b.bbox[1] + b.bbox[3]) / 2 <= t[3] * scale
        for t in tables)]


def in_window(boxes: list[TickBox], window) -> list[TickBox]:
    """The boxes inside a cell's window (pixels), placed in it."""
    if window is None:
        return []
    left, top, right, bottom = window
    return [replace(b, bbox=(b.bbox[0] - left, b.bbox[1] - top, b.bbox[2] - left, b.bbox[3] - top)) for b in boxes
            if b.bbox[0] >= left - 2 and b.bbox[1] >= top - 2 and b.bbox[2] <= right + 2 and b.bbox[3] <= bottom + 2]


def in_cell(text: str, result: OcrResult | None, boxes: list[TickBox], dpi: float) -> str:
    """A cell's text with its signs: at their places when the text is the reading's own, else before it."""
    if result is not None and text == "\n".join(line.text for line in result.lines if line.text.strip()):
        return "\n".join(line.text for line in put_back(result, boxes, dpi).lines if line.text.strip())
    signs = " ".join(b.state for b in sorted(boxes, key=lambda b: (b.bbox[1], -b.bbox[0])) if b.state)
    return f"{signs} {text}".strip()


def record(boxes: list[TickBox], scale: float) -> dict:
    """What the page's signals say of its boxes."""
    return {"empty": sum(b.state == EMPTY for b in boxes), "marked": sum(b.state in (TICKED, CROSSED) for b in boxes),
            "unsure": sum(b.state is None for b in boxes),
            "boxes": [{"bbox": [round(v / scale, 1) for v in b.bbox], "state": b.state} for b in boxes]}
