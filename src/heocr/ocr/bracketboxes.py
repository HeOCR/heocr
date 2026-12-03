"""Tick boxes printed as bracket signs, ``[X]`` and ``[ ]``: where they stand in a piece of a line, and which is marked.

A recognizer reads such a box as anything that looks like it: a doubled or extra letter, a small x, and, worst, a letter
or figure in an empty one. The two brackets are separate pieces of ink, each compared with a drawn bracket; what stands
between them is either nothing, or an X by its four gaps. Only what the ink shows surely is said.
"""
from __future__ import annotations

MARKED, EMPTY, UNSURE = "[X]", "[ ]", "unsure"
MIN_HEIGHT = 9  # pixels: a smaller bracket shows no shape
MIN_CONTRAST = 28  # grey levels between paper and ink
WORK_HEIGHT = 90  # pixels: crops are brought to this height first, at most six times enlarged
LEVELS = (0.5, 0.36)  # where between paper and ink the edge is put; the second for thin, blurred print
SLANTS = (0.0, -0.03, 0.03, -0.06, 0.06, -0.1, 0.1, 0.15, 0.2)  # sideways shift over height that is tried: a tilted page, a slanted type
TALL = 0.3  # share of the crop's height that a bracket has at least
WIDE = (0.1, 0.48)  # a bracket's width over its height
BRACKET = 0.1  # ink more than a pixel off a drawn bracket of the best stroke widths, and the reverse, over its own ink
BACK = 0.6  # share of its height where its outer edge is inked
APART = (0.12, 1.6)  # inner distance of the two brackets over their height
SAME_SLANT = 0.07  # the two brackets lean alike
ALIKE = 0.08  # their tops and their feet differ by at most this share of the height, their widths by twice that
SPECK = 0.004  # share of the inner surface: ink up to this is dust
EMPTY_FROM = 0.18  # an empty pair is at least so far apart (over its height): nothing could stand in a narrower one
GAP = 0.25  # an X has a gap at each of its four sides that reaches so far in, at least (share of its width or height)
FACING = (0.1, 0.12)  # its left and right gap are deepest at the same height, its upper and lower one at the same place
CENTRED = 0.2  # and all four near the middle. An alef's side gaps lie at different heights


def _pieces(mask) -> list[tuple[int, int, int, int, object]]:
    """The connected pieces of ink, ``(x0, x1, y0, y1, mask)``, from runs of ink joined row by row."""
    import numpy as np

    parent: list[int] = []

    def root(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    runs, above = [], []
    for y in range(mask.shape[0]):
        edges = np.flatnonzero(np.diff(np.concatenate(([0], mask[y].astype(np.int8), [0]))))
        row = []
        for x0, x1 in zip(edges[::2].tolist(), edges[1::2].tolist()):
            me = len(parent)
            parent.append(me)
            for a0, a1, other in above:
                if a0 <= x1 and x0 <= a1:
                    parent[root(me)] = root(other)
            row.append((x0, x1, me))
            runs.append((y, x0, x1, me))
        above = row
    groups: dict[int, list] = {}
    for run in runs:
        groups.setdefault(root(run[3]), []).append(run)
    out = []
    for group in groups.values():
        x0, x1 = min(r[1] for r in group), max(r[2] for r in group)
        y0, y1 = group[0][0], group[-1][0] + 1
        own = np.zeros((y1 - y0, x1 - x0), dtype=bool)
        for y, a, b, _ in group:
            own[y - y0, a - x0:b - x0] = True
        out.append((x0, x1, y0, y1, own))
    return sorted(out, key=lambda p: p[0])


def _sheared(own, slant: float):
    """The ink with its rows shifted sideways by slant pixels a row, cut to what is inked."""
    import numpy as np

    if not slant:
        return own
    height, width = own.shape
    shifts = np.round(slant * np.arange(height)).astype(int)
    shifts -= shifts.min()
    out = np.zeros((height, width + int(shifts.max())), dtype=bool)
    for y, shift in enumerate(shifts):
        out[y, shift:shift + width] = own[y]
    inked = np.flatnonzero(out.any(axis=0))
    return out[:, inked[0]:inked[-1] + 1]


def _grown(own):
    """The ink one pixel wider on every side."""
    import numpy as np

    wide = np.pad(own, 1)
    wide = wide | np.roll(wide, 1, 0) | np.roll(wide, -1, 0)
    return (wide | np.roll(wide, 1, 1) | np.roll(wide, -1, 1))[1:-1, 1:-1]


def _is_bracket(own, way: int) -> bool:
    """Whether a piece of ink is a left (``way`` 1) or a right (-1) bracket: an upright with two ends, all edges straight."""
    import numpy as np

    height, width = own.shape
    if not WIDE[0] <= width / height <= WIDE[1]:
        return False
    own = own[:, ::way]
    band, far = max(1, round(0.12 * height)), max(1, round(0.25 * width))
    if own[round(0.25 * height):round(0.75 * height), -far:].any() or not (own[:band, -far:].any() and own[-band:, -far:].any()):
        return False
    if own[:, :max(1, round(0.2 * width))].any(axis=1).mean() < BACK:
        return False  # an I or a 1 has ends on both sides
    grown, most = _grown(own), BRACKET * own.sum()
    for upright in range(max(1, round(0.25 * width)), round(0.75 * width) + 1):
        for end in range(max(1, round(0.03 * height)), round(0.17 * height) + 1):
            drawn = np.zeros_like(own)
            drawn[:, :upright] = drawn[:end] = drawn[-end:] = True
            if (own & ~_grown(drawn)).sum() + (drawn & ~grown).sum() <= most:
                return True
    return False


def _slants(own, way: int) -> list[float]:
    return [s for s in SLANTS if _is_bracket(_sheared(own, s), way)]


def _gap(square) -> tuple[float, float]:
    """``(how far the free surface reaches in from the left, at which height it does)``, both as shares of the side."""
    import numpy as np

    side = len(square)
    depth = np.where(square.any(axis=1), square.argmax(axis=1), side)[4:side - 4]
    return depth.max() / side, float((np.flatnonzero(depth >= depth.max() - 1).mean() + 4) / (side - 1))


def _is_cross(mark) -> bool:
    import numpy as np
    from PIL import Image

    rows = np.flatnonzero(mark.any(axis=1))
    tight = mark[rows[0]:rows[-1] + 1]
    if min(tight.shape) < 5 or not 0.5 <= tight.shape[1] / tight.shape[0] <= 1.6:
        return False
    side = 31
    square = np.asarray(Image.fromarray(tight.astype(np.uint8) * 255).resize((side, side), Image.Resampling.BOX)) >= 112
    left, right, top, foot = _gap(square), _gap(square[:, ::-1]), _gap(square.T), _gap(square[::-1].T)
    return (min(g[0] for g in (left, right, top, foot)) >= GAP and abs(left[1] - right[1]) <= FACING[0]
            and abs(top[1] - foot[1]) <= FACING[1] and max(abs(g[1] - 0.5) for g in (left, right, top, foot)) <= CENTRED)


def _between(pieces, left, right, slant: float) -> str:
    """What stands between the two: every piece of ink whose middle lies there."""
    y0, y1 = min(left[2], right[2]), max(left[3], right[3])
    height, apart = y1 - y0, right[0] - left[1]
    middle = [p for p in pieces if p is not left and p is not right and left[0] < (p[0] + p[1]) / 2 < right[1]
              and p[2] < y1 and p[3] > y0 and p[4].sum() > SPECK * height * max(1, apart)]
    if not middle:
        return EMPTY if apart >= EMPTY_FROM * height else UNSURE
    marks = [p for p in middle if p[2] >= y0 - 0.1 * height and p[3] <= y1 + 0.1 * height]  # not a ruled line across the pair
    if len(middle) != 1 or not marks or marks[0][3] - marks[0][2] < 0.35 * height:
        return UNSURE
    return MARKED if _is_cross(_sheared(marks[0][4], slant)) else UNSURE


def _pairs(mask) -> list[tuple[int, int, str]]:
    tall = max(MIN_HEIGHT, TALL * mask.shape[0])
    pieces = _pieces(mask)
    strokes = [p for p in pieces if p[3] - p[2] >= tall and WIDE[0] <= (p[1] - p[0]) / (p[3] - p[2]) <= WIDE[1] + max(SLANTS)]
    out: list[tuple[int, int, str]] = []
    leaning: dict[tuple[int, int], list[float]] = {}
    for i, left in enumerate(strokes):
        height = left[3] - left[2]
        if out and left[0] < out[-1][1]:
            continue
        for j, right in enumerate(strokes[i + 1:], i + 1):
            apart, widths = right[0] - left[1], (right[1] - right[0]) - (left[1] - left[0])
            if apart > APART[1] * height:
                break
            if (apart < APART[0] * height or abs(widths) > max(2, 2 * ALIKE * height)
                    or max(abs(right[2] - left[2]), abs(right[3] - left[3])) > max(2, ALIKE * height)):
                continue
            for k, way in ((i, 1), (j, -1)):
                if (k, way) not in leaning:
                    leaning[k, way] = _slants(strokes[k][4], way)
            lean = [(a + b) / 2 for a in leaning[i, 1] for b in leaning[j, -1] if abs(a - b) <= SAME_SLANT]
            if lean:
                out.append((left[0], right[1], _between(pieces, left, right, min(lean, key=abs))))
                break
    return out


def bracket_boxes(image) -> list[tuple[int, int, str]]:
    """The bracket pairs of a piece of a line, left to right: ``(first column, end column, state)`` in its pixels. The
    state is ``"[X]"``, ``"[ ]"``, or ``"unsure"`` when the brackets are there and what is between them is not clear."""
    import numpy as np
    from PIL import Image

    gray = image.convert("L")
    if min(gray.size) < MIN_HEIGHT:
        return []
    scale = min(6.0, WORK_HEIGHT / gray.height)
    if scale != 1:
        gray = gray.resize((round(gray.width * scale), round(gray.height * scale)), Image.Resampling.BICUBIC if scale > 1 else Image.Resampling.BOX)
    values = np.asarray(gray).astype(np.float32)
    paper, ink = float(np.percentile(values, 85)), float(np.percentile(values, 1.5))
    if paper - ink < MIN_CONTRAST:
        return []
    found: list[tuple[int, int, str]] = []
    for level in LEVELS:
        for x0, x1, state in _pairs(values < paper - level * (paper - ink)):
            x0, x1 = int(x0 / scale), min(image.width, int(x1 / scale) + 1)
            same = next((k for k, f in enumerate(found) if f[0] < x1 and x0 < f[1]), None)
            if same is None:
                found.append((x0, x1, state))
            elif found[same][2] == UNSURE:
                found[same] = (x0, x1, state)
            elif state not in (UNSURE, found[same][2]):
                found[same] = (*found[same][:2], UNSURE)  # marked at one level and empty at the other: not clear
    return sorted(found)
