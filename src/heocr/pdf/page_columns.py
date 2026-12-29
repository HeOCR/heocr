"""Use the white strip between two columns to order an already recognised scan.

A column of notices can contain tables or numbered lists. The strip must divide
two columns of running text, with full lines on both sides. Rulings, aligned
short entries and additional columns can all disqualify a gap. Coordinates are
measured on the upright scan before restoring the page's original orientation.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
from PIL import Image

from heocr.contract import Block, Line

LONG_SIDE = 1400  # pixels: the page is looked at this small
DARKER = 60  # grey levels darker than the paper is ink
MIDDLE = 0.36, 0.64  # of the page's width: where the gap may stand
NARROWEST, WIDEST = 0.011, 0.075  # of the page's width
TALLEST_LOST = 0.22  # of the page's height: a shorter gap says nothing
EVEN = 0.90  # the narrower column's width against the wider one's
ROWS = 8  # of print in each column, at least
FILLED, SPACE = 0.80, 0.06  # of the column's width: a line of running text spans this much with no wider space than that in it
TALLEST_LINE, CLOSE = 0.022, 0.75  # of the page's height: what is taller is two lines run together on a slanted sheet, or the words of a
# table on its side, which leave more than a quarter of the width white between them
FULL_LINES = 7  # of running text in the two columns
FULL_LINES_RULED = 2  # the same where a ruling over one column stops at the gap
LOOSE, ONE_ROW, MOST_LOOSE = 1.1, 1.8, 3  # line heights of white across both columns before a row that belongs to the page and not to a
# column, such as its number and title; how high that row is; how many there are at the head and at the foot
WIDER = 1.2  # that white against the usual white between a column's own lines, which stand far apart in some print, and the way from
# line to line against the usual way: figures are low and leave more white in the same way
CROSSING, MOST_CROSSING = 0.6, 3  # of the white that every other row leaves at the gap: rows that leave less go across it, with a word
# space in the gap; how many there may be
CENTRED = 0.12  # of the width of the two columns: a heading over both leaves this much free at either side, a column's line does not
THIN = 0.4  # line heights: a lower row is a ruling, and goes with a row close to it
FAR, MARK = 4, 9  # line heights of white before the outermost of them, and how high it may be then: a stamp or a mark in the corner
NOTE_RULE, NOTES, ENDED = 0.12, 0.06, 0.25  # of a column's width: a ruling this long at the foot of one column stands over the page's
# footnotes; how near the gap's end it is, of the page's height; and how much print the other column has beside it at most, a catchword
RULING_REACH = 0.012  # of the page's height: a ruling this near the gap's end that goes on across it closes a table
DOT = 0.35, 0.5  # line heights: a mark this low and narrow is a full stop or one of the dots that lead to a page number
PAIRED, OFF, FEW_FULL = 0.65, 0.2, 0.3  # of one column's rows with a row of the other beside them; how many line heights off that may be;
# and the share of lines of running text under which such rows are a list's entries, or a poem's halves, and not two columns
MORE, ASIDE, BAND, HALF = 0.05, 0.025, 0.014, 0.5  # more columns above or below the two: a gap at least this tall, of the page's height,
# at most this far to the side, of its width, and beside it text that fills this share of the bands, of about a line's height each
TABLE, SHORT = 5, 0.75  # rows of a table over both columns with one short piece at each side, at least; and their share of its rows
LEVEL, ALIGNED, EDGE = 0.5, 0.8, 0.02  # the share of the lower one's height that the two sides of a row have in common; the share of the
# short rows that begin at one edge at either side, and how near to it, of a column's width: headings and signatures side by side stand
# in the middle of their columns
SET_OFF, WRAPPED = 0.5, 1 / 8  # line heights: the white over a table and under it is so much more than that between its rows; and the share of
# its lines that may stand alone, the second line of a long entry
TEXT_LINES = 3  # of running text: a column with fewer may be one table from top to bottom
CLOSE_ROWS, WHITER = 2, 1.25  # a tilt with so many rows fewer is the level one all the same where it leaves this much more white
TILTS = (0, 8, -8, 16, -16, 24, -24, 32, -32, 40, -40)  # pixels sideways over the page's height, for a sheet not laid straight


@dataclass(frozen=True)
class Columns:
    """Two columns, in shares of the page: ``x`` is the middle of the gap at half the page's height, ``lean`` how far it moves to
    the right from the page's top to its foot, ``top`` and ``bottom`` where it begins and ends. ``text``: the lines of running
    text in the left column and in the right one."""

    x: float
    lean: float
    top: float
    bottom: float
    text: tuple[int, int] = (0, 0)


def _runs(mask, least: int = 1) -> list[tuple[int, int]]:
    edges = np.flatnonzero(np.diff(np.r_[0, mask.astype(np.int8), 0]))
    return [(int(a), int(b)) for a, b in zip(edges[::2], edges[1::2]) if b - a >= least]


def _ink(image):
    """The page's ink, small, without specks of one or two pixels."""
    gray = image.convert("L")
    by = LONG_SIDE / max(gray.size)
    gray = gray.resize((max(1, round(gray.width * by)), max(1, round(gray.height * by))), Image.Resampling.BOX)
    pixels = np.asarray(gray).astype(np.float32)
    ink = pixels < np.percentile(pixels, 90) - DARKER
    near, padded = np.zeros_like(ink, np.int16), np.pad(ink, 1).astype(np.int16)
    for i in range(3):
        for j in range(3):
            near += padded[i:i + ink.shape[0], j:j + ink.shape[1]]
    return ink & (near >= 3)


def find(image) -> Columns | None:
    """The two columns of text on ``image``, an upright page, or None."""
    ink = _ink(image)
    height, width = ink.shape
    if min(height, width) < 200:
        return None
    best = None
    for tilt in TILTS:  # the one that shows the gap at its tallest; upright, only a part of a slanted gap is white all the way down
        level = ink
        if tilt:
            shift = np.round(np.linspace(-tilt / 2, tilt / 2, height)).astype(int)
            level = ink[np.arange(height)[:, None], np.clip(np.arange(width)[None] + shift[:, None], 0, width - 1)]
        found, table = _straight(level)
        if table:
            break
        if found is not None and (best is None or found[2] - found[1] > best[0][2] - best[0][1] + 0.02 * height):
            best = found, tilt, level
    if best is None:
        return None
    (x, top, bottom, start, end), tilt, level = best
    level = whole = level[:, start:end]
    level = _level(level)
    middle = round(x) - start
    if _ruled_across(level, top, bottom, 0, middle, middle, level.shape[1]):
        return None  # on a sheet not laid straight a table's ruling is seen only now
    top, bottom = _own_rows(level, middle, top, bottom)
    if (table := _table_over_both(level[top:bottom], middle)) is not None:
        printed = np.flatnonzero(level[top:bottom].any(1))
        before, after = table[0] - printed[0], printed[-1] + 1 - table[1]
        top, bottom = (top, top + table[0]) if before >= after else (top + table[1], bottom)
        if min(before, after) >= MORE * height or not _still_columns(level[top:bottom], middle, height):
            return None  # it stands between columns, or little is left of them: the page is read whole
    text = tuple(_text(side, left, TALLEST_LINE * height) for side, left in ((level[top:bottom, :middle], True), (level[top:bottom, middle:], False)))
    if _side_by_side(level[top:bottom], middle, text) or _more_columns(whole[:top][::-1], middle, *ink.shape) or _more_columns(whole[bottom:], middle, *ink.shape):
        return None
    return Columns(x / width, tilt / width, top / height, bottom / height, text)


def _straight(ink) -> tuple[tuple[float, int, int, int, int] | None, bool]:
    """The gap's middle, top and bottom on a page that stands straight, with the columns' left and right edge, or None; and whether
    a ruling across its end says that it is a table's."""
    height, width = ink.shape
    ink = ink.copy()
    ink[:, :round(0.02 * width)] = ink[:, round(0.98 * width):] = False  # the dark edges of a scan
    rows, across = np.flatnonzero(ink.sum(1) > 2), np.flatnonzero(ink.sum(0) > height * 0.01)
    if len(rows) < 50 or len(across) < 50:
        return None, False
    gap = _tallest_gap(ink, (across[0] + across[-1]) / 2)
    if gap is None:
        return None, False
    x, narrow, top, bottom, first, last = gap
    down = ink[first:last + 1].sum(0)
    left, right = x, x + narrow
    while left > 0 and down[left - 1] <= 1:
        left -= 1
    while right < width - 1 and down[right] <= 1:
        right += 1
    before, after = np.flatnonzero(down[:left] > 1), np.flatnonzero(down[right:] > 1)
    if not len(before) or not len(after) or (right - left) / width > WIDEST:
        return None, False
    start, end = int(before[0]), right + int(after[-1]) + 1
    body = ink[first:last + 1]
    edges = _outer_edge(body, start, left, True), _outer_edge(body, right, end, False)
    # Columns are as wide as their furthest print or, with a stray mark beside one of them, as most of their lines.
    if max(min(pair) / max(pair) for pair in ((left - start, end - right),
                                              (max(left - (start if edges[0] is None else edges[0]), 1),
                                               max((end if edges[1] is None else edges[1]) - right, 1)))) < EVEN:
        return None, False
    if min(len(_runs(body[:, start:left].any(1), 3)), len(_runs(body[:, right:].any(1), 3))) < ROWS:
        return None, False
    if _ruled_across(ink, top, bottom, start, left, right, end):
        return None, True
    full = ruled = 0
    for a, b in ((start if edges[0] is None else edges[0], left), (right, end if edges[1] is None else edges[1])):
        if edges[a == right] is not None and b - a >= 0.2 * width:
            lines, rulings = _full_lines(body[:, a:b], TALLEST_LINE * height)
            full, ruled = full + lines, ruled + rulings
    if full < FULL_LINES and not (ruled and full >= FULL_LINES_RULED):
        return None, False
    top, bottom = _between_rows(ink, top, -1), _between_rows(ink, bottom, 1)
    return ((left + right) / 2, top, bottom, start, end), False


def _tallest_gap(ink, middle: float):
    """The tallest strip of white near the middle: its left edge and width, its top and bottom, and the first and last row of
    print beside it."""
    height, width = ink.shape
    narrow, least, best = max(5, round(NARROWEST * width)), round(TALLEST_LOST * height), None
    sums = np.cumsum(np.pad(ink, ((0, 0), (1, 0))), 1)
    printed = np.flatnonzero(ink.any(1))
    for x in range(round(MIDDLE[0] * width), round(MIDDLE[1] * width) - narrow):
        for top, bottom in _runs(sums[:, x + narrow] == sums[:, x], least):
            beside = printed[np.searchsorted(printed, top):np.searchsorted(printed, bottom)]
            if len(beside) < 20 or beside[-1] - beside[0] < least:
                continue
            first, last = int(beside[0]), int(beside[-1])
            score = (last - first) - 2 * abs(x + narrow / 2 - middle)
            if best is None or (score, x, first, last, top, bottom) > best:
                best = score, x, first, last, top, bottom
    if best is None:
        return None
    _, x, first, last, top, bottom = best
    return x, narrow, top, bottom, first, last


def _outer_edge(body, start: int, end: int, left: bool) -> int | None:
    """Where most lines of a column begin on the side away from the gap; None with too few lines to say."""
    column = body[:, start:end]
    ends = [np.flatnonzero(column[a:b].any(0))[0 if left else -1] + (not left) for a, b in _runs(column.any(1), 3)]
    return start + int(np.percentile(ends, 15 if left else 85)) if len(ends) >= 4 else None


def _ruled_across(ink, top: int, bottom: int, start: int, left: int, right: int, end: int) -> bool:
    """Whether a ruling goes across the gap where it begins or ends."""
    height, width = ink.shape
    reach, past = round(RULING_REACH * height), 0.08 * width
    for y in (*range(max(0, top - reach), top + 1), *range(bottom - 1, min(height, bottom + reach))):
        if not 0.015 * height < y < 0.985 * height:
            continue
        row = ink[y, start:end]
        cuts = [0, *(cut for space in _runs(~row) if space[1] - space[0] > 6 for cut in space), len(row)]
        if any(a + start < left - past and b + start > right + past and row[a:b].mean() > 0.8 for a, b in zip(cuts[::2], cuts[1::2])):
            return True
    return False


def _full_lines(column, tallest: float) -> tuple[int, int]:
    """How many lines of running text fill the column, and how many rulings do."""
    width, full, rulings = column.shape[1], 0, 0
    rows = _runs(column.any(1))
    high = float(np.median([b - a for a, b in rows if b - a > 3] or [0]))
    for a, b in rows:
        line = column[a:b]
        if b - a <= 6 or line.mean() > 0.55:
            rulings += any(line[k:k + 3].any(0).mean() > 0.85 for k in range(max(1, b - a - 2)))
            continue
        if b - a > tallest and line.any(0).mean() < CLOSE:
            continue
        start = last = longest = None
        for left, right in _runs(line.any(0)):
            if right - left <= DOT[1] * high and np.ptp(np.flatnonzero(line[:, left:right].any(1))) + 1 <= DOT[0] * high:
                continue
            if start is None or left - last > SPACE * width:
                start = left
            last = right
            longest = max(longest or 0, last - start)
        full += (longest or 0) >= FILLED * width
    return full, rulings


def _text(side, left: bool, tallest: float) -> int:
    """The lines of running text in one of the two columns; ``side`` is the page's ink from its outer edge to the gap."""
    across, edge = np.flatnonzero(side.any(0)), _outer_edge(side, 0, side.shape[1], left)
    if not len(across):
        return 0
    start, end = across[0], across[-1] + 1
    if edge is not None:
        start, end = (edge, end) if left else (start, edge)
    return _full_lines(side[:, start:end], tallest)[0]


def _table_over_both(ink, middle: int) -> tuple[int, int] | None:
    """Where a table stands whose own gap the columns' gap runs on into, such as a list of names with a post beside each: many rows with one
    short piece at each side. Read as two columns, all the names would come before all the posts."""
    sides = []
    for side, left in ((ink[:, :middle], True), (ink[:, middle:], False)):
        edge = _outer_edge(side, 0, side.shape[1], left)
        start, end = (0 if edge is None else edge, middle) if left else (0, side.shape[1] if edge is None else edge)
        width, rows = max(end - start, 1), []
        for a, b in _runs(side.any(1), 4):
            printed = _runs(side[a:b].any(0))
            hole = max((right[0] - left[1] for left, right in zip(printed, printed[1:])), default=0)
            low, high = printed[0][0], printed[-1][1]
            rows.append((a, b, low / width, high / width, hole <= SPACE * width and high - low < FILLED * width))
        sides.append(rows)
    if min(map(len, sides)) < TABLE:
        return None
    line = float(np.median([row[1] - row[0] for rows in sides for row in rows]))
    one, other = sides
    rows, i, j = [], 0, 0  # top and bottom of what stands level at both sides, and the two where each is one short piece; or of a line alone
    while i < len(one) or j < len(other):
        a, b = one[i] if i < len(one) else None, other[j] if j < len(other) else None
        if a and b and min(a[1], b[1]) - max(a[0], b[0]) >= LEVEL * min(a[1] - a[0], b[1] - b[0]):
            short = a[4] and b[4] and max(a[1] - a[0], b[1] - b[0]) <= ONE_ROW * line
            rows.append((min(a[0], b[0]), max(a[1], b[1]), (a, b) if short else None, True))
            i, j = i + 1, j + 1
        elif b is None or a and a[0] < b[0]:
            rows.append((a[0], a[1], None, False))
            i += 1
        else:
            rows.append((b[0], b[1], None, False))
            j += 1
    whites = [low[0] - high[1] for high, low in zip(rows, rows[1:])]
    found = None
    for start in range(len(rows)):
        if start and whites[start - 1] < LOOSE * line:
            continue
        # From white across both columns down to the next that is wider than the white between the rows so far.
        for end in range(start + TABLE, len(rows) + 1):
            block, inside = rows[start:end], whites[start:end - 1]
            least = max(LOOSE * line, float(np.median(inside)) + SET_OFF * line)
            if max(inside) >= least:
                break
            if start and whites[start - 1] < least or end < len(rows) and whites[end - 1] < least:
                continue
            if not block[0][3] or sum(not row[3] for row in block) > WRAPPED * len(block):
                continue  # the lines of one column go on past the other's: no table
            short = [row[2] for row in block if row[2]]
            if len(short) >= max(TABLE, SHORT * len(block)) and all(
                    max(np.mean(np.abs(ends - np.median(ends)) <= EDGE) for ends in np.array([row[side][2:4] for row in short], float).T) >= ALIGNED
                    for side in (0, 1)) and (found is None or len(block) > found[2]):
                found = block[0][0], block[-1][1], len(block)
    return found and found[:2]


def _still_columns(ink, middle: int, height: int) -> bool:
    """Whether what a table beside them leaves of the two columns is columns of text by itself."""
    sides = ink[:, :middle], ink[:, middle:]
    return (len(ink) >= TALLEST_LOST * height and min(len(_runs(side.any(1), 3)) for side in sides) >= ROWS
            and sum(_text(side, left, TALLEST_LINE * height) for side, left in zip(sides, (True, False))) >= FULL_LINES)


def _side_by_side(ink, middle: int, text: tuple[int, int]) -> bool:
    """Whether the rows at the two sides belong together: words with what is said of them, or the two halves of a poem's lines."""
    sides = ink[:, :middle], ink[:, middle:]
    rows = [_runs(side.any(1), 4) for side in sides]
    if min(map(len, rows)) < 4:
        return False
    line = np.median([b - a for side in rows for a, b in side])
    one, other = (np.array([(a + b) / 2 for a, b in side]) for side in rows)
    apart = np.abs(one[:, None] - other[None])
    if max((apart.min(1) <= OFF * line).mean(), (apart.min(0) <= OFF * line).mean()) < PAIRED:
        return False
    share = sum(lines / len(own) / 2 for lines, own in zip(text, rows))
    return share < FEW_FULL


def _more_columns(ink, middle: int, height: int, width: int) -> bool:
    """Whether two columns of running text stand in what is left above or below the two: the same ones, on a sheet that is not flat, so
    that no straight gap parts all of them, or others under a heading of their own. Read as one column their lines would be mixed."""
    narrow, least, band = max(5, round(NARROWEST * width)), round(MORE * height), max(1, round(BAND * height))
    sums = np.cumsum(np.pad(ink, ((0, 0), (1, 0))), 1)
    for x in range(max(0, middle - round(ASIDE * width) - narrow // 2), min(ink.shape[1] - narrow, middle + round(ASIDE * width) - narrow // 2)):
        for a, b in _runs(sums[:, x + narrow] == sums[:, x], least):
            printed = a + np.flatnonzero(ink[a:b].any(1))
            if len(printed) and printed[-1] - printed[0] >= least and all(
                    _filled(side[printed[0]:printed[-1]], band) >= HALF for side in (ink[:, :x], ink[:, x + narrow:])):
                return True
    return False


def _filled(side, band: int) -> float:
    """The share of a column's bands, ``band`` rows high each, that text with no wide space in it fills."""
    bands = [side[k:k + band].any(0) for k in range(0, len(side) - band + 1, band)]
    full = 0
    for printed in bands:
        start = last = None
        longest = 0
        for left, right in _runs(printed):
            if start is None or left - last > SPACE * len(printed):
                start = left
            last = right
            longest = max(longest, last - start)
        full += longest >= FILLED * len(printed)
    return full / len(bands) if bands else 0.0


def _own_rows(ink, middle: int, top: int, bottom: int) -> tuple[int, int]:
    """The columns' top and bottom without the rows that belong to the page: a heading over both that has a word space in the gap, and
    the rows above and below that stand apart from both, as where the gap runs on between a page's number at one side and its title
    at the other, and past a mark in the page's corner. The lines of two columns seldom leave white across both, and little where
    they do. ``ink`` is of the two columns, laid level and parted at ``middle``."""
    inside = ink[top:bottom]
    lines = [_runs(side.any(1), 3) for side in (inside[:, :middle], inside[:, middle:])]
    line = float(np.median([b - a for side in lines for a, b in side]))
    usual = float(np.median([low[0] - high[1] for side in lines for high, low in zip(side, side[1:])] or [0]))
    loose = max(LOOSE * line, WIDER * usual)
    way = float(np.median([low[1] - high[1] for side in lines for high, low in zip(side, side[1:])] or [0]))
    rows = []
    for a, b in _runs(ink.any(1), 2):
        if rows and min(b - a, rows[-1][1] - rows[-1][0]) < THIN * line and a - rows[-1][1] < LOOSE * line:
            rows[-1] = rows[-1][0], b
        else:
            rows.append((a, b))
    rows = [(a, b) for a, b in rows if b > top and a < bottom and b - a >= THIN * line]  # nor is dirt a row
    top, bottom = _uncrossed(ink, middle, top, bottom, rows)
    bottom = _over_notes(ink, middle, top, bottom)
    rows = [(a, b) for a, b in rows if b > top and a < bottom]
    for foot in (True, False):
        for step in range(MOST_LOOSE):
            if len(rows) <= ROWS // 2:
                break
            (a, b), (c, d) = rows[-2:] if foot else rows[:2]
            high, white = (d - c if foot else b - a) / line, (c - b) / line
            if not (high <= ONE_ROW and white * line >= loose and d - b >= WIDER * way or not step and high <= MARK and white >= FAR):
                break
            cut = (b + c) // 2
            top, bottom = (top, min(bottom, cut)) if foot else (max(top, cut), bottom)
            rows.pop(-1 if foot else 0)
    return top, bottom


def _over_notes(ink, middle: int, top: int, bottom: int) -> int:
    """The columns' foot above the ruling over the page's footnotes, where the gap runs on into them: a word space of a note's first
    line can stand at the gap, and the line belongs to the page all the same where the next one goes across. Beside the ruling the
    other column has ended."""
    height, narrow = len(ink), round(NARROWEST * ink.shape[1] / 2)
    if not ink[bottom:bottom + round(BAND * height), middle - narrow:middle + narrow].any():
        return bottom
    for side, other in ((ink[:, middle:], ink[:, :middle]), (ink[:, :middle], ink[:, middle:])):
        for y in range(bottom - 1, max(top, bottom - round(NOTES * height)), -1):
            if max((b - a for a, b in _runs(side[y])), default=0) >= NOTE_RULE * side.shape[1]:
                near = round(BAND / 2 * height)  # on paper that is not flat the note's other end can stand as high as the ruling
                if other[y - near // 2:y - 1].any(0).mean() > ENDED:
                    break
                return min(range(y - near, min(bottom, y + near)), key=lambda row: (int(ink[row].sum()), abs(row - y)))
    return bottom


def _uncrossed(ink, middle: int, top: int, bottom: int, rows) -> tuple[int, int]:
    """The tallest part of the gap that no row goes across."""
    whites, inner = [], []
    for a, b in rows:
        printed = ink[a:b].any(0)
        before, after = np.flatnonzero(printed[:middle]), np.flatnonzero(printed[middle:])
        whites.append(int(middle - before[-1] + after[0]) if len(before) and len(after) else None)
        inner.append(whites[-1] is not None and min(before[0], len(printed) - middle - 1 - after[-1]) >= CENTRED * len(printed))
    # What leaves less than a gap is no heading but the scan's dark edge or a mark beside the print, and says nothing.
    known = sorted(white for white in whites if white is not None and white >= NARROWEST * ink.shape[1])
    least = max((known[k] for k in range(1, MOST_CROSSING + 1) if len(known) > k + ROWS // 2 and known[k - 1] < CROSSING * known[k]), default=0)
    across = [row for row, white, centred in zip(rows, whites, inner) if centred and white < least]
    ends = [(top, 0)] + across + [(bottom, bottom)]
    return max(((low[1] if low in across else top, high[0]) for low, high in zip(ends, ends[1:])), key=lambda part: part[1] - part[0])


def _slanted(ink, tilt: int):
    """``ink`` with its columns of pixels moved down or up, so that lines on a sheet that leans by ``tilt`` lie level."""
    if not tilt:
        return ink
    height, width = ink.shape
    shift = np.round(np.linspace(-tilt / 2, tilt / 2, width) * width / height).astype(int)
    return ink[np.clip(np.arange(height)[:, None] + shift[None], 0, height - 1), np.arange(width)[None]]


def _level(ink):
    """``ink`` with its lines laid level. That parts it into the most rows. Lines far apart stay parted on a slant too, though, and a
    row of two pieces, such as a page's number and its title, even becomes two: there the white between the lines says it."""
    laid = [_slanted(ink, tilt) for tilt in TILTS]
    rows = [len(_runs(one.any(1), 3)) for one in laid]
    white = [int((~one.any(1)).sum()) for one in laid]
    most = max(range(len(laid)), key=rows.__getitem__)
    whitest = max((k for k in range(len(laid)) if rows[k] >= rows[most] - CLOSE_ROWS), key=white.__getitem__)
    return laid[whitest if white[whitest] >= WHITER * white[most] else most]


def _between_rows(ink, y: int, way: int) -> int:
    """The gap's end ``y``, moved into the emptiest row near it: the line that ends the gap may reach past it with a letter's foot."""
    height, reach = ink.shape[0], round(0.012 * ink.shape[0])
    if y <= 0 or y >= height:
        return y
    near = range(max(0, y - 2), min(height, y + reach)) if way < 0 else range(max(0, y - reach), min(height, y + 2))
    return min(near, key=lambda row: (int(ink[row].sum()), abs(row - y)))


def _above_footer(blocks, columns, height):
    """A folio and an imprint can leave the gutter clear right down to the foot.

    Keep an isolated bottom band together, even if the imprint spans several lines.
    """
    from heocr.pdf.furniture import BAND

    end = 0
    for block in sorted(blocks, key=lambda b: b.bbox[1]):
        y = block.bbox[1]
        if end and (1 - BAND) * height <= y < columns.bottom * height:
            # A note in small type may be set off by just one line of its own height.
            line = block.lines[0].bbox if block.lines else block.bbox
            if y - end > min(TALLEST_LINE * height, line[3] - line[1]):
                return replace(columns, bottom=(end + y) / (2 * height))
        end = max(end, block.bbox[3])
    return columns


def _band(box, columns, width, height):
    """Above, right, left or below. A block straddling the gutter or its ends is ambiguous."""
    x0, y0, x1, y1 = box
    top, bottom = columns.top * height, columns.bottom * height
    if y1 <= top:
        return 0
    if y0 >= bottom:
        return 3
    if y0 < top or y1 > bottom:
        return None
    edges = [(columns.x + columns.lean * (y / height - 0.5)) * width for y in (y0, y1)]
    if x0 >= max(edges):
        return 1
    if x1 <= min(edges):
        return 2
    return None


def _prose(block, table, columns, size, scale):
    """Recover the two runs of text from a plain, unruled table of long sentences.

    Only accept one complete line per cell, on opposite sides of the same
    gutter throughout. Keep the recognised strings, including all combining
    marks. Leave structured cells, checked numbers and uncertain layouts alone.
    """
    if (not table or table.horizontal_rules or table.closed or table.header_rows or table.cell_boxes
            or table.spans or table.rowspans or table.detector_score is not None or block.checks or block.repairs
            or table.leading_form_words or table.duplicates or not block.cells
            or len(block.cells) != len(table.rows) or len(table.rows) < TEXT_LINES):
        return None
    sides = [], []
    paragraphs = set(), set()
    for row, cells in zip(table.rows, block.cells):
        if len(row) != 2 or len(cells) != 2:
            return None
        for index, (pieces, cell) in enumerate(zip(row, cells)):
            if (len(pieces) != 1 or cell.readings or cell.number_boxes or cell.colspan != 1 or cell.rowspan != 1 or set(cell.flags) - {"crnn_cell_read"}
                    or any(c.isdigit() for c in cell.text) or sum(any(c.isalpha() for c in w) for w in cell.text.split()) < 4):
                return None
            paragraphs[index].add(pieces[0].line.paragraph)
            box = pieces[0].bbox
            if _band(box, columns, *size) != index + 1 or box[2] - box[0] < size[0] / 4:
                return None
            sides[index].append(Line(cell.text, [v / scale for v in box]))
    # The layout engine must independently have grouped each column into a
    # paragraph. Matching long cells alone could be a list of names and posts.
    if any(len(group) != 1 or ("0", "0") in group for group in paragraphs) or paragraphs[0] == paragraphs[1]:
        return None
    blocks = []
    for lines in sides:
        box = [op(line.bbox[k] for line in lines) for k, op in enumerate((min, min, max, max))]
        blocks.append(Block("text", "\n".join(line.text for line in lines), lines=lines, bbox=box, page=block.page,
                            direction="rtl", source=block.source, tool=block.tool, ocr=block.ocr and block.ocr.copy(),
                            flags=[f for f in block.flags if f not in ("unruled_table", "ocr_row_major_table")]))
    return blocks


def order(blocks, first, image, scale, rows) -> bool:
    """Stably partition whole blocks. Do nothing unless both columns can be placed in full."""
    current = blocks[first:]
    if not current or any(not b.bbox for b in current):
        return False
    columns = find(image)
    if columns is None or min(columns.text) < TEXT_LINES:
        return False
    width, height = image.width / scale, image.height / scale
    columns = _above_footer(current, columns, height)
    groups = [[], [], [], []]
    for block in current:
        # A letter may project past the gap's end. All line centres must agree,
        # and a table must fit in its entirety.
        if block.kind == "text" and block.lines:
            bands = {_band((x0, (y0 + y1) / 2, x1, (y0 + y1) / 2), columns, width, height)
                     for x0, y0, x1, y1 in (line.bbox for line in block.lines)}
            side = bands.pop() if len(bands) == 1 else None
        else:
            side = _band(block.bbox, columns, width, height)
        if side is not None:
            groups[side].append(block)
            continue
        parts = block.kind == "table" and _prose(block, rows.get(id(block)), columns, image.size, scale)
        if not parts:
            return False
        groups[1].append(parts[0])
        groups[2].append(parts[1])
    if not all(any(b.kind == "text" for b in group) for group in groups[1:3]):
        return False
    if all(any(b.kind == "table" for b in group) for group in groups[1:3]):
        return False  # in particular, two numbered lists beside one another
    ordered = [block for group in groups for block in group]
    if len(current) == len(ordered) and all(a is b for a, b in zip(current, ordered)):
        return False
    blocks[first:] = ordered
    return True
