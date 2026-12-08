"""Short entries that stand beside the items of a wider column, in the reading order.

A regulation has a short heading in the margin beside each section. A price list has the amount, and who pays it, beside the first
line of a label that goes on over several lines. Tesseract reads the narrow column in one go, before or after the wide one, or reads
straight across both, so that the amount comes into the middle of its label. Here each entry goes with the item whose first line it
is level with: before the item where it stands on the side reading begins, after it on the other side.
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, replace
from statistics import median

GAP = 0.8  # line heights: the two columns stand at least this far apart, on every line
LEVEL = 0.45  # line heights: an entry's first line and the item's are at most this far apart
NEXT_ITEM = 1.15  # of the distance between two lines of one item: a larger one begins an item
ENTRIES = 3  # at least this many entries ...
ON_ITEMS = 0.8  # ... and this share of them are level with the first line of an item
WRAPPED = 2  # items of two lines or more with an entry beside them: else it is a table of plain rows, or a form
WORDED = 0.5  # on the side where reading begins, more than this share of the entries have a word: numbers there belong to the line beside them
NARROW = 0.6  # of the wide column's line width
LIGHT = 0.5  # of the wide column's letters
SPARSE = 0.6  # of the wide column's rows: more, and it is a second column of text
HEADINGS = 2  # entries are enough when they are headings: words, on the side where reading begins or without a figure, ...
HEADING_ROWS = 8  # ... beside this many rows
ONE_HEADING_ROWS = 12  # beside this many one is enough, when a numbered section begins there
MAIN_ROWS = 5
HOLE = 2.5  # line heights: a wide column is one column, with a space this wide in hardly any of its lines ...
SOLID = 0.85  # ... that is, in none of this share
PHRASE = 3  # words: a piece of a line this long is running text ...
TWO_COLUMNS = 0.25  # ... and where this share of them stands beside the others, there are two columns
MOST_STARTS = 0.75  # of the wide column's rows begin an item, at most: else every place is level with one
_SECTION = re.compile(r'[.]?[0-9]{1,3}[.]?$')
_LABEL = re.compile(r'["״”]?(?:\(?[0-9]{1,3}(?:\.[0-9]{1,2})*[.)]|\([א-ת]{1,2}[0-9]?\))')


@dataclass
class _Row:
    """What stands on one line of one column: the words of each Tesseract line there."""

    parts: list  # (index of the line, its words)
    x0: float
    x1: float
    top: float
    bottom: float

    @property
    def middle(self) -> float:
        return (self.top + self.bottom) / 2


def _rows(parts, height: float) -> list[_Row]:
    """(line index, words) of one column as rows, top down."""
    rows: list[_Row] = []
    boxed = [(index, words, [f(w.bbox[k] for w in words) for k, f in ((0, min), (1, min), (2, max), (3, max))]) for index, words in parts]
    for index, words, (x0, y0, x1, y1) in sorted(boxed, key=lambda p: p[2][1] + p[2][3]):
        if rows and abs((y0 + y1) / 2 - rows[-1].middle) <= LEVEL * height:
            row = rows[-1]
            row.parts.append((index, words))
            row.x0, row.x1, row.top, row.bottom = min(row.x0, x0), max(row.x1, x1), min(row.top, y0), max(row.bottom, y1)
        else:
            rows.append(_Row([(index, words)], x0, x1, y0, y1))
    return rows


def _letters(rows: list[_Row]) -> int:
    return sum(len(w.text) for row in rows for _, words in row.parts for w in words)


def _ink(row: _Row) -> float:
    return sum(w.bbox[2] - w.bbox[0] for _, words in row.parts for w in words)


def _hole(row: _Row) -> float:
    """The widest space between two words of the row."""
    words = sorted((w.bbox for _, ws in row.parts for w in ws), key=lambda b: b[0])
    reach, widest = words[0][2], 0.0
    for box in words[1:]:
        widest, reach = max(widest, box[0] - reach), max(reach, box[2])
    return widest


def _first(row: _Row, rtl: bool) -> str:
    """The word the row begins with."""
    return max(row.parts, key=lambda p: max(w.bbox[2] for w in p[1]) if rtl else -min(w.bbox[0] for w in p[1]))[1][0].text


def _two_columns(rows: list[_Row]) -> bool:
    """Whether the column is two columns of running text close together: its long pieces stand on two sides of one place, whether their
    lines are level with each other or not."""
    long = sorted((min(w.bbox[0] for w in words), max(w.bbox[2] for w in words), row.middle) for row in rows for _, words in row.parts if len(words) >= PHRASE)
    for cut in range(2, len(long) - 1):
        left, right = long[:cut], long[cut:]
        if max(x1 for _, x1, _ in left) <= right[0][0] and min(len(left), len(right)) >= TWO_COLUMNS * len(long):
            (a, b), (c, d) = ((min(y for _, _, y in side), max(y for _, _, y in side)) for side in (left, right))
            if min(b, d) - max(a, c) >= min(b - a, d - c) / 2:  # beside each other, and not one below the other
                return True
    return False


def _starts(rows: list[_Row], rtl: bool) -> list[bool]:
    """For each row of the wide column, whether an item begins there."""
    steps = sorted(b.middle - a.middle for a, b in zip(rows, rows[1:]))
    pitch = steps[len(steps) // 4]
    out = [True]
    for above, row in zip(rows, rows[1:]):
        out.append(row.middle - above.middle > NEXT_ITEM * pitch or bool(_LABEL.match(_first(row, rtl))))
    return out


def _level(row: _Row, other: _Row, height: float) -> bool:
    """Whether two rows are on one line, by their middles or, as for a margin in smaller type, by their tops."""
    return min(abs(row.middle - other.middle), abs(row.top - other.top)) <= LEVEL * height


def _page_number(rows: list[_Row], at: int, main: list[_Row]) -> bool:
    """Whether an entry is the page's number: figures alone, level with the first or the last line of the page."""
    return at in (0, len(main) - 1) and not any(ch.isalpha() for row in rows for _, words in row.parts for w in words for ch in w.text)


def _has_word(rows: list[_Row]) -> bool:
    """Whether an entry has a word of three letters or more: "4.1" and "ב." are the numbers of sections."""
    return any(sum(ch.isalpha() for ch in w.text) >= 3 for row in rows for _, words in row.parts for w in words)


def _entries(side: list[_Row], main: list[_Row], starts: list[bool], height: float) -> list[tuple[list[_Row], int, bool]]:
    """The narrow column as entries: their rows, the row of the wide column they belong to, and whether an item begins there, level
    with them."""
    out: list[tuple[list[_Row], int, bool]] = []
    for row in side:
        at = min(range(len(main)), key=lambda k: abs(main[k].middle - row.middle))
        level = _level(row, main[at], height)
        if out and not (level and starts[at]) and row.top - out[-1][0][-1].bottom <= height:
            out[-1][0].append(row)
            continue
        if not level:
            at = max((k for k in range(len(main)) if main[k].top <= row.middle), default=0)
        out.append(([row], at, level and starts[at]))
    return out


def _column(lines, x: float, low: float, high: float, height: float, rtl: bool):
    """Between the heights ``low`` and ``high``: the wide column, its item starts, the entries, and whether these come before their items."""
    sides: tuple[list, list] = ([], [])  # right, left
    for index, line in enumerate(lines):
        if low < (line.bbox[1] + line.bbox[3]) / 2 < high:
            for side, words in zip(sides, ([w for w in line.words if w.bbox[0] + w.bbox[2] > 2 * x], [w for w in line.words if w.bbox[0] + w.bbox[2] <= 2 * x])):
                if words:
                    side.append((index, words))
    right, left = (_rows(side, height) for side in sides)
    main, side, on_right = (left, right, True) if _letters(left) > _letters(right) else (right, left, False)
    if len(main) < MAIN_ROWS or not side or _letters(side) > LIGHT * _letters(main) or len(side) > SPARSE * len(main):
        return None
    if median(_ink(row) for row in side) > NARROW * median(_ink(row) for row in main):
        return None
    if sum(_hole(row) < HOLE * height for row in main) < SOLID * len(main):
        return None
    if _two_columns(main):
        return None
    starts = _starts(main, rtl)
    if sum(starts) > MOST_STARTS * len(main):
        return None
    entries = _entries(side, main, starts, height)
    counted = [entry for entry in entries if not _page_number(entry[0], entry[1], main)]
    if on_right == rtl and sum(_has_word(rows) for rows, _, _ in counted) <= WORDED * len(counted):
        return None
    good = [at for _, at, on_item in counted if on_item]
    if not good or len(good) < ON_ITEMS * len(counted):
        return None
    near = on_right == rtl
    headings = near or not any(ch.isdigit() for rows, _, _ in counted for row in rows for _, words in row.parts for w in words for ch in w.text)
    if len(good) < (HEADINGS if headings and len(main) >= HEADING_ROWS else ENTRIES) and not (
            near and len(main) >= ONE_HEADING_ROWS and all(_SECTION.match(_first(main[at], rtl)) for at in good)):
        return None
    if not near and sum(at + 1 < len(main) and not starts[at + 1] for at in set(good)) < WRAPPED:
        return None
    return len(good), _letters(side), main, starts, entries, on_right == rtl


def _best(lines, height: float, rtl: bool):
    """The place between two columns with the most entries beside items: (what ``_column`` gives, low, high)."""
    half = GAP * height / 2
    boxes = []
    for line in lines:  # the stretches of a line without a gap
        words = sorted(line.words, key=lambda w: w.bbox[0])
        runs = [[words[0].bbox[0], words[0].bbox[2]]]
        for w in words[1:]:
            if w.bbox[0] - runs[-1][1] >= 2 * half:
                runs.append([w.bbox[0], w.bbox[2]])
            else:
                runs[-1][1] = max(runs[-1][1], w.bbox[2])
        boxes.append(((line.bbox[1] + line.bbox[3]) / 2, runs))
    best = None
    for x in sorted({round(run[k] + sign * half) for _, runs in boxes for run in runs for k, sign in ((0, -1), (1, 1))}):
        crossing = sorted(y for y, runs in boxes if any(a < x - half + 1 and b > x + half - 1 for a, b in runs)
                          or any(a < x + half - 1 and b > x - half + 1 for a, b in runs))
        cuts = [float("-inf"), *crossing, float("inf")]
        for low, high in zip(cuts, cuts[1:]):
            if sum(low < y < high for y, _ in boxes) < MAIN_ROWS:
                continue
            found = _column(lines, x, low, high, height, rtl)
            if found is not None and (best is None or found[:2] > best[0][:2]):
                best = found, low, high
    return best


def _pieces(line, kept: list[list]) -> list:
    """The line cut into these groups of its words. What was noted about a number goes with the piece that holds it."""
    out = []
    for k, words in enumerate(kept):
        chosen = {id(w) for w in words}
        places = [i for i, w in enumerate(line.words) if id(w) in chosen]
        ws = [line.words[i] for i in places]
        text = " ".join(w.text for w in ws)
        out.append(replace(line, text=text, words=ws, confidences=[w.confidence for w in ws],
                           bbox=[min(w.bbox[0] for w in ws), min(w.bbox[1] for w in ws), max(w.bbox[2] for w in ws), max(w.bbox[3] for w in ws)],
                           number_readings=[], numbers_replaced=0, latin_runs_reread=line.latin_runs_reread if not k else 0,
                           marks_turned=line.marks_turned if not k else Counter(), marks_unsure=line.marks_unsure if not k else 0))
    for reading in line.number_readings:
        own = set(str(reading.get("second", "")).split()) | set(str(reading.get("first", "")).split())
        piece = next((p for p in out if own & set(p.text.split())), out[0])
        piece.number_readings.append(reading)
        piece.numbers_replaced = min(line.numbers_replaced, piece.numbers_replaced + 1)
    return out


def in_items(lines, rtl: bool = True, depth: int = 0, *, keep_splits: bool = False):
    """The lines with each short entry beside its item, or None when the page has no such columns or is in that order already."""
    plain = [line for line in lines if line.words and line.text == " ".join(w.text for w in line.words)]
    if len(plain) != len(lines) or len(lines) < MAIN_ROWS + 1 or depth > 5:
        return None
    height = median(line.bbox[3] - line.bbox[1] for line in lines)
    best = _best(lines, height, rtl) if height > 0 else None
    if best is None:
        return None
    (_, _, main, starts, entries, before), low, high = best

    def row_parts(rows, name):
        return [(index, words, name) for row in rows
                for index, words in sorted(row.parts, key=lambda p: max(w.bbox[2] for w in p[1]), reverse=rtl)]

    begins = [k for k, start in enumerate(starts) if start]
    order = []
    for n, (a, b) in enumerate(zip(begins, [*begins[1:], len(main)])):
        beside = [part for e, (rows, at, _) in enumerate(entries) if a <= at < b for part in row_parts(rows, f"beside{depth}.{n}.{e}")]
        item = row_parts(main[a:b], f"item{depth}.{n}")
        order += beside + item if before else item + beside
    held: dict[int, list] = {}
    for index, words, _ in order:
        held.setdefault(index, []).append(words)
    made = {index: iter([lines[index]] if len(groups) == 1 else _pieces(lines[index], groups)) for index, groups in held.items()}
    middle = [replace(next(made[index]), paragraph=(name, "0")) for index, _, name in order]
    above = [line for line in lines if (line.bbox[1] + line.bbox[3]) / 2 <= low]
    below = [line for line in lines if (line.bbox[1] + line.bbox[3]) / 2 >= high]
    out = [*(in_items(above, rtl, depth + 1, keep_splits=keep_splits) or above), *middle,
           *(in_items(below, rtl, depth + 1, keep_splits=keep_splits) or below)]
    if keep_splits and len(out) > len(lines):
        return out
    if [id(w) for line in out for w in line.words] == [id(w) for line in lines for w in line.words]:
        return None
    return out
