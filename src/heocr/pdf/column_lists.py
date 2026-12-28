"""Small lists inside a column of text, on scanned pages whose false table was dropped (``heocr.pdf.across_columns``).

Notices in two columns often hold a short list: a kind and a number on each line, two or four cells side by side. The
finder that boxed both columns as one table saw such a list, but took the text around it too. Here each text column is
looked at alone: lines that follow each other and leave the same white strip free are the rows of a list.

The page is read and put in order without the lists. Only then do a list's lines become a table, where they stand and
with the words they have, so nothing is read or ordered otherwise because of a list.
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import replace
from statistics import median

from heocr.contract import Cell
from heocr.pdf.ocrrows import Piece, TableRows

MIDDLE = (0.35, 0.65)  # the gap between the two text columns is looked for in this part of the page's width ...
CROSSING = 0.03  # ... and at most this share of the words may cross it
MIN_ROWS = 3
# The rest is in heights of a word.
SAME_ROW = 0.45  # words of one printed line have their middles this close
WIDE = 1.0  # a strip between two cells is wider than this ...
SHARED = 0.6  # ... and what of it is free in all rows is wider than this
NARROW = 0.45  # a long cell may leave less, if its row stands like the others (``_in_line``)
EDGE = 0.4  # cells that begin at one place differ by less
LAST_ROWS = 2  # a list of several columns ends in at most this many rows that fill only the first ones
NEXT_ROW = 3.4  # the next row's middle is nearer than this
MARK_WIDTH = 1.3  # a first column narrower than this holds marks, not cells
PITCH = 1.6  # a row stands at most this many times the usual distance from the one before it ...
CLOSE_PITCH = 1.25  # ... and at most this many times, where only its place speaks for it
APART = 0.25  # at most this share of the rows may miss a further strip, if a gap of their own parts the same words
EVEN = 1.5  # the strip is this many times wider than the spaces between words, or the lines are justified text
STRETCHED = 2.2  # the spaces of a line of text drawn out to the column's width are narrower than this
OWN = 0.8  # a row's own gap, where a long cell covers the common one, is at least this wide (and ``EVEN``)
FILLED = 0.6  # a column is one when at least this share of the rows has words in it
ALONE = 2.2  # ... or it is filled in a few only, with this much white at both sides of its words in each of them
MARKED = 0.6  # a list whose lines are numbered or lettered, at least this share of them, is no table
FLUSH, TEXT_GAP = 0.6, 2.5  # rows that all end this near the column's edge, with gaps mostly narrower than this, are running text
BETWEEN = 5  # rows with words in one cell only that may stand between two rows of a list: a cell's further lines, or a value not read
MOST_WHOLE = 4, 0.4  # ... in a list with this many rows, and this share of its rows, that have words at both sides
ALIGNED = 0.6  # of a row's gaps have one of the row before over them: cells, not words with wide spaces between them
WHOLE = 0.8  # the parts of a line that was cut in two hold at least this share of its letters and digits
JOINS = "/,-"  # a number goes on after these: no cell ends there
_LETTER = re.compile(r"[^\w]*(?:[א-ת]{1,2}|[a-z])[^\w]*|[^\w]+")
_ITEM_START = re.compile(r"\W?\d{1,2}\W?(?:\s|$)")
NUMBERED = 0.4  # of a column's lines start with an item's number, at least: it is a numbered list
_NUMBER = re.compile(r"[^\w]*(\d{1,3})[^\w]*")
_DOTTED = re.compile(r"[(\[]?\w{1,2}[.)\]]+|[.)\]]+\w{1,2}[(\[]?")
_LEADERS = re.compile(r"[.…·]{4,}")


def _middle(word) -> float:
    return (word.bbox[1] + word.bbox[3]) / 2


def _center(word) -> float:
    return (word.bbox[0] + word.bbox[2]) / 2


class _Row:
    """One printed line of a text column: its words from left to right, and the white between them."""

    def __init__(self, words):
        self.words = sorted(words, key=lambda word: word.bbox[0])
        self.y = median(map(_middle, words))
        self.left, self.right = self.words[0].bbox[0], max(word.bbox[2] for word in words)
        self.leaders = bool(_LEADERS.search("".join(word.text for word in self.words)))
        self.gaps, reach = [], self.words[0].bbox[2]
        for word in self.words[1:]:
            if word.bbox[0] > reach:
                self.gaps.append((reach, word.bbox[0]))
            reach = max(reach, word.bbox[2])

    def crossed(self, x: float) -> bool:
        return any(word.bbox[0] < x < word.bbox[2] for word in self.words)

    def ends(self, x: float) -> tuple[float, float] | None:
        """Where the text left of ``x`` and the whole row begin (their right edges)."""
        beyond = [word.bbox[2] for word in self.words if _center(word) < x]
        return (max(beyond), self.right) if beyond else None


def _rows(words, height: float) -> list[_Row]:
    rows: list[list] = []
    for word in sorted(words, key=_middle):
        if rows and abs(_middle(word) - median(map(_middle, rows[-1]))) < SAME_ROW * height:
            rows[-1].append(word)
        else:
            rows.append([word])
    return [_Row(row) for row in rows]


def _width(strip) -> float:
    return strip[1] - strip[0]


def _shared(strip, row: _Row, least: float, height: float):
    """What the row leaves free of the strip, by a gap wider than ``least``; None when that is too little."""
    parts = [(max(strip[0], a), min(strip[1], b)) for a, b in row.gaps if b - a > least * height]
    best = max(parts, key=_width, default=None)
    return best if best is not None and _width(best) > min(SHARED, least) * height else None


def _pitch(run) -> float:
    return median(b.y - a.y for a, b in zip(run, run[1:]))


def _in_line(run, row: _Row, strip, height: float, before=None) -> bool:
    """Whether a row with a narrow gap goes with the run: it stands as near, and its cells begin where theirs do."""
    x, before = sum(strip) / 2, before or run
    ends, others = row.ends(x), [e for r in run if (e := r.ends(x)) is not None]
    return (ends is not None and bool(others) and row.y - before[-1].y < CLOSE_PITCH * _pitch(before)
            and all(abs(ends[i] - median(e[i] for e in others)) < EDGE * height for i in (0, 1)))


def _run(rows, start: int, height: float, wrapped: bool = False):
    """The rows from ``start`` on that leave one strip free: the row after them, the strip, and those of the rows that have words at
    both its sides. ``wrapped``: rows with words at one side only may stand between them."""
    strip, end, full = max(rows[start].gaps, key=_width), start + 1, [rows[start]]
    last = end
    while end < len(rows):
        run, row = rows[start:end], rows[end]
        if row.leaders or row.y - run[-1].y >= NEXT_ROW * height or len(run) >= 3 and row.y - run[-1].y >= PITCH * _pitch(run):
            break
        narrower = _shared(strip, row, WIDE, height)
        if narrower is None and len(full) >= 2:
            narrower = _shared(strip, row, NARROW, height)
            narrower = narrower if narrower and _in_line(full, row, narrower, height, run) else None
        if narrower is not None and wrapped and _stretched(row, full[-1], narrower, height):
            break
        if narrower is not None:
            strip, end = narrower, end + 1
            last = end
            full.append(row)
        elif wrapped and end - last < BETWEEN and _one_side(row, strip):
            end += 1
        else:
            break
    if wrapped and last - start > len(full) and (len(full) < MOST_WHOLE[0] or len(full) < MOST_WHOLE[1] * (last - start)):
        # Text with a word beside some of its lines, such as a law's notes in the margin: only rows that follow each other count.
        last, strip, full = _run(rows, start, height)
    if wrapped:  # the last row's further lines: they do not begin where a new line of text would
        first = median(row.right for row in full)
        while last < end and rows[last].right < first - EDGE * height and not rows[last].leaders:
            last += 1
    return last, strip, full


def _stretched(row: _Row, before: _Row, strip, height: float) -> bool:
    """Whether the row is a line of text with wide spaces between its words, of which one happens to lie on the strip."""
    if sum(_shared(gap, row, NARROW, height) is not None for gap in before.gaps) >= ALIGNED * len(row.gaps):
        return False
    here = max((_width(gap) for gap in row.gaps if gap[0] < strip[1] and gap[1] > strip[0]), default=0)
    others = [_width(gap) for gap in row.gaps if not (gap[0] < strip[1] and gap[1] > strip[0])]
    lettered = sum(any(ch.isalpha() for ch in word.text) for word in row.words)
    return (len(others) >= 3 and 2 * lettered > len(row.words) and median(others) < STRETCHED * height
            and here < EVEN * median(others))


def _one_side(row: _Row, strip) -> bool:
    """Whether all of the row's words stand at one side of the strip."""
    x = sum(strip) / 2
    return row.left > x or row.right < x


def _further_strips(run, strip, height: float, sparse: bool = False) -> list[tuple[float, float]]:
    """The other strips all rows leave free, for lists of more than two columns. ``sparse``: a column may be empty in most rows,
    and a row with no words beyond a strip says nothing about it."""
    found = []
    # A heading may leave no white where the rows under it do: the row with the most wide gaps is asked too.
    fullest = max(run, key=lambda row: sum(_width(gap) > WIDE * height for gap in row.gaps))
    for start, gap in [(row, gap) for row in dict.fromkeys((run[0], fullest)) for gap in row.gaps]:
        if _width(gap) <= NARROW * height or gap[0] < strip[1] and gap[1] > strip[0]:
            continue
        common, others = gap, []
        for row in run:
            if row is start:
                continue
            if narrower := _shared(common, row, NARROW, height):
                common = narrower
            elif not (sparse and _one_side(row, common)):
                others.append(row)  # a word's box may reach too far
        if len(others) > APART * len(run) or any(common[0] < f[1] and common[1] > f[0] for f in found):
            continue
        x = sum(common) / 2
        asked = [row for row in run if not (sparse and _one_side(row, common))]
        parting = [_parting(row, x) for row in asked]
        missing = [row for row, width in zip(asked, parting) if width <= NARROW * height]
        covered = [row for row, width in zip(asked, parting) if row.crossed(x)
                   and (width <= NARROW * height or _parted_elsewhere(row, x, [strip, *found]))]
        if (len(missing) > APART * len(run) or median(parting) <= WIDE * height
                or not all(_own_gap(row, x, row.left - 1, height) for row in covered)):
            continue
        # A space inside one cell is no strip, though the other rows are white there: no column is empty in most rows.
        cuts = sorted(sum(s) / 2 for s in [strip, *found, common])
        columns = list(zip([0, *cuts], [*cuts, float("inf")]))
        filled = [sum(any(a < _center(word) < b for word in row.words) for row in run) for a, b in columns]
        if all(count >= FILLED * len(run) or sparse and _stands_alone(run, *column, height) for count, column in zip(filled, columns)):
            found.append(common)
    return found


def _stands_alone(run, left: float, right: float, height: float) -> bool:
    """Whether the few words between two strips are values of a column that most rows leave empty: at least two rows have some, and
    much white stands at both their sides."""
    count = 0
    for row in run:
        inside = [word for word in row.words if left < _center(word) < right]
        if not inside:
            continue
        before = [word.bbox[2] for word in row.words if _center(word) < left]
        after = [word.bbox[0] for word in row.words if _center(word) > right]
        if (not before or not after or min(word.bbox[0] for word in inside) - max(before) < ALONE * height
                or min(after) - max(word.bbox[2] for word in inside) < ALONE * height):
            return False
        count += 1
    return count >= 2


def _parted_elsewhere(row: _Row, x: float, strips) -> bool:
    """Whether the gap between the row's words left and right of ``x`` is that of another strip."""
    left = max(word.bbox[2] for word in row.words if _center(word) < x)
    right = min(word.bbox[0] for word in row.words if _center(word) >= x)
    return any(left < strip[1] and right > strip[0] for strip in strips)


def _own_gap(row: _Row, cut: float, end: float, height: float):
    """The gap a row has of its own between ``end`` and ``cut``, where a long cell reaches over the common one: wider than
    its other spaces, with a word beyond it. (With none, it is only the white after a short cell.)"""
    gaps = [gap for gap in row.gaps if sum(gap) / 2 < cut and any(end < _center(word) < gap[1] for word in row.words)]
    widest = max(gaps, key=_width, default=None)
    spaces = [_width(gap) for gap in row.gaps if gap != widest and _width(gap) <= WIDE * height]
    if widest is None or _width(widest) < OWN * height or spaces and _width(widest) < EVEN * median(spaces):
        return None
    return widest


def _parting(row: _Row, x: float) -> float:
    """How wide the row's own gap is between its words left and right of ``x``; 0 when there is none."""
    left = [word.bbox[2] for word in row.words if _center(word) < x]
    right = [word.bbox[0] for word in row.words if _center(word) >= x]
    return max(0.0, min(right) - max(left)) if left and right else 0.0


def _last_row(run, row: _Row, strips, height: float) -> bool:
    """Whether ``row`` goes on with a list of several columns and fills only the first ones."""
    strip, *others = strips
    if (not others or row.leaders or row.y - run[-1].y >= CLOSE_PITCH * _pitch(run) or row.left < sum(strip) / 2
            or abs(row.right - median(r.right for r in run)) >= EDGE * height):
        return False
    first = [other for other in others if other[0] > strip[1]]
    if any(_shared(other, row, NARROW, height) for other in first) and not any(row.crossed(sum(s) / 2) for s in first):
        return True
    return any(_own_gap(row, sum(other) / 2, row.left - 1, height) for other in first)


def _marks(cells, height: float) -> bool:
    """Whether a list's first column only numbers or letters its lines."""
    texts = ["".join(word.text for word in cell) for cell in cells]
    numbers = [int(match[1]) if (match := _NUMBER.fullmatch(text)) else None for text in texts]
    following = sum(a is not None and b == a + 1 for a, b in zip(numbers, numbers[1:]))
    counted = following and 2 * following >= len(texts) - 1
    marked = sum(bool(_LETTER.fullmatch(text) or _DOTTED.fullmatch(text) or counted and number is not None)
                 for text, number in zip(texts, numbers))
    widths = [max(word.bbox[2] for word in cell) - min(word.bbox[0] for word in cell) for cell in cells]
    return marked >= MARKED * len(texts) or median(widths) <= MARK_WIDTH * height


def numbered_list(blocks) -> bool:
    """Whether a column that was read by itself is a list of numbered items: many of its lines, or rows, start with a number."""
    lines = [line.text for block in blocks for line in block.lines or ()]
    lines += ["".join(cell.text for cell in row[:1]) for block in blocks if block.kind == "table" for row in block.cells or ()]
    return len(lines) >= MIN_ROWS and sum(_ITEM_START.match(text) is not None for text in lines) >= NUMBERED * len(lines)


def numbered_items(table: TableRows) -> bool:
    """Whether a table's two columns are the numbers of a list's items, counted up one by one, and their text."""
    if any(len(row) != 2 for row in table.rows):
        return False
    for side in (0, 1):
        found = [_NUMBER.fullmatch("".join(piece.text for piece in row[side])) for row in table.rows]
        if all(found) and all(int(b[1]) == int(a[1]) + 1 for a, b in zip(found, found[1:])):
            return True
    return False


def _justified(run, strips) -> bool:
    """Whether the strip is no wider than the spaces between the words of a cell: lines of justified text."""
    def on(gap, strip):
        return gap[0] < strip[1] and gap[1] > strip[0]

    spaces = [_width(gap) for row in run for gap in row.gaps if not any(on(gap, strip) for strip in strips)]
    return (len(spaces) >= 2 * len(run)
            and median(_width(gap) for row in run for gap in row.gaps if on(gap, strips[0])) < EVEN * median(spaces))


def _cuts(row: _Row, cuts, height: float) -> list[float]:
    """Where the row's cells part, from left to right. A long cell that runs on into the next column leaves only a space
    at the common place; the row's own wide gap, further on, is then the cut."""
    own = []
    for cut, end in zip(cuts, [row.left - 1, *cuts]):
        width = _parting(row, cut)
        further = _own_gap(row, cut, end, height) if width <= WIDE * height else None
        own.append(sum(further) / 2 if further and _width(further) >= EVEN * width else cut)
    return own


def _table(run, strips, height: float, owner, full=None) -> TableRows | None:
    cuts = sorted(sum(strip) / 2 for strip in strips)
    grid = [[[word for word in row.words if sum(cut < _center(word) for cut in own) == c]
             for c in reversed(range(len(cuts) + 1))] for row in run for own in [_cuts(row, cuts, height)]]
    if _marks([row[0] for row in grid if row[0]], height) or _justified(full or run, strips):
        return None
    rows, lines = [], {}
    for row in grid:
        cells = []
        for cell in row:
            pieces: dict[int, Piece] = {}
            held = {id(word) for word in cell}
            for word in cell:
                line = owner[id(word)]
                lines[id(line)] = line
                pieces.setdefault(id(line), Piece(line, [w for w in line.words if id(w) in held]))
            cells.append(sorted(pieces.values(), key=lambda piece: -piece.bbox[2]))
        rows.append(cells)
    return TableRows(rows, list(lines.values()))


def _lists(words, owner, wrapped: bool = False) -> list[TableRows]:
    if not words:
        return []
    height = median(word.bbox[3] - word.bbox[1] for word in words)
    rows, found, at = _rows(words, height), [], 0
    while at < len(rows):
        if rows[at].leaders or not any(_width(gap) > WIDE * height for gap in rows[at].gaps):
            at += 1
            continue
        end, strip, full = _run(rows, at, height, wrapped)
        table = None
        if len(full) >= MIN_ROWS:
            run = rows[at:end]
            strips = [strip, *_further_strips(full, strip, height, wrapped)]
            for _ in range(LAST_ROWS):
                if end < len(rows) and _last_row(run, rows[end], strips, height):
                    run, end = rows[at:end + 1], end + 1
            table = _table(run, strips, height, owner, full if wrapped else None)
        if table is not None:
            found.append(table)
        at = end if table is not None else at + 1
    return found


def _running_text(table: TableRows, words) -> bool:
    """Whether the rows of ``table`` are lines of running text whose spaces happen to stand under each other: each goes on to
    the left edge of the column, where a list's rows end wherever their last cell does."""
    height = median(word.bbox[3] - word.bbox[1] for word in words)
    ends = sorted(row.left for row in _rows(words, height))
    edge, gaps = ends[len(ends) // 5], []
    for row in table.rows:
        cells = [(min(p.bbox[0] for p in cell), max(p.bbox[2] for p in cell)) for cell in row if cell]
        if len(cells) == 1:
            continue  # a paragraph's last line, or a cell's further one, says nothing
        if not cells or min(left for left, _ in cells) - edge > FLUSH * height:
            return False
        gaps.append(max((a[0] - b[1] for a, b in zip(cells, cells[1:])), default=0))
    return bool(gaps) and median(gaps) < TEXT_GAP * height


def lists_in_columns(lines, width: float, one_column: bool = False) -> list[TableRows]:
    """The lists in each of the two text columns of a page read from right to left. ``width`` is the page's, in pixels.
    ``one_column``: the page holds one of its columns only, which may be all running text, and what stands above or below both
    columns: a list there is as wide as the page, and is not cut in its middle."""
    owner = {id(word): line for line in lines for word in line.words if word.text.strip()}
    words = [word for line in lines for word in line.words if id(word) in owner]
    if not words:
        return []
    if one_column:
        found = [table for table in _lists(words, owner, wrapped=True) if not _running_text(table, words)]
        return _with_whole_lines(found)
    places = [width * (MIDDLE[0] + (MIDDLE[1] - MIDDLE[0]) * k / 60) for k in range(61)]
    crossing = [sum(word.bbox[0] < x < word.bbox[2] for word in words) for x in places]
    if min(crossing) > CROSSING * len(words):
        return []
    gap = median(x for x, count in zip(places, crossing) if count == min(crossing))
    found = [table for right in (True, False) for table in _lists([word for word in words if (_center(word) > gap) == right], owner)]
    return _with_whole_lines(found)


def _with_whole_lines(found) -> list[TableRows]:
    """Without the lists of which a line goes on outside: it would lose the rest of its words."""
    held = [{id(word) for row in table.rows for cell in row for piece in cell for word in piece.words} for table in found]
    return [table for table, ids in zip(found, held)
            if all(id(word) in ids for line in table.lines for word in line.words if word.text.strip())]


def _holds(box, other) -> bool:
    x, y = (other[0] + other[2]) / 2, (other[1] + other[3]) / 2
    return box[0] <= x <= box[2] and box[1] <= y <= box[3]


def _part(block, lines, first: bool):
    """The block with only these of its lines. Second readings of numbers go with the line they are of."""
    boxes = [line.bbox for line in lines]
    checks = dict(block.checks or {})
    if readings := checks.pop("number_readings", None):
        readings = [r for r in readings if (any(_holds(box, r["bbox"]) for box in boxes) if r.get("bbox") else first)]
        checks |= {"number_readings": readings} if readings else {}
    return replace(block, lines=lines, text="\n".join(line.text for line in lines), checks=checks or None,
                   bbox=[edge(box[i] for box in boxes) for i, edge in enumerate((min, min, max, max))],
                   flags=list(block.flags), repairs=list(block.repairs) if first else [])


def _letters(text: str) -> str:
    return "".join(ch for ch in text if ch.isalnum())


def _distance(a: str, b: str) -> int:
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        last, row[0] = row[0], i
        for j, y in enumerate(b, 1):
            last, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, last + (x != y))
    return row[-1]


def _shares(text: str, pieces: list[str]) -> list[str]:
    """The words of a line that runs through several cells, for each cell: cut where the parts hold the letters and digits
    of ``pieces``, what Tesseract read in them. The two may give a number's parts in another order ("400/ 7", "7/400"), so
    that order only decides between equals. The line's own words are kept, whatever they are."""
    words = text.split()
    best = {0: ((0, 0), [])}  # words given out -> (how far off, where the cells end)
    for piece in map(_letters, pieces):
        held, reached = Counter(piece), {}
        for start, ((off, distance), ends) in best.items():
            for end in range(start, len(words) + 1):
                part = _letters("".join(words[start:end]))
                mine = Counter(part)
                cost = (off + ((mine - held) + (held - mine)).total() + (0 < end < len(words) and words[end - 1][-1] in JOINS),
                        distance + _distance(part, piece))
                if end not in reached or cost < reached[end][0]:
                    reached[end] = cost, [*ends, end]
        best = reached
    ends = best[len(words)][1]
    return [" ".join(words[start:end]) for start, end in zip([0, *ends], ends)]


def cells_from_text(blocks, first: int, table: TableRows, scale: float) -> dict[int, list[tuple[int, int, str]]] | None:
    """What each line of the page's text (by ``id``) puts into which cells of the list; None when a cell has no line."""
    places = [(r, c, piece) for r, row in enumerate(table.rows) for c, cell in enumerate(row) for piece in cell]
    given, missing = {}, {id(piece) for _, _, piece in places}
    for block in blocks[first:]:
        for line in block.lines or () if block.kind == "text" else ():
            x0, y0, x1, y1 = (v * scale for v in line.bbox)
            inside = [(r, c, piece) for r, c, piece in places
                      if x0 <= (piece.bbox[0] + piece.bbox[2]) / 2 <= x1 and y0 <= (piece.bbox[1] + piece.bbox[3]) / 2 <= y1]
            if not inside:
                continue
            inside.sort(key=lambda place: place[1])
            if len({r for r, _, _ in inside}) > 1:
                return None
            given[id(line)] = [(r, c, share) for (r, c, _), share in zip(inside, _shares(line.text, [piece.text for _, _, piece in inside]))]
            missing -= {id(piece) for _, _, piece in inside}
    # A later step may cut one line of the list into two, e.g. a heading over two parts of a cell: each part then sits
    # wholly inside the piece it came from, instead of the piece's middle sitting inside one line.
    for r, c, piece in places:
        if id(piece) not in missing:
            continue
        px0, py0, px1, py1 = piece.bbox
        parts = [line for block in blocks[first:] for line in (block.lines or () if block.kind == "text" else ()) if id(line) not in given]
        parts = [line for line in parts if px0 <= (line.bbox[0] + line.bbox[2]) / 2 * scale <= px1
                 and py0 <= (line.bbox[1] + line.bbox[3]) / 2 * scale <= py1]
        if parts and len(_letters("".join(line.text for line in parts))) >= WHOLE * len(_letters(piece.text)):
            for line in parts:
                given[id(line)] = [(r, c, line.text)]
            missing.discard(id(piece))
    return given if given and not missing else None


def _row_by_row(rows: list[int], count: int, one_column: bool) -> bool:
    """Whether lines that were read in these rows of a list of ``count`` rows were read row by row, not one column after the other:
    that would change the page's order. Two rows may be mixed up. ``one_column``: so may the lines of a heading, of which one cell
    was read after the other, when at least as many rows follow it in order."""
    back = [max(rows[:n]) for n in range(1, len(rows)) if rows[n] < max(rows[:n]) - 1]
    return not back or one_column and 2 * (max(back) + 1) <= count


def put_list(blocks, first: int, table: TableRows, given: dict[int, list[tuple[int, int, str]]], one_column: bool = False) -> bool:
    """Make the list's lines a table where they stand, when they follow each other in the page's text, row by row. What a
    block holds before and after them stays text. ``one_column``: the text is that of a column read alone."""
    order = [(b, k, line) for b in range(first, len(blocks)) for k, line in enumerate(blocks[b].lines or [None])]
    held = [n for n, (_, _, line) in enumerate(order) if id(line) in given]
    if len(held) != len(given) or held[-1] - held[0] != len(held) - 1:
        return False
    if not _row_by_row([r for n in held for r, _, _ in given[id(order[n][2])]], len(table.rows), one_column):
        return False
    (start, first_line, _), (end, last_line, _) = order[held[0]], order[held[-1]]
    own = blocks[start:end + 1]
    if any(block.kind != "text" or block.text != "\n".join(line.text for line in block.lines) for block in own):
        return False
    texts = [[[] for _ in row] for row in table.rows]
    for n in held:
        for r, c, share in given[id(order[n][2])]:
            texts[r][c].append(share)
    lines = [order[n][2] for n in held]
    whole = _part(own[0], lines, True)
    readings = [r for block in own for r in (block.checks or {}).get("number_readings") or ()
                if r.get("bbox") and any(_holds(line.bbox, r["bbox"]) for line in lines)]
    new = replace(whole, kind="table", text="", lines=None, repairs=[], checks={"number_readings": readings} if readings else None,
                  cells=[[Cell(" ".join(filter(None, cell))) for cell in row] for row in texts],
                  flags=["unruled_table", *dict.fromkeys(flag for block in own for flag in block.flags)])
    before, after = own[0].lines[:first_line], own[-1].lines[last_line + 1:]
    blocks[start:end + 1] = [*([_part(own[0], before, True)] if before else []), new,
                             *([_part(own[-1], after, not before)] if after else [])]
    return True
