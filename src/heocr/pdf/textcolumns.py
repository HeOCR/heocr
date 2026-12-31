"""Running text set in columns, on a page read from its text layer.

``columns.py`` looks at rows that hold several side-by-side pieces. It can't see columns whose
lines don't share their baselines (a heading or a list pushes one of them down by half a line), or
whose gutter is narrower than the gap that splits a row: there a row is one line, read straight
across both columns. This module looks for the **gutter** first: a strip no character and no
ruling crosses, with lines on both sides of it, whatever their heights. The page is then cut into
parts in reading order (what is above, each column, what is below), and every part is read on its
own, as the two halves of a spread are. A part is looked at again, so three columns, or a heading
over two of them, are cut in turn.

A cut needs the evidence of running text, or nothing changes:

- **Parallel notes:** a Hebrew paragraph and its Latin-script translation can keep step and
  sit just below a table. Look for a gutter across the whole paragraph, with no figures between
  the two sides. Read the Hebrew first, whichever side it occupies.
- **Prose:** lines that end where the next word no longer fits (``_wraps``), at least
  ``MIN_WRAPPED`` of them and half the lines, on one side. The other side is prose too, or lines of
  words (a list, a box of notes) that don't keep step with it.
- **Not a table:** in a table the cells of a row start and end together, so its white strips run
  across both sides. When the sides begin new blocks at the same heights (``_in_step``), nothing is
  cut. Nor is it across a ruled table, or a line drawn from one side to the other.
- **Not labels:** numbers, amounts, "label: value" lines and pieces without words are not a side.
  Margin headings beside the clauses of a law aren't one either: a narrow side, or one that isn't
  prose, has to be one block of lines from the top of the other (``NARROW``, ``WHITE``).

Line heights are the letters' (``Atom.em``, ``top``, ``bottom``). The boxes of some fonts are so tall that they overlap
from line to line: they would hide the white between a table's rows, and make a gutter look narrow.

The order is inferred from positions, so the page says ``reading_order_column_major_unverified``.
"""

from __future__ import annotations

import re
import statistics
from collections.abc import Iterator
from dataclasses import dataclass, replace

from heocr.pdf.lines import Atom, components, has_hebrew, is_rtl, rows
from heocr.pdf.tables import Rule, Table

COLUMN_MAJOR = "reading_order_column_major_unverified"
PIECE_GAP = 0.6  # line heights: a wider gap may be part of a gutter
MIN_GUTTER = 0.8  # line heights
MIN_GUTTER_PT = 7.0
FLOW_GAP = 0.12  # painted font sizes, when the two sides also form separate runs in the PDF
FLOW_GAP_PT = 1.25
MIN_LINES = 4  # on each side, when both are prose
MIN_FULL = 12  # lines of each side from which columns without white in them are told from a table
MIN_LIST = 3  # on the side that is not prose
MIN_WRAPPED = 3
PROSE_WORDS = 3.0  # words of a prose line, on average
SHORT_PROSE_WORDS = 4.0  # on a side of fewer than MIN_RULED lines
MAX_SPACING = 1.2  # line heights between the lines of prose: more are a table's rows
LEVEL = 0.5  # share of prose lines that start at the column's reading edge
WRAPPED = 0.5  # share of a side's lines that wrap, half its blocks' last lines not counted
LONE_WRAPPED = 4  # wrapped lines of the prose side beside a list
MIN_SIDE = 0.15  # share of the region's width: a narrower side holds labels
NARROW = 0.3  # a side under this share, or one that isn't prose, has to be one block from the top: margin headings are not
MIN_NARROW = 5  # lines
WHITE = 2.5  # line heights: its lines are no further apart, and it starts no lower than this
SAME = 0.15  # line heights: two tops or middles this close are the same
IN_STEP = 0.6  # share of the blocks that start together on both sides of a table
IN_STEP_LIST = 0.34  # the same when one side isn't prose
TAIL = 2  # lines above or below the columns that may belong to the text across the page
FAR = 3.0  # line heights: a lone line this far above or below the columns is the page's (its number, a mark), not a column's
MIN_RULED = 8  # rows next to a ruling across the gutter: fewer are a table's row
RULE_NEAR = 2.0  # line heights
MAX_ROWS = 400  # a drawing made of letters has more rows or pieces than a page of text
MAX_PIECES = 3000
MAX_DEPTH = 4
WORDED = 0.6  # at least this share of a side's lines holds a word
LABELLED = 0.5  # from these shares on, a side is a form or a table (see _Side)
GAPPED = 0.34
FIGURES = 0.25
_LABELLED = re.compile(r"[^\W\d_]:\s")
_WORD = re.compile(r"[^\W\d_]{2,}")
_NOTE_NUMBER = re.compile(r"[.(\[]?(\d{1,3})[.)\]]?", re.ASCII)


@dataclass
class Part:
    """A part of the page in reading order: its characters, its ruled tables, and whether it is a column."""

    atoms: list[Atom]
    tables: list[Table]
    column: bool = False
    parallel_note: bool = False


@dataclass
class _Line:
    x0: float
    y0: float
    x1: float
    y1: float
    text: str
    first: float  # width of its first word
    words: int
    gapped: bool


@dataclass
class _Row:
    atoms: list[Atom]
    pieces: list[tuple[float, float]]
    top: float
    bottom: float


def column_parts(atoms: list[Atom], tables: list[Table], rules: list[Rule], rtl: bool) -> list[Part] | None:
    """The page cut at its text columns, in reading order; None when it has none."""
    parts = _split(atoms, tables, rules, rtl, 0, {})
    if parts is not None and any(p.column for p in parts):
        return parts
    # Some browser-produced Type 3 fonts report loose boxes close to each glyph's
    # outline. Prose spaces and line spacing then look like gaps between table cells.
    letters = [atom for atom in atoms if atom.text.isalpha()]
    tight = sum(bool(atom.column_em) for atom in letters)
    measured = atoms
    if tight >= 40 and tight * 2 >= len(letters):
        measured = [replace(atom, type_size=atom.column_em) if atom.column_em else atom for atom in atoms]
    parts = _split(measured, tables, rules, rtl, 0, {}, separate_flows=True)
    if not parts:
        return None
    originals = {id(view): atom for view, atom in zip(measured, atoms, strict=True) if view is not atom}
    for part in parts:
        part.atoms = [originals.get(id(atom), atom) for atom in part.atoms]
    return parts


def _split(atoms, tables, rules, rtl, depth, seen, *, separate_flows=False) -> list[Part] | None:
    valid = [a for a in atoms if a.x1 >= a.x0 and a.y1 >= a.y0 and a.height > 0]
    free = [a for a in valid if not a.is_space and not any(_inside(a, t) for t in tables)]
    if depth >= MAX_DEPTH or len(free) < 40:
        return None
    height = statistics.median(a.em for a in free)
    table = _page_rows(free, height, FLOW_GAP if separate_flows else PIECE_GAP)
    if not MIN_LIST <= len(table) <= MAX_ROWS or sum(len(row.pieces) for row in table) > MAX_PIECES:
        return None
    for first, last, middle, right_first, parallel in _cuts(table, tables, rules, free, height, rtl, depth, seen, separate_flows):
        members = [a for row in table[first : last + 1] for a in row.atoms]
        top = min(a.top for a in members)
        bottom = max(a.bottom for a in members)
        inner = {id(a) for a in members}
        above = {id(a) for row in table[:first] for a in row.atoms}
        groups: dict[str, Part] = {name: Part([], [], name in ("left", "right")) for name in ("above", "left", "right", "below")}
        for t in tables:
            centre = (t.bbox[1] + t.bbox[3]) / 2
            side = "above" if centre < top else "below" if centre > bottom else "left" if (t.bbox[0] + t.bbox[2]) / 2 < middle else "right"
            groups[side].tables.append(t)
        for a in atoms:
            if a.is_space and (a.x1 < a.x0 or a.height <= 0):
                continue  # no place of its own
            owner = next((name for name, g in groups.items() if any(_inside(a, t) for t in g.tables)), None)
            if owner is None:
                if id(a) in inner or (a.is_space and top <= a.cy <= bottom):
                    owner = "left" if a.cx < middle else "right"
                elif id(a) in above or (id(a) not in inner and a.cy < top):
                    owner = "above"
                else:
                    owner = "below"
            groups[owner].atoms.append(a)
        if parallel and not tables:
            original = statistics.median(a.height for a in free)
            if any(not _same_rows(groups[name].atoms, original) for name in ("above", "below")):
                continue
        out: list[Part] = []
        for name in ("above", *(("right", "left") if right_first else ("left", "right")), "below"):
            part = groups[name]
            if not any(not a.is_space for a in part.atoms):
                if part.atoms and out:
                    out[-1].atoms.extend(part.atoms)
                elif part.atoms:
                    groups["right" if right_first else "left"].atoms.extend(part.atoms)
                if not part.tables:
                    continue
            inside = _split(part.atoms, part.tables, rules, rtl, depth + 1, seen, separate_flows=separate_flows)
            for piece in inside or [part]:
                piece.column = piece.column or part.column
                if parallel and part.column:
                    piece.parallel_note = True
                out.append(piece)
        return out
    return None


def _same_rows(atoms: list[Atom], original: float) -> bool:
    """Removing notes changes the median used to group the remaining text.
    Decline the cut if that would regroup an unruled table on the page.
    """
    valid = [a for a in atoms if a.x1 >= a.x0 and a.height > 0]
    heights = [a.height for a in valid if not a.is_space]
    if not heights:
        return True

    def layout(height):
        return [[tuple(map(id, c)) for c in components(row, height)] for row in rows(valid, height)]

    local = statistics.median(heights)
    return local == original or layout(local) == layout(original)


def _cuts(table, tables, rules, free, height, rtl, depth, seen, separate_flows):
    if not separate_flows and any(a.text.islower() for a in free) and has_hebrew(free):
        for cut in _bilingual_notes(table, tables, rules, height):
            yield (*cut, True)
    if len(table) <= MIN_LIST:
        return
    minimum = max(FLOW_GAP_PT, FLOW_GAP * height) if separate_flows else max(MIN_GUTTER_PT, MIN_GUTTER * height)
    for first, last, gutter in _candidates(table, tables, rules, height, minimum):
        trimmed = _trim(table, first, last, gutter, height, rtl)
        if trimmed is None:
            continue
        first, last = trimmed
        middle = (gutter[0] + gutter[1]) / 2
        members = [a for row in table[first : last + 1] for a in row.atoms]
        page_rtl = _direction(members, rtl)
        head, foot = _record_rows(members, middle, height, page_rtl, seen)
        while head is not None and first <= last and table[first].top < head - 0.1:
            first += 1
        while foot is not None and last >= first and table[last].bottom > foot + 0.1:
            last -= 1
        if separate_flows:
            first, last = _flow_edges(table, first, last, middle, height)
        members = [a for row in table[first : last + 1] for a in row.atoms]
        left = [a for a in members if a.cx < middle]
        right = [a for a in members if a.cx >= middle]
        if separate_flows and (last - first + 1 < MIN_RULED or not _painted_separately(left, right)):
            continue
        if not _columns_of_text(left, right, gutter, height, page_rtl, rules, depth, seen, separate_flows=separate_flows):
            continue
        # Citations can make Hebrew notes look English by letter count. Keep
        # the geometry test above, and use the note sequence for traversal.
        right_first = page_rtl or (rtl and has_hebrew(free) and _notes_continue_on_left(left, right, height))
        yield first, last, middle, right_first, False


def _bilingual_notes(table: list[_Row], tables: list[Table], rules: list[Rule],
                     height: float) -> Iterator[tuple[int, int, float, bool]]:
    """Parallel translations can wrap in step, even right below a table rule."""
    for first, last in _note_bands(table, height):
        band = table[first:last + 1]
        # A line full of dates or amounts can be part of the note itself.
        # Never start or stop a cut against figures touching the paragraph.
        if first and band[0].top - table[first - 1].bottom < 0.3 * height and _interior_number(table[first - 1]):
            continue
        if last + 1 < len(table) and table[last + 1].top - band[-1].bottom < 0.3 * height and _interior_number(table[last + 1]):
            continue
        atoms = [a for line in band for a in line.atoms]
        # A strip must be empty on every line, including short continuations.
        pieces = sorted(p for line in band for p in line.pieces)
        edge = pieces[0][1]
        gaps = []
        for start, stop in pieces[1:]:
            if start - edge >= max(MIN_GUTTER_PT, MIN_GUTTER * height):
                gaps.append((edge, start))
            edge = max(edge, stop)
        if not gaps or any(_interior_number(row) for row in band):
            continue
        gap = max(gaps, key=lambda g: g[1] - g[0])
        top, bottom = min(row.top for row in band), max(row.bottom for row in band)
        if _ruled(top, bottom, gap, rules) or any(t.bbox[1] < bottom and t.bbox[3] > top for t in tables):
            continue
        middle = sum(gap) / 2
        left = [a for a in atoms if a.cx < middle]
        right = [a for a in atoms if a.cx >= middle]
        right_first = _note_language(right)
        left_first = _note_language(left)
        if right_first is None or left_first is None or left_first == right_first:
            continue
        if abs(min(a.top for a in left) - min(a.top for a in right)) > height:
            continue
        if _note_side(left, height, left_first) and _note_side(right, height, right_first):
            yield first, last, middle, right_first


def _note_bands(table: list[_Row], height: float) -> Iterator[tuple[int, int]]:
    """Keep a paragraph whole. A blank or a row of figures ends it."""
    first = 0
    for i, row in enumerate(table):
        text = "".join(a.text for a in row.atoms)
        figures = sum(c.isdigit() for c in text)
        prose = any(c.isalpha() for c in text) and not (figures > FIGURES * len(text) and _interior_number(row))
        if not prose or (i and row.top - table[i - 1].bottom > MAX_SPACING * height):
            if i - first >= MIN_LIST:
                yield first, i - 1
            first = i if prose else i + 1
    if len(table) - first >= MIN_LIST:
        yield first, len(table) - 1


def _interior_number(row: _Row) -> bool:
    """A detached value between the two labels makes this a table row."""
    if len(row.pieces) < 3:
        return False
    digits, letters = set(), set()
    piece = 0
    for atom in sorted(row.atoms, key=lambda a: a.cx):
        while atom.cx > row.pieces[piece][1]:
            piece += 1
        if 0 < piece < len(row.pieces) - 1:
            if atom.text.isdigit():
                digits.add(piece)
            if atom.text.isalpha():
                letters.add(piece)
    return bool(digits - letters)


def _note_language(atoms: list[Atom]) -> bool | None:
    """True for Hebrew, False for Latin prose, None for labels or an uncertain script."""
    letters = [c for a in atoms for c in a.text if c.isalpha()]
    if len(letters) < 30:
        return None
    if sum("א" <= c <= "ת" for c in letters) >= 0.8 * len(letters):
        return True
    if sum(c.isascii() for c in letters) >= 0.8 * len(letters) and sum(c.islower() for c in letters) > len(letters) / 2:
        return False
    return None


def _note_side(atoms: list[Atom], height: float, rtl: bool) -> bool:
    side = _side(atoms, height, rtl)
    if side.words < SHORT_PROSE_WORDS or side.spacing > MAX_SPACING or side.figures >= FIGURES or side.labelled >= LABELLED:
        return False
    words = [_WORD.findall(line.text) for line in side.lines]
    script = r"[א-ת]" if rtl else r"[A-Za-z]"
    if sum(bool(re.search(script, line.text)) for line in side.lines) < MIN_LIST:
        return False
    if sum(map(len, words)) < PROSE_WORDS * len(words):
        return False
    # Long translated labels can fill a line too. Look for a sentence ending
    # or a continuation in the Latin text, where case distinguishes the two.
    if not rtl:
        return any(line.text.endswith((".", "!", "?")) for line in side.lines) or (
            side.wrapped >= 2 and any(row and row[0][0].islower() for row in words[1:])
        )
    return True


def _inside(atom: Atom, table: Table) -> bool:
    x0, y0, x1, y1 = table.bbox
    return x0 <= atom.cx <= x1 and y0 <= atom.cy <= y1


def _painted_separately(left: list[Atom], right: list[Atom]) -> bool:
    """Browser columns usually paint one flow at a time, while table rows alternate."""
    return bool(left and right) and (
        max(a.index for a in left) < min(a.index for a in right)
        or max(a.index for a in right) < min(a.index for a in left)
    )


def _flow_edges(table, first, last, middle, height):
    """A shared title or footer can be painted in a separate row at either edge."""
    if last - first < MIN_RULED:
        return first, last
    # Chromium can paint the small footer before the flex columns even though it
    # is physically below them. A note at the end of its own column stays there.
    bottom = table[last]
    if (bottom.top - table[last - 1].bottom >= 0.25 * height
            and statistics.median(a.em for a in bottom.atoms) <= 0.80 * height
            and max(a.index for a in bottom.atoms) < min(a.index for row in table[first:last] for a in row.atoms)):
        last -= 1
    for low, high in ((first, last), (first + 1, last), (first, last - 1), (first + 1, last - 1)):
        atoms = [a for row in table[low : high + 1] for a in row.atoms]
        earliest, latest = min(a.index for a in atoms), max(a.index for a in atoms)
        if low > first and max(a.index for a in table[first].atoms) >= earliest:
            continue
        if high < last and min(a.index for a in table[last].atoms) <= latest:
            continue
        if _painted_separately([a for a in atoms if a.cx < middle], [a for a in atoms if a.cx >= middle]):
            return low, high
    return first, last


def _direction(atoms: list[Atom], rtl: bool) -> bool:
    """The columns' own direction: an English page of a Hebrew document is read from the left."""
    letters = [a.text for a in atoms if a.text[:1].isalpha()]
    hebrew = sum(is_rtl(t) for t in letters)
    if len(letters) >= 40 and not 0.3 < hebrew / len(letters) < 0.7:
        return hebrew * 2 > len(letters)
    return rtl


def _notes_continue_on_left(left: list[Atom], right: list[Atom], height: float) -> bool:
    """Check for a single note sequence starting in the right column."""
    def numbers(atoms: list[Atom]) -> list[int]:
        lines = _lines(atoms, height, False)
        edge = max(line.x1 for line in lines)
        out = []
        for line in lines:
            text, _, last = line.text.rpartition(" ")
            match = _NOTE_NUMBER.fullmatch(last)
            if match and edge - line.x1 <= 0.5 * height and _WORD.search(text):
                out.append(int(match[1]))
        return out

    first, second = numbers(right), numbers(left)
    if min(len(first), len(second)) < 2:
        return False
    order = first + second
    return all(b == a + 1 for a, b in zip(order, order[1:]))


def _page_rows(atoms: list[Atom], height: float, piece_gap: float) -> list[_Row]:
    out = []
    for row in rows(atoms, height):
        pieces: list[list[float]] = []
        for a in sorted(row, key=lambda a: a.x0):
            if pieces and a.x0 - pieces[-1][1] <= piece_gap * height:
                pieces[-1][1] = max(pieces[-1][1], a.x1)
            else:
                pieces.append([a.x0, a.x1])
        out.append(_Row(row, [(p[0], p[1]) for p in pieces], min(a.top for a in row), max(a.bottom for a in row)))
    return out


def _candidates(table: list[_Row], tables: list[Table], rules: list[Rule], height: float,
                narrowest: float) -> list[tuple[int, int, tuple[float, float]]]:
    """(first row, last row, strip) of every vertical strip free of ink, the tallest first."""
    found: list[tuple[int, int, tuple[float, float]]] = []
    for i, row in enumerate(table):
        for (_, a), (b, _) in zip(row.pieces, row.pieces[1:]):
            if b - a < narrowest or any(f <= i <= l and a <= g[0] + 0.1 and b >= g[1] - 0.1 for f, l, g in found):
                continue
            strip = (a, b)
            ends = [i, i]
            for end, step in ((1, 1), (0, -1)):
                k = i + step
                while 0 <= k < len(table):
                    low, high = sorted((table[k - step], table[k]), key=lambda r: r.top)
                    if _ruled(low.top, high.bottom, strip, rules) or _table_between(low, high, strip, tables):
                        break
                    narrowed = _narrow(strip, table[k].pieces, narrowest)
                    if narrowed is None:
                        break
                    strip = narrowed
                    ends[end] = k
                    k += step
            top, bottom = table[ends[0]].top, table[ends[1]].bottom
            if ends[1] - ends[0] + 1 < MIN_RULED and (
                _ruled(top - RULE_NEAR * height, top + 1.0, strip, rules) or _ruled(bottom - 1.0, bottom + RULE_NEAR * height, strip, rules)
            ):
                continue  # a row of a table drawn with lines between its rows
            if ends[1] - ends[0] + 1 >= MIN_LIST:
                found.append((ends[0], ends[1], strip))
    return sorted(found, key=lambda c: (c[0] - c[1], c[2][0] - c[2][1]))


def _narrow(strip: tuple[float, float], pieces: list[tuple[float, float]], narrowest: float) -> tuple[float, float] | None:
    a, b = strip
    for x0, x1 in pieces:
        if x1 <= a or x0 >= b:
            continue
        if x0 - a >= narrowest and b - x1 >= narrowest:
            return None  # a piece of its own in the strip: a page number, a centred mark
        if x0 + x1 < a + b:
            a = max(a, x1)
        else:
            b = min(b, x0)
        if b - a < narrowest:
            return None
    return a, b


def _ruled(top: float, bottom: float, strip: tuple[float, float], rules: list[Rule]) -> bool:
    """A line drawn across the strip between two heights."""
    return any(top <= r.pos <= bottom and r.start < strip[0] - 2.0 and r.end > strip[1] + 2.0 for r in rules)


def _table_between(upper: _Row, lower: _Row, strip: tuple[float, float], tables: list[Table]) -> bool:
    middle = (strip[0] + strip[1]) / 2
    return any(t.bbox[0] < middle < t.bbox[2] and t.bbox[1] < lower.bottom and t.bbox[3] > upper.top for t in tables)


def _sides(row: _Row, gutter: tuple[float, float]) -> tuple[bool, bool]:
    middle = (gutter[0] + gutter[1]) / 2
    return any(x1 <= middle for _, x1 in row.pieces), any(x0 >= middle for x0, _ in row.pieces)


def _trim(table, first, last, gutter, height, rtl) -> tuple[int, int] | None:
    """The region without a heading of the text below it, or a lone line (a date) above it."""
    sides = [_sides(row, gutter) for row in table]
    read_first = 1 if rtl else 0

    def loose(upper: int, lower: int, side: int, step: int) -> bool:
        """White between a line and the nearest one of its own side."""
        k = lower if step > 0 else upper
        while first <= k <= last and not sides[k][side]:
            k += step
        if not first <= k <= last:
            return True
        return (table[k].top - table[upper].bottom if step > 0 else table[lower].top - table[k].bottom) > 0.9 * height

    if not any(all(sides[k]) for k in range(first, last + 1)):
        return None
    # A page's number or mark under the column read last (or over the one read first) is read at the same place either
    # way. Counted as the column's, it would set the column's edge, and no line would seem to fill it.
    while last > first and not sides[last][read_first] and table[last].top - table[last - 1].bottom > FAR * height:
        last -= 1
    while first < last and not sides[first][1 - read_first] and table[first + 1].top - table[first].bottom > FAR * height:
        first += 1
    # Above: up to TAIL lines with nothing beside them. They are read first either way when they are over the column
    # read first; over the other one only a line apart from it (a title, a date) is.
    start = first
    while start <= last and not all(sides[start]) and sides[start] == sides[first]:
        start += 1
    if 0 < start - first <= TAIL:
        while start > first and not sides[first][read_first] and not loose(start - 1, start, 1 - read_first, 1):
            start -= 1
        first = start
    # Below: up to TAIL lines of the column read first, apart from it, with text across the page after them.
    if last + 1 < len(table):
        end = last
        while end > first and sides[end][read_first] and not sides[end][1 - read_first]:
            end -= 1
            if loose(end, end + 1, read_first, -1) and last - end <= TAIL and table[last + 1].top - table[last].bottom < 2.0 * height:
                last = end
                break
    return first, last


def _lines(atoms: list[Atom], height: float, rtl: bool) -> list[_Line]:
    out = []
    for row in rows(atoms, height):
        ordered = sorted(row, key=lambda a: a.x0)
        if rtl:
            ordered.reverse()
        words: list[list[Atom]] = []
        for a in ordered:
            previous = words[-1][-1] if words else None
            gap = None if previous is None else (previous.x0 - a.x1 if rtl else a.x0 - previous.x1)
            if gap is None or gap > 0.15 * a.em:
                words.append([a])
            else:
                words[-1].append(a)
        first = max(a.x1 for a in words[0]) - min(a.x0 for a in words[0])
        out.append(
            _Line(min(a.x0 for a in row), min(a.top for a in row), max(a.x1 for a in row), max(a.bottom for a in row),
                  " ".join("".join(a.text for a in w) for w in words), first, len(words),
                  any(_between(v, w) > MIN_GUTTER * height for v, w in zip(words, words[1:])))
        )
    return sorted(out, key=lambda l: l.y0 + l.y1)


@dataclass
class _Side:
    lines: list[_Line]
    wrapped: int
    starts: list[int]  # lines that start a block, the first one left out
    worded: float  # share of lines with a word of two letters or more
    blank: bool  # room for a line left white between two of its lines
    words: float  # words of a line, on average
    spacing: float  # line heights between its lines
    gapped: float  # share of lines with a gutter's width of white in them
    figures: float  # share of digits among its letters and digits
    level: float  # share of lines that start at the column's reading edge
    labelled: float  # share of lines with a colon inside: a form's "label: value"

    @property
    def prose(self) -> bool:
        # A block's last line can't wrap, so it is not held against a side of short paragraphs.
        if self.words < (PROSE_WORDS if len(self.lines) >= MIN_RULED else SHORT_PROSE_WORDS) or self.spacing > MAX_SPACING or self.level < LEVEL:
            return False  # entries of about the same length, one above the other, also seem to wrap
        return self.wrapped >= MIN_WRAPPED and self.wrapped >= WRAPPED * (len(self.lines) - len(self.starts) / 2)


def _between(a: list[Atom], b: list[Atom]) -> float:
    return max(min(x.x0 for x in a) - max(x.x1 for x in b), min(x.x0 for x in b) - max(x.x1 for x in a))


def _side(atoms: list[Atom], height: float, rtl: bool) -> _Side:
    lines = _lines(atoms, height, rtl)
    left, right = min(l.x0 for l in lines), max(l.x1 for l in lines)
    gaps = [b.y0 - a.y1 for a, b in zip(lines, lines[1:])]
    usual = statistics.median_low(gaps) if gaps else 0.0
    wrapped, starts = 0, []
    for n, (line, following) in enumerate(zip(lines, lines[1:])):
        apart = gaps[n] > usual + 0.3 * height
        if not apart and _wraps(line, following, left, right, height, rtl):
            wrapped += 1
        else:
            starts.append(n + 1)
    worded = sum(bool(_WORD.search(l.text)) for l in lines) / len(lines)
    labelled = sum(bool(_LABELLED.search(l.text)) for l in lines) / len(lines)
    blank = any(gap - usual >= 0.9 * (height + usual) for gap in gaps)
    words = statistics.fmean(l.words for l in lines)
    gapped = sum(l.gapped for l in lines) / len(lines)
    letters = [ch for l in lines for ch in l.text if ch.isalnum()]
    figures = sum(ch.isdigit() for ch in letters) / max(1, len(letters))
    level = sum((right - l.x1 if rtl else l.x0 - left) <= height for l in lines) / len(lines)
    return _Side(lines, wrapped, starts, worded, blank, words, usual / height, gapped, figures, level, labelled)


def _wraps(line: _Line, following: _Line, left: float, right: float, height: float, rtl: bool) -> bool:
    """Whether the line ends because the next line's first word did not fit in its column."""
    room = line.x0 - left if rtl else right - line.x1
    return line.words >= 2 and room < following.first + 0.5 * height


def _in_step(a: _Side, b: _Side, height: float) -> tuple[int, int]:
    """How many blocks of one side, its first left out, stand beside one of the other as the cells of a row do (the same
    top or the same middle, and white across both sides above them), and how many could. The text under a heading at
    the head of both sides isn't counted: a heading over each column looks like a table's first row."""
    tolerance = SAME * height
    blocks_a, blocks_b = _blocks(a), _blocks(b)
    count, possible = 0, min(len(a.starts), len(b.starts))
    for n, i in enumerate(a.starts):
        top, low = blocks_a[n + 1]
        for m, j in enumerate(b.starts):
            t, l = blocks_b[m + 1]
            if min(top, t) <= max(a.lines[i - 1].y1, b.lines[j - 1].y1):
                continue
            if abs(top - t) > tolerance and abs(top + low - t - l) > 2 * tolerance:
                continue
            alone = i - (a.starts[n - 1] if n else 0) == 1 == j - (b.starts[m - 1] if m else 0)
            if alone and 0 in (n, m):
                possible -= 1
            else:
                count += 1
            break
    return count, possible


def _side_once(atoms: list[Atom], height: float, rtl: bool, seen: dict) -> _Side:
    key = ("side", height, rtl, *map(id, atoms))
    if key not in seen:
        seen[key] = _side(atoms, height, rtl)
    return seen[key]


def _record_rows(atoms: list[Atom], middle: float, height: float, rtl: bool, seen: dict) -> tuple[float | None, float | None]:
    """Where the text between rows of an unruled table starts and ends: two rows or more at the region's head or foot,
    each a block of its own on both sides."""
    groups = [[a for a in atoms if a.cx < middle], [a for a in atoms if a.cx >= middle]]
    if not all(groups):
        return None, None
    a, b = (_side_once(g, height, rtl, seen) for g in groups)
    n = min(len(a.lines), len(b.lines))

    def level(i: int, j: int) -> bool:
        return abs(a.lines[i].y0 - b.lines[j].y0) <= 2 * SAME * height

    foot = 0
    while foot < n - 1 and level(-1 - foot, -1 - foot) and len(a.lines) - 1 - foot in a.starts and len(b.lines) - 1 - foot in b.starts:
        foot += 1
    head = 0
    while head < n - 1 and level(head, head) and head + 1 in a.starts and head + 1 in b.starts:
        head += 1
    return (
        min(a.lines[head].y0, b.lines[head].y0) if head >= 2 else None,
        max(a.lines[-1 - foot].y1, b.lines[-1 - foot].y1) if foot >= 2 else None,
    )


def _blocks(side: _Side) -> list[tuple[float, float]]:
    edges = [0, *side.starts, len(side.lines)]
    return [(side.lines[i].y0, side.lines[j - 1].y1) for i, j in zip(edges, edges[1:])]


def _paired_rows(a: _Side, b: _Side, left: list[Atom], right: list[Atom], height: float) -> bool:
    """Single-line fields share their baselines and are drawn a row at a time."""
    short, long = sorted((a.lines, b.lines), key=len)
    if not all(any(abs(line.y0 - other.y0) <= SAME * height for other in long) for line in short):
        return False
    order = sorted([(atom.index, 0) for atom in left] + [(atom.index, 1) for atom in right])
    switches = sum(x[1] != y[1] for x, y in zip(order, order[1:]))
    return switches >= 2 * len(short) - 2


def _columns_of_text(left, right, gutter, height, rtl, rules, depth, seen, *, separate_flows=False) -> bool:
    """``seen`` keeps, for one reading of the page, how each group of atoms was cut and measured: many strips leave the
    same groups."""
    if not left or not right:
        return False
    # A side that holds columns itself is judged by the one next to the gutter.
    x0, x1 = min(a.x0 for a in left), max(a.x1 for a in right)
    widths = (gutter[0] - x0, x1 - gutter[1])
    if min(widths) < MIN_SIDE * (x1 - x0):
        return False
    share = min(widths) / (x1 - x0)
    for side in (left, right):
        key = ("rows", height, *map(id, side))
        if key not in seen:
            seen[key] = len(rows(side, height))
        if seen[key] < MIN_LIST:
            return False
    sides = []
    nested = False
    for atoms, last in ((left, True), (right, False)):
        key = ("parts", depth + 1, rtl, *map(id, atoms))
        if key not in seen:
            seen[key] = _split(atoms, [], rules, rtl, depth + 1, seen, separate_flows=separate_flows)
        parts = seen[key]
        if parts:
            nested = True
            columns = [p.atoms for p in parts if p.column]
            near = max if last else min
            atoms = near(columns, key=lambda g: sum(a.cx for a in g) / len(g))
            atoms = [a for a in atoms if not a.is_space]
        sides.append(_side_once(atoms, height, rtl, seen))
    a, b = sides
    if min(a.worded, b.worded) < WORDED or max(a.labelled, b.labelled) >= LABELLED:
        return False
    # A separately painted prose column can have wider spaces when it is justified.
    gapped = 0.60 if separate_flows else GAPPED
    if max(a.gapped, b.gapped) >= gapped or max(a.figures, b.figures) >= FIGURES:  # cells, amounts
        return False
    narrow = [a, b][widths.index(min(widths))] if share < NARROW and not (separate_flows and nested) else None
    top = min(a.lines[0].y0, b.lines[0].y0)
    for side in (a, b):
        if side is narrow or not side.prose:
            apart = max((m.y0 - l.y1 for l, m in zip(side.lines, side.lines[1:])), default=0.0)
            if apart > WHITE * height or side.lines[0].y0 - top > WHITE * height or (
                side is narrow and (len(side.lines) < MIN_NARROW or side.gapped)
            ):
                return False
    together, fewest = _in_step(a, b, height)
    if a.prose and b.prose:
        if not (a.starts or b.starts) and (separate_flows or _paired_rows(a, b, left, right, height)):
            return False
        if min(len(a.lines), len(b.lines)) >= MIN_FULL and not (a.blank or b.blank) and len(a.starts) + len(b.starts) - 2 * together >= 2:
            # Cells of a row are seldom equally long: a table leaves white below the shorter one. Columns set on one
            # grid of lines have none, and some of their paragraphs start together by chance.
            return True
        return min(len(a.lines), len(b.lines)) >= MIN_LINES and not (together and together >= IN_STEP * fewest)
    if not (a.prose or b.prose):
        return False
    prose, other = (a, b) if a.prose else (b, a)
    if prose.wrapped < LONE_WRAPPED or len(other.lines) < MIN_LIST:
        return False
    return not (together and together >= IN_STEP_LIST * fewest)

