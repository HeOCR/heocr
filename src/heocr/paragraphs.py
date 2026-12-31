"""Paragraphs from OCR and PDF text-layer lines, for the plain-text, Markdown and Word views.

Tesseract often makes every printed line its own paragraph, or a whole column one paragraph, so the
record's blocks follow the lines of the page, not its paragraphs. A PDF's text layer keeps no paragraphs
either: its reader splits a column only at a wider gap, so paragraphs set apart by an indent alone stay
in one block. The record keeps them as they are.
The views call :func:`paragraphs`, which joins the lines of running text from their boxes and
returns new blocks to render; nothing in the record changes. ``extract(join_paragraphs=False)``
(``--no-join-paragraphs``) leaves the lines as they are.

A line stays on its own line unless everything says that it runs on. A wrong join glues the cells of a
table or a heading to a sentence, which cannot be seen in the text any more; a missed one only leaves a
line break where the page has one. So two lines are joined only when all of these hold:

- they follow each other down one column, no further apart than the column's lines usually are (``GAP``);
- the first is a line of running text: long (``LONG`` letters, or ``SHORTEST`` in a narrow column of
  running text), without the gaps between words that cells have, and not a row of figures, a row of a
  form or an entry of a table of contents;
- the first is full: it runs to the column's far edge, or the next word would not have fitted, and other
  lines of the column (``_far_edge``) run to that edge too;
- both start at the same edge (the right one in Hebrew, the left one in Latin text). The first line of a
  paragraph may start further in, and the lines of a list item further in than its marker;
- they are of one size, and the second does not start a list item;
- together the joined lines read as running text: they have a mark inside a line, and a sentence that ends (``_reads_on``).
  A list item of a PDF's text layer, and lines that cannot end where they do, need no such marks (``_belongs``).

At the end of a column or a page, a paragraph goes on in the next one only when, besides this, its last line
does not end a sentence and the next line is running text too, not a page's running head.

A detached list marker and the words beside it can also share a printed line. For Hebrew scans, two
successive items must show the same layout (``_detached_items``). Only their line breaks change.

Every other line is shown as it was read. An empty line sets a paragraph apart from what is around it. Where all paragraphs of
a column open with one first-line indent (``_indented_columns``), their lines stand together also when they are not joined.

When a line ends with a hyphen, the next line follows it with no space. The hyphen is dropped
only in the clear cases: a soft hyphen, and a hyphen-minus when the word without it is written
somewhere else in the document and the word with it is not. A maqaf, or any other doubt, keeps it.
"""

from __future__ import annotations

import copy
import re
import statistics
import unicodedata
from dataclasses import dataclass
from typing import TYPE_CHECKING

from heocr.ocr.orientation import box_before_turn

if TYPE_CHECKING:  # pragma: no cover
    from heocr.contract import Block

# Lengths are in line sizes (``_Line.size``, about the height of a line of text) unless said otherwise.
GAP = 1.27  # times the column's usual pitch (the distance between line centres): further apart is not one paragraph
TIGHT, WIDE, LOOSE = 2.1, 2.7, 3.4  # line sizes: the most that lines of one paragraph are apart; a line of twice ``LONG``
# letters may be ``WIDE`` apart from the next, and lines in a column where most are full ``LOOSE``
NEAR = 8  # lines on each side: the part of the column a line is measured against
LONG = 34  # letters: two full lines this long near each other are running text, and so are full lines a little shorter
SHORTEST = 24  # letters: a shorter line is running text only in a column where most lines are full ...
FULL_LINES = 4  # ... this many at least ...
FULL_SHARE = 0.6  # ... and this share of them
EDGE = 1.2  # a line this near the far edge reaches it
ALIKE = 0.7  # starting edges this near are the same
INDENT = 6.0  # a paragraph's first line starts at most this far in, the lines of a list item this far from its marker
SAME_SIZE = 1.22  # times as tall: a line of another size (a heading)
WIDER = 1.1  # ... and its letters this much wider: the height of a box alone is not enough
SPREAD = 1.45  # times the usual width of a letter: a line with wide gaps in it (cells side by side)
OVERLAP = 0.5  # of the narrower line: two lines this much above one another are in one column
MIN_SLOPE, MAX_SLOPE = 0.004, 0.15  # of a page turned a little: less does not matter, more is not a small turn
SIZED = 12  # letters a line needs for its height to say its size: a short one may have no tall letter
FIT = 1.25  # a word's width over the line's average letter's: its spaces are narrower than letters
MARKER_NEAR = 3  # lines on each side where another marker makes a list
OPENINGS = 2  # paragraphs of a column that open with the same indent: then the indent sets its paragraphs apart
USUAL = 3  # long lines a run needs for its median size to be its usual one
LOW = 0.8  # of its column's usual line size: a line's own box says no less (it may have no tall or deep letter)

NUMBERS = 3  # a line with this many words that hold digits, and a third of its words so, is a row of a table

_HEBREW = re.compile("[\u0590-\u05ff]")  # Hebrew letters, points and the maqaf
_LATIN = re.compile("[A-Za-z]")
_MARKS = "\u200e\u200f\u202a-\u202e\u2066-\u2069"  # direction marks: OCR puts them at line ends; never removed
_END_OF_SENTENCE = re.compile(rf"[.!?\u2026:\u05c3][\"'\u201d\u2019\u05f4)\]{_MARKS}]*\Z")  # a stop, then any closing marks
_POINTS = "\u0591-\u05bd\u05bf\u05c1\u05c2\u05c4\u05c5\u05c7"  # niqqud and cantillation
_HYPHEN = re.compile(rf"(\w[{_POINTS}]*)([-\u2010\u2011\u05be\u00ad])[{_MARKS}]*\Z")  # hyphen-minus, hyphens, maqaf, soft hyphen
_MARKER = re.compile(r"\A\s*(?:[\u2022\u00b7\u25cf\u25aa\u25a0\u25e6\u2023\u2610-\u2612*]|[-\u2013\u2014]\s|\(?\d{1,3}(?:\.\d{1,3})*[.)]\s|\d{1,2}(?:\.\d{1,2})+\s|[\u05d0-\u05d9][.)]\s|\([\u05d0-\u05d9]\))")  # a bullet, a number, a letter
_TOKEN_EDGE = re.compile(rf"\A[\W_]+|[\W_]+\Z|[{_MARKS}]")
_INLINE_ROLES = ("body", "textbox")


_LEADER = re.compile(r"[_\u2026]{2,}|(?:[._\u2026]\s?){4,}")  # the empty places of a form, the dots of a table of contents
_FIELD = re.compile(r"\A\s*[^\s:][^:]{0,24}:(?:\s|\Z)")  # "name: value"
_OPENING = re.compile(r"\A\s*\S+(?:\s\S+){0,2}[,:]\s")  # "name, " or "label: " at the start of a line
_INSIDE = re.compile(r"(?<![\d.,])[.,;:!?\u2026](?=[\"'\u201d\u2019)]*\s\S)")  # a mark with more words after it: running text
_STOP_INSIDE = re.compile(r"(?<![\d.])\w{2,}[\"'\u201d\u2019)]*[.!?:\u2026](?=[\"'\u201d\u2019)]*\s\S)")  # a sentence ends inside the line
_NUMBERED = re.compile(r"\s*\(?\d{1,2}[:./]\d|\s*\d{1,3}[-\u2013. ]")  # a time, a date or a number at the start of a line
_NUMBER_END = re.compile(rf"\d[\d.,%]*[{_MARKS}]*\Z")


# Words that a sentence, a heading or an entry does not end with.
_OPEN_WORDS = frozenset("""של את על עם או אל בין כי אשר לפי אם גם רק עד מן אך אבל כדי לשם בגין לצורך באמצעות במסגרת לרבות בדבר ללא בעל בעלי
בעלת כולל וכן וגם ואת ועל ושל שלא לבין עבור אצל כאשר מתוך בתוך תוך לגבי the of and in to a for with by or""".split())


@dataclass
class _Line:
    text: str  # without points and accents: the rules below count letters and compare words
    start: float  # box edges along the reading direction: the line starts at ``start``, ends at ``end``
    end: float
    top: float
    bottom: float
    block: int
    page: int | None
    typed: bool = False  # from a PDF's text layer: its letters and boxes are exact
    rows: bool = False  # in a block flagged ``ocr_rows``: rows of cells, kept one to a line
    run: int = -1  # the column run it belongs to (``_runs``)
    shown: str = ""  # its text as it was read, points and all
    # Set by ``_measure``:
    size: float = 1.0  # about the height of its text; its box is taller when the page is a little turned
    pitch: float | None = None  # the usual distance from a line to the next, near this one
    prose: bool = False  # a full line of running text: the next line may belong to it
    solid: bool = False  # ... in a column where most lines are full
    plain: bool = False  # nothing in its text says that it is not running text

    @property
    def middle(self) -> float:
        return (self.top + self.bottom) / 2

    @property
    def width(self) -> float:
        return self.end - self.start

    @property
    def letters(self) -> int:
        """How many letters take room in it."""
        return max(len(self.text), 1)

    @property
    def letter(self) -> float:
        """The width of its average letter, in line sizes."""
        return self.width / self.letters / self.size


# A PDF's text layer keeps the printed lines but not its paragraphs: the reader splits a column only where a wider gap
# is, so a column of paragraphs set apart by an indent alone comes as one block, as OCR text does.
_SOURCES = ("ocr", "text_layer")


def _eligible(block: "Block") -> bool:
    """OCR or PDF text-layer text with a box for each of its lines."""
    return (block.source in _SOURCES and block.kind == "text" and block.role in _INLINE_ROLES and not block.label
            and bool(block.lines) and len(block.lines) == len(block.text.split("\n")))


def _bare(text: str) -> str:
    """``text`` without points and accents (niqqud, cantillation): they are set over or under a letter and take no room."""
    return "".join(ch for ch in text if not unicodedata.combining(ch))


def _is_rtl(blocks: list["Block"]) -> bool:
    text = "".join(b.text for b in blocks)
    return len(_HEBREW.findall(text)) >= len(_LATIN.findall(text))


def _page_lines(blocks: list["Block"], index: dict[int, int], turn) -> list[_Line]:
    """The page's lines, as they lie when the page is read (``turn``: the turn it was read in and its size), in a
    frame that reads left to right: a right-to-left page is mirrored."""
    rtl = _is_rtl(blocks)
    out: list[_Line] = []
    for block in blocks:
        for line, text in zip(block.lines, block.text.split("\n")):
            x0, y0, x1, y1 = line.bbox if turn is None else _turned(line.bbox, *turn)
            start, end = (-x1, -x0) if rtl else (x0, x1)
            # A late note label must not turn the first line of a paragraph into a list item.
            layout = line._before_note if line._before_note is not None else text
            out.append(_Line(_bare(layout), start, end, y0, y1, index[id(block)], block.page, typed=block.source == "text_layer",
                             rows="ocr_rows" in block.flags, shown=text))
    _straighten(out)
    return out


def _straighten(lines: list[_Line]) -> None:
    """Take a small turn of the page out of the boxes. On a turned page the box of a long line is taller than its text,
    and its middle lies higher or lower than that of a short line right below it."""
    some = [line for line in lines if len(line.text) >= SIZED]  # a shorter one may have no tall letter
    thin = max(min((line.bottom - line.top for line in some), default=0.0), 0.01)
    slopes = sorted(((b.bottom - b.top) - (a.bottom - a.top)) / (b.width - a.width) for i, one in enumerate(some)
                    for other in some[i + 1:i + 5] for a, b in [sorted((one, other), key=lambda line: line.width)]
                    if b.width - a.width > 8 * thin)
    if not slopes or not MIN_SLOPE < slopes[len(slopes) // 2] < MAX_SLOPE:
        return
    slope = slopes[len(slopes) // 2]
    text = max(sorted(line.bottom - line.top - slope * line.width for line in lines)[len(lines) // 2], thin / 2)

    def steps(turn: float) -> float:
        """How well the lines lie one under another, each at least a line's height below the one before."""
        middles = [line.middle - turn * (line.start + line.end) / 2 for line in lines]
        return sum(min(max(b - a, 0.0), 1.5 * text) for a, b in zip(middles, middles[1:]))

    best = max((0.0, slope, -slope), key=steps)
    if not best:
        return
    for line in lines:
        middle, height = line.middle - best * (line.start + line.end) / 2, max(line.bottom - line.top - slope * line.width, text / 2)
        line.start, line.end = line.start + best * line.middle, line.end + best * line.middle
        line.top, line.bottom = middle - height / 2, middle + height / 2


def _turned(box, degrees: int, size: tuple[float, float]) -> list[float]:
    """A box of the page as the record keeps it, on the page as it was read (the opposite of ``box_before_turn``)."""
    width, height = size
    return box_before_turn(box, (360 - degrees) % 360, (height, width) if degrees % 180 else (width, height))


def _below(a: _Line, b: _Line) -> bool:
    """Whether ``b`` lies below ``a`` in the same column."""
    overlap = min(a.end, b.end) - max(a.start, b.start)
    return b.middle > a.middle and overlap >= OVERLAP * min(a.width, b.width)


def _runs(lines: list[_Line]) -> None:
    """Number the runs of lines that follow each other down one column."""
    run = 0
    for i, line in enumerate(lines):
        if i and not _below(lines[i - 1], line):
            run += 1
        line.run = run


def _measure(lines: list[_Line]) -> None:
    """For each line its size, the usual pitch around it, and whether it is a full line of running text."""
    runs: dict[int, list[_Line]] = {}
    for line in lines:
        runs.setdefault(line.run, []).append(line)
    for run in runs.values():
        steps = [b.middle - a.middle for a, b in zip(run, run[1:])]
        for i, line in enumerate(run):
            line.size = max(min([line.bottom - line.top, *steps[max(0, i - 1):i + 1]]), 0.01)
            near = sorted(steps[max(0, i - NEAR):i + NEAR])
            line.pitch = near[(len(near) - 1) // 3] if near else None  # the smaller steps: the lines inside a paragraph
    # A line with no tall or deep letter has a lower box than the lines around it, though its type is as large: its size
    # is at least LOW of its column's usual one, and its letters' width is measured in the usual size. Otherwise its
    # letters would look spread apart, and the next line too far below it.
    heights = {key: statistics.median(line.size for line in run if len(line.text) >= SHORTEST)
               for key, run in runs.items() if sum(len(line.text) >= SHORTEST for line in run) >= USUAL}
    for line in lines:
        if line.run in heights:
            line.size = max(line.size, LOW * heights[line.run])
    spread = {id(line): line.width / line.letters / heights.get(line.run, line.size) for line in lines}
    pages: dict[int | None, list[float]] = {}
    for line in lines:
        if len(line.text) >= SHORTEST:
            pages.setdefault(line.page, []).append(spread[id(line)])
    usual = {page: sorted(letters)[(len(letters) - 1) // 3] for page, letters in pages.items()}
    for line in lines:
        line.plain = not (line.rows or _row(line.text) or _LEADER.search(line.text)
                          or (len(line.text) >= SHORTEST and spread[id(line)] > SPREAD * usual[line.page]))
    for run in runs.values():
        firsts = [_first_word(line.text) for line in run]
        for k, (a, b) in enumerate(zip(run, run[1:])):
            if not firsts[k] or firsts[k] != firsts[k + 1]:
                continue
            # Rows that start alike: a form, a table, a list, a refrain. Two long lines of running text may start with
            # one word by chance ("של", "על"); three in a row, or two short ones, do not.
            third = (k + 2 < len(run) and firsts[k + 2] == firsts[k]) or (k > 0 and firsts[k - 1] == firsts[k])
            if third or len(a.text) < LONG or len(b.text) < LONG:
                a.plain = b.plain = False
    # The line read after the last line of a column: the top of the next column, where its sentence may go on.
    after = {id(a): b for a, b in zip(lines, lines[1:]) if a.run != b.run}
    for run in runs.values():
        for i, line in enumerate(run):
            if line.plain and len(line.text) >= SHORTEST:
                line.prose, line.solid = _full(run, i, after)


def _first_word(text: str) -> str:
    words = text.split()
    word = _TOKEN_EDGE.sub("", words[0]) if words else ""
    return word if len(word) > 1 else ""


def _full(run: list[_Line], i: int, after: dict | None = None) -> tuple[bool, bool]:
    """Whether line ``i`` runs to the far edge of a column of running text (other lines near it do too), and whether
    most lines of the column do."""
    line = run[i]
    here = range(max(0, i - NEAR), min(len(run), i + NEAR + 1))
    column = [j for j in here if run[j].plain and len(run[j].text) >= SHORTEST and abs(run[j].start - line.start) <= INDENT * line.size]
    far = _far_edge([run[j] for j in column])
    if far is None:
        return False, False
    full = [j for j in column if _reaches(run, j, far, after)]
    if i not in full:
        return False, False
    solid = len(full) >= FULL_LINES and len(full) >= FULL_SHARE * len(column)
    return solid or len(line.text) >= 0.75 * LONG and sum(len(run[j].text) >= LONG for j in full) >= 2, solid


def _far_edge(column: list[_Line]) -> float | None:
    """Where the column's lines end at most. One line alone that runs on past the others does not say."""
    ends = sorted((line.end for line in column), reverse=True)
    if len(ends) < 2:
        return None
    return ends[0] if len(ends) == 2 or ends[0] - ends[1] <= INDENT * column[0].size else ends[1]


def _reaches(run: list[_Line], i: int, far: float, after: dict | None = None) -> bool:
    """Whether the line runs to the far edge, or stops short only because the next word did not fit. The next word of a
    column's last line is the first one of the line read after it (``after``)."""
    line = run[i]
    short = far - line.end
    if short <= EDGE * line.size:
        return True
    following = run[i + 1] if i + 1 < len(run) else (after or {}).get(id(line))
    words = following.text.split() if following is not None else []
    return bool(words) and short <= FIT * (len(words[0]) + 1) * line.width / line.letters


def _row(text: str) -> bool:
    """A line of figures: the row of a table that OCR read as text, whose columns are not told apart."""
    words = text.split()
    counted = sum(1 for word in words if any(ch.isdigit() for ch in word))
    return counted >= NUMBERS and 3 * counted >= len(words)


def _finished(text: str) -> bool:
    return bool(_END_OF_SENTENCE.search(text))


def _same_size(a: _Line, b: _Line) -> bool:
    """Whether two lines are set in one size, as far as their boxes say: a short line may have no tall letter."""
    if min(a.width, b.width, a.bottom - a.top, b.bottom - b.top) <= 0:
        return False
    if min(len(a.text), len(b.text)) < SIZED:
        return b.bottom - b.top <= 1.5 * SAME_SIZE * (a.bottom - a.top)
    taller = (b.bottom - b.top) / (a.bottom - a.top)
    wider = (b.width / b.letters) / (a.width / a.letters)  # letters as wide are of one size, whatever the boxes' heights
    return max(wider, 1 / wider) <= SPREAD and not (taller > SAME_SIZE and wider > WIDER or 1 / taller > SAME_SIZE and 1 / wider > WIDER)


def _start_alike(lines: list[_Line], i: int) -> bool:
    """Whether the line after ``i`` starts where a paragraph that line ``i`` belongs to goes on."""
    a, b = lines[i], lines[i + 1]
    inset = a.start - b.start  # how much further in the first one starts
    if abs(inset) <= ALIKE * a.size:
        return True
    if inset > 0:  # the first line of a paragraph, when the line after the next starts as the next does
        after = lines[i + 2] if i + 2 < len(lines) and lines[i + 2].run == b.run else None
        before = lines[i - 1] if i and lines[i - 1].run == a.run else None
        others = [o for o in (before, after) if o is not None and abs(o.start - b.start) <= ALIKE * a.size]
        return inset <= INDENT * a.size and bool(others)
    return -inset <= INDENT * a.size and bool(_MARKER.match(a.text))  # a list item's lines start after its marker


def _runs_on(lines: list[_Line], i: int) -> bool:
    """Whether line ``i`` and the next one are lines of one paragraph, in one column."""
    a, b = lines[i], lines[i + 1]
    figures = _row(b.text)
    if not a.prose or b.rows or _MARKER.match(b.text) and not _wrapped(lines, i) or _LEADER.search(b.text):
        return False
    if figures and not (a.typed and a.solid and not _finished(a.text)) or not b.plain and not figures:
        return False  # a line of running text may hold three dates or section numbers; then the line above it is open
    if _FIELD.match(a.text) and _FIELD.match(b.text) or _NUMBER_END.search(a.text) and _NUMBER_END.search(b.text):
        return False  # two rows of a form; two entries of a table of contents or a price list
    if _finished(a.text) and not b.prose and (not _finished(b.text) or b.text.rstrip(_MARKS + " ").endswith(":")):
        return False  # a heading, or the line over the signatures, under a paragraph whose last line happens to be full
    if _finished(a.text) and _finished(b.text) and b.prose and _third_entry(lines, i) or _NUMBERED.match(a.text) and _NUMBERED.match(b.text):
        return False  # lines that each end a sentence or start with a number: entries
    step = b.middle - a.middle
    apart = LOOSE if a.solid else WIDE if len(a.text) >= 2 * LONG else TIGHT
    return step <= min(GAP * a.pitch, apart * a.size) and _same_size(a, b) and _start_alike(lines, i)


def _wrapped(lines: list[_Line], i: int) -> bool:
    """Whether what starts the line after ``i`` as a list's marker does ("– ", "12) ", "2.5 ") only came to the start of a
    line in running text: line ``i`` is full and ends no sentence and no lead-in (":"), and no line near it starts so."""
    a = lines[i]
    if not a.prose or _finished(a.text) or a.text.rstrip(_MARKS + " ").endswith(":"):
        return False
    near = [line for line in lines[max(0, i - MARKER_NEAR):i + 2 + MARKER_NEAR] if line.run == a.run]
    return sum(1 for line in near if _MARKER.match(line.text)) == 1


def _third_entry(lines: list[_Line], i: int) -> bool:
    """Whether the lines around ``i`` and the next, both full and each ending a sentence, have a third such line beside
    them: one sentence to a line, as entries are. Two full lines of a paragraph may end sentences by chance."""
    beside = [lines[k] for k in (i - 1, i + 2) if 0 <= k < len(lines) and lines[k].run == lines[i].run]
    return any(_finished(line.text) for line in beside)


def _carries_on(a: _Line, b: _Line) -> bool:
    """Whether the sentence of ``a``, the last line of a column or a page, goes on in ``b``, the first line of the
    next: both are full lines of running text, ``a`` ends no sentence, and the columns are about as wide."""
    if not a.prose or not b.prose or _finished(a.text) or _MARKER.match(b.text):
        return False
    if a.page == b.page and b.middle > a.middle:
        return False  # not the top of another column
    letters = (b.width / b.letters) / (a.width / a.letters)
    return _same_size(a, b) and max(letters, 1 / letters) <= SAME_SIZE and abs(a.width - b.width) <= INDENT * a.size


def _goes_on(lines: list[_Line], i: int) -> bool:
    """Whether line ``i``, the last of a column, ends no sentence or runs to the column's edge, and the next column starts
    with no first-line indent: what the reader does not join (the two are not alike enough, or a sentence ends right at
    the end of the column) still gets no empty line between them. A paragraph that starts a column is indented."""
    a, b = lines[i], lines[i + 1]
    c = lines[i + 2] if i + 2 < len(lines) else None
    if a.run == b.run or c is None or c.run != b.run or not a.plain or len(a.text) < SHORTEST:
        return False
    if _finished(a.text) and not (a.prose and _indented(lines, {a.run, b.run})) or _MARKER.match(b.text) or not b.plain:
        return False
    return abs(b.start - c.start) <= ALIKE * b.size


def _indented(lines: list[_Line], runs: set[int]) -> bool:
    """Whether paragraphs in these columns start with a first-line indent: then one that starts a column does too."""
    return any(a.run in runs and b.run == a.run and ALIKE * a.size < a.start - b.start <= INDENT * a.size
               for a, b in zip(lines, lines[1:]))


def _indented_columns(lines: list[_Line]) -> dict[int, set[int]]:
    """The columns whose paragraphs all open with one first-line indent, by run, each with the places of its opening lines.

    Everything must fit: at least ``OPENINGS`` lines start further in, by one measure, the first line of the column among them; every
    other line starts at the column's edge; no two opening lines follow each other; an opening line is long and ends no
    sentence; and the line before one ends a sentence, as does the column's last line. No line is a row, a list item or a
    field. The lines of such a paragraph (or a stanza) stand together though they are not joined to one line."""
    runs: dict[int, list[int]] = {}
    for i, line in enumerate(lines):
        runs.setdefault(line.run, []).append(i)
    out: dict[int, set[int]] = {}
    for run, places in runs.items():
        if places != list(range(places[0], places[0] + len(places))):
            continue  # something else is read between its lines
        edge = min(lines[i].start for i in places)
        size = statistics.median(lines[i].size for i in places)
        inset = {i: lines[i].start - edge for i in places if lines[i].start - edge > ALIKE * size}
        opening = set(inset)
        if (len(opening) < OPENINGS or places[0] not in opening or max(inset.values()) > INDENT * size
                or max(inset.values()) - min(inset.values()) > ALIKE * size or any(i + 1 in opening for i in opening)):
            continue
        if any(not lines[i].plain or _MARKER.match(lines[i].text) or _FIELD.match(lines[i].text) for i in places):
            continue
        if any(len(lines[i].text) < SHORTEST or _finished(lines[i].text) for i in opening):
            continue
        if all(_finished(lines[i].text) for i in places if i + 1 in opening or i == places[-1]):
            out[run] = opening
    return out


def _relations(lines: list[_Line], columns: dict[int, set[int]] | None = None) -> list[str]:
    """For each pair of neighbouring lines: "join" (one paragraph), "keep" (the next line follows on its
    own line), or "break" (an empty line between them). ``columns``: what ``_indented_columns`` found."""
    columns = columns or {}
    out = []
    for i, (a, b) in enumerate(zip(lines, lines[1:])):
        out.append("join" if (_runs_on(lines, i) if a.run == b.run else _carries_on(a, b)) else "keep")
    i = 0
    while i < len(out):
        j = i
        while j < len(out) and out[j] == "join":
            j += 1
        for first, last in _parts(lines, i, j) if j > i and not _reads_on(lines[i:j + 1]) else ():
            if not _belongs(lines[first:last + 1]):
                out[first:last] = ["keep"] * (last - first)
            if last < j:
                out[last] = "keep"
        i = j + 1
    listed = bool(lines) and bool(_MARKER.match(lines[0].text))  # the line before is in a list
    for i, (a, b) in enumerate(zip(lines, lines[1:])):
        marker = bool(_MARKER.match(b.text))
        if out[i] == "join":
            continue
        joined = "join" in out[max(0, i - 1):i + 2]  # a paragraph ends or starts here
        far = a.run == b.run and a.pitch is not None and b.middle - a.middle > 1.25 * GAP * a.pitch
        if b.run in columns:
            if i + 1 in columns[b.run]:
                out[i] = "break"  # a paragraph opens
                continue
            joined = False  # the lines of one paragraph stand together
        if (far or joined and not (listed and marker)) and not _goes_on(lines, i):
            out[i] = "break"
        listed = marker
    return out


def _unfinished(a: _Line, b: _Line) -> bool:
    """Whether the words of ``a`` cannot end there: it stops at a comma or at a word that needs the next one ("של", "or"),
    or ``b`` closes a bracket that ``a`` opened."""
    text = a.text.rstrip(_MARKS + " ")
    if text.endswith(",") or a.text.count("(") > a.text.count(")") and b.text.count(")") > b.text.count("("):
        return True
    words = text.split()
    return bool(words) and _TOKEN_EDGE.sub("", words[-1]).lower() in _OPEN_WORDS and words[-1][-1:].isalpha()


def _parts(lines: list[_Line], i: int, j: int) -> list[tuple[int, int]]:
    """Lines ``i`` to ``j``, parted after each one that ends a sentence or a lead-in (":"): what stands under such a line may
    be a new paragraph, or the first of some entries that have no marker. A colon in an open bracket ("(להלן:") leads into nothing."""
    ends = [k for k in range(i, j) if _finished(lines[k].text) and not lines[k].text.count("(") > lines[k].text.count(")")]
    return list(zip([i, *(k + 1 for k in ends)], [*ends, j]))


def _belongs(lines: list[_Line]) -> bool:
    """Whether joined lines of a PDF's text layer are one paragraph though no mark in them says so (``_reads_on``): the first
    one starts a list item, or each of them is left unfinished (``_unfinished``). Many items and short paragraphs hold no stop."""
    return all(line.typed for line in lines) and bool(_MARKER.match(lines[0].text) or all(map(_unfinished, lines, lines[1:])))


def _reads_on(lines: list[_Line]) -> bool:
    """Whether joined lines read as running text: a mark inside one of them with more words after it, and a sentence that
    ends inside a line or with the last one. Entries of one length (a list, an agenda, verse, the rows of a table) lie like
    a paragraph, but don't read like one."""
    texts = [_OPENING.sub("", _MARKER.sub("", line.text)) for line in lines]
    return any(_INSIDE.search(text) for text in texts) and (_finished(texts[-1]) or any(_STOP_INSIDE.search(text) for text in texts))


def _vocabulary(lines: list[_Line]) -> set[str]:
    words: set[str] = set()
    for line in lines:
        for token in line.text.split():
            token = _TOKEN_EDGE.sub("", token)
            if token:
                words.add(token)
    return words


def _hyphenated(first: str, second: str, words: set[str]) -> tuple[str, str]:
    """``first`` as it stands before ``second`` on one line, and what comes between them: nothing after a hyphen, which is
    dropped only when the word without it is written elsewhere and the word with it is not, pointed or not (``words``: bare)."""
    found = _HYPHEN.search(first)
    if found is None:
        return first, " "
    after, before = _bare(second).split(), _bare(first[:found.start(2)]).split()
    word = _TOKEN_EDGE.sub("", after[0]) if after else ""
    head = _TOKEN_EDGE.sub("", before[-1]) if before else ""
    hyphen = found.group(2)
    if hyphen == "\u00ad":
        return first[:found.start(2)], ""  # a soft hyphen only marks where a word may be split
    # The hyphen is the line's last character: a mark after it, or any other doubt, keeps it.
    if (hyphen in "-\u2010\u2011" and found.end() == found.end(2) and head and word
            and head + word in words and head + hyphen + word not in words and head + "-" + word not in words):
        return first[:found.start(2)], ""
    return first, ""


def _paragraph_text(lines: list[_Line], kinds: list[str], words: set[str]) -> str:
    out: list[str] = []
    for line, after, kind in zip(lines, lines[1:], kinds):
        out += (line.shown, "\n") if kind == "keep" else _hyphenated(line.shown, after.shown, words)
    return "".join(out) + lines[-1].shown


def paragraphs(blocks: list["Block"], turns: dict | None = None) -> list[tuple["Block", bool]]:
    """The blocks to show, with the lines of running text that OCR read joined into paragraphs.

    Each entry is a block and whether it is a new one made of joined lines. Other blocks come back as they are,
    and no block of ``blocks`` is changed. ``turns``: for a page that was read after a turn, the degrees and the
    page's size."""
    order = {id(block): i for i, block in enumerate(blocks)}
    out: list[tuple[Block, bool]] = []
    i = 0
    while i < len(blocks):
        if not _eligible(blocks[i]):
            out.append((blocks[i], False))
            i += 1
            continue
        j = i
        while j < len(blocks) and _eligible(blocks[j]):
            j += 1
        out.extend(_segment(blocks[i:j], order, turns or {}))
        i = j
    return out


# A bare digit can be a transcript line number. Require punctuation or a
# dotted path, and another independently read item of the same form.
_ITEM = re.compile(r"\((?:[1-9][0-9]?|[א-ת])\)|(?:[א-ת]|[1-9][0-9]?)[.)]|[1-9][0-9]?(?:\.[0-9]{1,2}){1,3}\.?")
_LETTERS = "אבגדהוזחטיכלמנסעפצקרשת"


def _item_parts(text: str) -> tuple[str, int] | None:
    """The marker's form (including the parent in a nested list) and last index."""
    if not _ITEM.fullmatch(text):
        return None
    stem, _, last = text.strip("().").rpartition(".")
    if stem:
        return stem + ".", int(last)
    form = "()" if text.startswith("(") else text[-1]
    if last.isascii():
        return form, int(last)
    if last in _LETTERS:
        return "א" + form, _LETTERS.index(last)
    return None


def _same_item(a: _Line, b: _Line) -> bool:
    """A short marker at the right of a Hebrew line, on the same baseline."""
    height, body = a.bottom - a.top, b.bottom - b.top
    return (0 < 0.55 * body <= height <= 1.35 * body and 0 < a.width <= 7 * height
            and 0 < b.start - a.end <= 3.5 * body and b.width >= 6 * body
            and abs(a.middle - b.middle) <= 0.32 * min(height, body)
            and bool(re.match(r'["״(]?[א-ת]{2}', b.text)) and len(_HEBREW.findall(b.text)) >= 7
            and not (_LEADER.search(b.text) or _FIELD.match(b.text) or _NUMBER_END.search(b.text)
                     or "|" in b.text or "₪" in b.text))


def _detached_items(lines: list[_Line], relations: list[str], blocks: dict[int, "Block"]) -> set[int]:
    """Pair already consecutive readings only at a repeated list edge.

    Require two aligned items with successive indices. Their sequence can
    veto a join but never supplies any text. Decline crowded pages and rows
    with another possible reading, such as a neighbouring column of votes.
    """
    candidates = []
    for i, (a, b) in enumerate(zip(lines, lines[1:])):
        if a.typed or a.rows or len(a.shown) > 12 or a.start >= 0 or a.shown != a.text:
            continue
        marker = _item_parts(a.text)
        if not marker:
            continue
        if (a.page is None or a.page != b.page or b.typed or b.rows or relations[i] == "join"
                or (i and relations[i - 1] == "join") or not _same_item(a, b)
                or any(blocks[item.block].note_refs or blocks[item.block].role != "body" for item in (a, b))):
            continue
        candidates.append((i, a, b, *marker))
    if len(candidates) < 2:
        return set()

    pages: dict[int | None, list[_Line]] = {}
    for line in lines:
        pages.setdefault(line.page, []).append(line)

    def clear(a: _Line, b: _Line) -> bool:
        page = pages[a.page]
        return len(page) <= 150 and not any(other is not a and other is not b and other.top <= b.middle <= other.bottom
                                            for other in page)

    joins: set[int] = set()
    for n, (i, a, b, family, value) in enumerate(candidates):
        for j, c, d, other, number in candidates[n + 1:n + 5]:
            if j - i > 14 or c.page != a.page:
                break
            h = min(b.bottom - b.top, d.bottom - d.top)
            if (family == other and number == value + 1 and 1.1 * h < c.middle - a.middle < 22 * h
                    and abs(c.start - a.start) <= h and abs(d.start - b.start) <= h and clear(a, b) and clear(c, d)):
                joins.update((i, j))
                break
    return joins


def _segment(blocks: list["Block"], order: dict[int, int], turns: dict) -> list[tuple["Block", bool]]:
    """One stretch of neighbouring OCR text blocks, which may run over several pages."""
    pages: dict[int | None, list] = {}
    for block in blocks:
        pages.setdefault(block.page, []).append(block)
    lines: list[_Line] = []
    for page, group in pages.items():
        found = _page_lines(group, order, turns.get(page))
        if sum(1 for line in found if line.width < line.bottom - line.top) * 2 > len(found):
            # Most lines stand on end: the boxes say nothing about paragraphs.
            return [(block, False) for block in blocks]
        _runs(found)
        lines.extend(found)
    lines.sort(key=lambda line: line.block)  # stable: the blocks' own order, each block's lines in order
    ids: dict[tuple[int | None, int], int] = {}
    for line in lines:
        line.run = ids.setdefault((line.page, line.run), len(ids))
    _measure(lines)
    columns = _indented_columns(lines)
    relations = _relations(lines, columns)
    by_index = {order[id(block)]: block for block in blocks}
    detached = _detached_items(lines, relations, by_index)
    grouped = "join" in relations or bool(columns)
    if not grouped:
        if not detached:
            return [(block, False) for block in blocks]
        # Keep the original block boundaries except at the confirmed spaces.
        relations = ["keep" if a.block == b.block else "break" for a, b in zip(lines, lines[1:])]
    for i in detached:
        relations[i] = "join"
    words = _vocabulary(lines)
    out: list[tuple[Block, bool]] = []
    start = 0
    for k in range(1, len(lines) + 1):
        if k == len(lines) or relations[k - 1] == "break" or lines[k].page != lines[k - 1].page and relations[k - 1] != "join":
            first = by_index[lines[start].block]
            if not grouped and not any(i in detached for i in range(start, k - 1)):
                out.append((first, False))
                start = k
                continue
            block = copy.copy(first)
            block.text = _paragraph_text(lines[start:k], relations[start:k - 1], words)
            block.lines = None
            block.bbox = None
            block.flags = list(first.flags)
            out.append((block, grouped))
            start = k
    return out


def _turn_read_in(page) -> int:
    """The turn the page's blocks were read in. ``hw_page_turn_degrees`` alone says only that the handwriting route looked at the
    page in that turn: with the flag its reading was taken, and its turn can be the opposite of print's."""
    return page.signals.get("hw_page_turn_degrees" if "hw_page_turned" in page.flags else "ocr_page_turn_degrees") or 0


def view_blocks(doc, blocks: list["Block"]) -> list[tuple["Block", bool]]:
    """What the text, Markdown and Word views walk: ``paragraphs(blocks)``, or the blocks as they are when the
    document was read with ``join_paragraphs=False`` (or was not made by ``extract``)."""
    if not doc._join_paragraphs:
        return [(block, False) for block in blocks]
    turns = {page.index: (degrees, (page.width, page.height)) for page in doc.pages
             if (degrees := _turn_read_in(page)) and page.width and page.height}
    return paragraphs(list(blocks), turns)
