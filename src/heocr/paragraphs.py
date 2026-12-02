"""Paragraphs from OCR lines, for the plain-text, Markdown and Word views.

Tesseract often makes every printed line its own paragraph, or a whole column one paragraph, so the
record's blocks follow the lines of the page, not its paragraphs. The record keeps them as they are.
The views call :func:`paragraphs`, which regroups the lines of OCR text blocks from their boxes and
returns new blocks to render; nothing in the record changes. ``extract(join_paragraphs=False)``
(``--no-join-paragraphs``) leaves the lines as they are.

Two lines belong to one paragraph unless one of these holds. Everything is measured against the
neighbouring lines of the same column, so a page that is turned a little, or set in a small or a
large type, needs no setting.

- a larger gap: the lines are further apart than ``GAP`` line pitches;
- an indent: the second line starts ``INDENT`` pitches inside the first line and inside its other
  neighbours (the starting edge is the right one in Hebrew, the left one in Latin text);
- a short last line: the first line stops ``SHORT`` of the column's width before its far edge,
  unless the next line's first word would not have fitted;
- a size: a line ``LARGE`` times taller than the page's tall lines is a heading;
- a list marker starts the second line (kept on its own line, under the item before it);
- a line set in from both edges alike (centred) is a heading and stands alone;
- a line of figures (the row of a table that OCR read as text) is kept as it is, with the rows beside it.

Two or more short lines in a row are not prose (verse, an address, a form): their lines are kept,
one to a line, as printed, and so are the lines of a block flagged ``ocr_rows`` (a photo's rows of separate cells,
which the reader found). A table, a figure or any block that is not OCR text ends the paragraph.
At the end of a column or a page, a paragraph goes on in the next one only when its last line reaches
the far edge and does not end a sentence, and the next line is not a page's running head.

When a line ends with a hyphen, the next line follows it with no space. The hyphen is dropped
only in the clear cases: a soft hyphen, and a hyphen-minus when the word without it is written
somewhere else in the document and the word with it is not. A maqaf, or any other doubt, keeps it.
"""

from __future__ import annotations

import copy
import re
from dataclasses import dataclass
from statistics import median
from typing import TYPE_CHECKING

if TYPE_CHECKING:  # pragma: no cover
    from heocr.contract import Block

GAP = 1.7  # times the usual pitch near the line (the distance between line centres)
INDENT = 0.5  # pitches: a paragraph's first line starts this far inside the column's starting edge
SHORT = 0.15  # of the column's width: a line ending this far before the far edge is a paragraph's last line
LARGE = 1.3  # times the height of the page's tall lines (its 90th percentile): a heading
WINDOW = 3  # lines on each side: the neighbourhood that sets a line's starting edge and its pitch
FAR = 0.9  # the column's far edge is this share of the way up its line ends: a few long lines do not set it
CENTRED = 0.35  # a line set in from both edges by amounts this near (as a share of the larger) is centred
NUMBERS = 3  # a line with this many words that hold digits, and half of its words so, is a row of a table
OVERLAP = 0.5  # of the narrower line: two lines this much above one another are in one column
MIN_LINES = 8  # lines of a page needed to say how tall its lines usually are

_HEBREW = re.compile("[\u0590-\u05ff]")  # Hebrew letters, points and the maqaf
_LATIN = re.compile("[A-Za-z]")
_MARKS = "\u200e\u200f\u202a-\u202e\u2066-\u2069"  # direction marks: OCR puts them at line ends; never removed
_END_OF_SENTENCE = re.compile(rf"[.!?\u2026:\u05c3][\"'\u201d\u2019\u05f4)\]{_MARKS}]*\Z")  # a stop, then any closing marks
_HYPHEN = re.compile(rf"(\w)([-\u2010\u2011\u05be\u00ad])[{_MARKS}]*\Z")  # hyphen-minus, hyphens, maqaf, soft hyphen
_MARKER = re.compile(r"\A\s*(?:[\u2022\u00b7\u25cf\u25aa\u25a0\u25e6\u2023*]|[-\u2013\u2014]\s|\(?\d{1,3}(?:\.\d{1,3})*[.)]\s|\d{1,2}(?:\.\d{1,2})+\s|[\u05d0-\u05d9][.)]\s|\([\u05d0-\u05d9]\))")  # a bullet, a number, a letter
_TOKEN_EDGE = re.compile(rf"\A[\W_]+|[\W_]+\Z|[{_MARKS}]")
_INLINE_ROLES = ("body", "textbox")


@dataclass
class _Line:
    text: str
    start: float  # box edges along the reading direction: the line starts at ``start``, ends at ``end``
    end: float
    top: float
    bottom: float
    block: int
    page: int | None
    rows: bool = False
    run: int = -1  # the column run it belongs to (``_runs``)
    # Set by ``_measure``: the reference edges of its neighbours, and whether it reaches the far one.
    first: float | None = None
    last: float | None = None
    pitch: float | None = None  # the usual distance from a line to the next, near this one
    full: bool = True
    rows: bool = False  # in a block flagged ``ocr_rows``: rows of cells, kept one to a line
    centred: bool = False  # set in from both edges alike: a heading, which stands alone
    verse: bool = False  # in a stretch of lines that stop short, one after another: not prose

    @property
    def middle(self) -> float:
        return (self.top + self.bottom) / 2


def _eligible(block: "Block") -> bool:
    """OCR text with a box for each of its lines."""
    return (block.source == "ocr" and block.kind == "text" and block.role in _INLINE_ROLES and not block.label
            and bool(block.lines) and len(block.lines) == len(block.text.split("\n")))


def _is_rtl(blocks: list["Block"]) -> bool:
    text = "".join(b.text for b in blocks)
    return len(_HEBREW.findall(text)) >= len(_LATIN.findall(text))


def _page_lines(blocks: list["Block"], index: dict[int, int]) -> list[_Line]:
    """The page's lines, in a frame that reads left to right: a right-to-left page is mirrored."""
    rtl = _is_rtl(blocks)
    out: list[_Line] = []
    for block in blocks:
        for line, text in zip(block.lines, block.text.split("\n")):
            x0, y0, x1, y1 = line.bbox
            start, end = (-x1, -x0) if rtl else (x0, x1)
            out.append(_Line(text, start, end, y0, y1, index[id(block)], block.page, rows="ocr_rows" in block.flags))
    return out


def _below(a: _Line, b: _Line) -> bool:
    """Whether ``b`` lies below ``a`` in the same column."""
    overlap = min(a.end, b.end) - max(a.start, b.start)
    return b.middle > a.middle and overlap >= OVERLAP * min(a.end - a.start, b.end - b.start)


def _runs(lines: list[_Line]) -> None:
    """Number the runs of lines that follow each other down one column."""
    run = 0
    for i, line in enumerate(lines):
        if i and not _below(lines[i - 1], line):
            run += 1
        line.run = run


def _measure(lines: list[_Line]) -> None:
    """For each line, the starting edge of its neighbours and the far edge of its column, whether it reaches the
    far edge, and whether it lies in verse."""
    ends: dict[int, list[float]] = {}
    for line in lines:
        ends.setdefault(line.run, []).append(line.end)
    for i, line in enumerate(lines):
        near = [other for other in lines[max(0, i - WINDOW):i + WINDOW + 1] if other.run == line.run and other is not line]
        if len(near) < 2 or len(ends[line.run]) < 3:
            line.full = False  # no neighbours to measure against: not prose
            continue
        line.first = median(o.start for o in near)
        column = sorted(ends[line.run])
        line.last = column[int(FAR * (len(column) - 1))]  # most full lines reach it: a few long ones do not set it
    for i, line in enumerate(lines):
        near = lines[max(0, i - WINDOW):i + WINDOW + 2]
        steps = [b.middle - a.middle for a, b in zip(near, near[1:]) if a.run == b.run == line.run]
        line.pitch = median(steps) if steps else None
    for i, line in enumerate(lines):
        if line.first is None:
            continue
        nxt = lines[i + 1] if i + 1 < len(lines) and lines[i + 1].run == line.run else None
        line.full = _reaches(line, nxt)
    for line in lines:
        if line.first is not None and line.pitch is not None:
            inset, short = line.start - line.first, line.last - line.end
            line.centred = (min(inset, short) >= INDENT * line.pitch
                            and abs(inset - short) <= CENTRED * max(inset, short))
    # Two short lines in a row are not a paragraph's end followed by its next paragraph: they are verse, a list,
    # a form. A long line between short ones belongs to them.
    for i in range(len(lines) - 1):
        a, b = lines[i], lines[i + 1]
        if a.run == b.run and not a.full and not b.full:
            a.verse = b.verse = True
    for i in range(1, len(lines) - 1):
        a, line, b = lines[i - 1], lines[i], lines[i + 1]
        if line.full and a.run == line.run == b.run and a.verse and b.verse:
            line.verse = True


def _reaches(line: _Line, following: _Line | None) -> bool:
    """Whether the line runs to its column's far edge, or stops short only because the next word did not fit."""
    short = line.last - line.end
    width = line.last - line.first
    if short <= SHORT * width:
        return True
    if following is None:
        return False
    word = following.text.split()[0] if following.text.split() else ""
    room = (line.end - line.start) / max(len(line.text), 1) * (len(word) + 1)  # an average letter's width for each
    return short <= room


def _row(text: str) -> bool:
    """A line of figures: the row of a table that OCR read as text, whose columns are not told apart."""
    words = text.split()
    counted = sum(1 for word in words if any(ch.isdigit() for ch in word))
    return counted >= NUMBERS and 2 * counted >= len(words)


def _finished(text: str) -> bool:
    return bool(_END_OF_SENTENCE.search(text))


def _indented(a: _Line, b: _Line) -> bool:
    """Whether ``b`` starts further in than both ``a`` before it and its neighbours: a paragraph's first line.
    A block set in from the edge (a quotation) is not: its lines start alike."""
    if b.first is None or a.pitch is None:
        return False
    return min(b.start - a.start, b.start - b.first) >= INDENT * a.pitch


def _large(line: _Line, heights: dict) -> bool:
    usual = heights.get(line.page)  # what the page's tall lines measure
    return usual is not None and line.bottom - line.top >= LARGE * usual


def _same_row(a: _Line, b: _Line) -> bool:
    """Whether two lines of different columns lie side by side, less than a line apart."""
    return a.page == b.page and abs(b.middle - a.middle) < (a.pitch or a.bottom - a.top)


def _carries_on(a: _Line, b: _Line) -> bool:
    """Whether the sentence of ``a``, the last line of a column or a page, goes on in ``b``, the first line of the
    next: ``a`` runs to the far edge and ends no sentence, and ``b`` is not the running head of a page (a short
    line with no full stop)."""
    if a.rows or b.rows or b.centred or not a.full or a.verse or _finished(a.text) or _row(a.text) or _row(b.text) or _MARKER.match(b.text):
        return False
    if a.page == b.page and b.middle > a.middle:
        return False  # not the top of another column
    return b.full or _finished(b.text)


def _relations(lines: list[_Line], heights: dict) -> list[str]:
    """For each pair of neighbouring lines: "join" (one paragraph), "keep" (the next line follows on its
    own line), or "break" (a new paragraph)."""
    out: list[str] = []
    listed = bool(lines) and bool(_MARKER.match(lines[0].text))  # the line before is an item of a list
    for a, b in zip(lines, lines[1:]):
        big_a = _large(a, heights)
        big_b = _large(b, heights)
        marker = bool(_MARKER.match(b.text))
        if a.rows or b.rows:
            kind = "keep" if a.rows and b.rows and a.block == b.block else "break"
        elif (a.centred or b.centred) and a.run == b.run:
            kind = "keep" if a.centred and b.centred else "break"
        elif a.run != b.run:
            if not (big_a or big_b or _indented(a, b)) and _carries_on(a, b):
                kind = "join"
            elif ((not a.full and not b.full) or (_row(a.text) and _row(b.text))) and _same_row(a, b):
                kind = "keep"  # short pieces side by side: the cells of a table, the parts of a formula
            else:
                kind = "break"
        elif a.pitch is not None and b.middle - a.middle > GAP * a.pitch:
            kind = "break"
        elif big_a or big_b:
            kind = "keep" if big_a and big_b else "break"
        elif _row(a.text) or _row(b.text):
            kind = "keep" if _row(a.text) and _row(b.text) else "break"
        elif marker:
            kind = "keep" if listed else "break"
        elif a.verse and b.verse:
            kind = "keep"
        elif not a.full or (_indented(a, b) and not listed):
            kind = "break"
        else:
            kind = "join"
        listed = marker or (listed and kind != "break")
        out.append(kind)
    return out


def _vocabulary(lines: list[_Line]) -> set[str]:
    words: set[str] = set()
    for line in lines:
        for token in line.text.split():
            token = _TOKEN_EDGE.sub("", token)
            if token:
                words.add(token)
    return words


def _hyphenated(first: str, second: str, words: set[str]) -> str:
    """``first`` and ``second`` as one line: with no space after a hyphen, which is dropped only when
    the word without it is written elsewhere and the word with it is not."""
    found = _HYPHEN.search(first)
    if found is None:
        return first + " " + second
    word = second.split()[0] if second.split() else ""
    word = _TOKEN_EDGE.sub("", word)
    head = _TOKEN_EDGE.sub("", first[:found.start(2)].split()[-1]) if first[:found.start(2)].split() else ""
    hyphen = found.group(2)
    if hyphen == "\u00ad":
        return first[:found.start(2)] + second  # a soft hyphen only marks where a word may be split
    # The hyphen is the line's last character: a mark after it, or any other doubt, keeps it.
    if (hyphen in "-\u2010\u2011" and found.end() == found.end(2) and head and word
            and head + word in words and head + hyphen + word not in words and head + "-" + word not in words):
        return first[:found.start(2)] + second
    return first + second


def _paragraph_text(lines: list[_Line], kinds: list[str], words: set[str]) -> str:
    text = lines[0].text
    for line, kind in zip(lines[1:], kinds):
        text = text + "\n" + line.text if kind == "keep" else _hyphenated(text, line.text, words)
    return text


def paragraphs(blocks: list["Block"]) -> list[tuple["Block", bool]]:
    """The blocks to show, with the lines of OCR text regrouped into paragraphs.

    Each entry is a block and whether it is a regrouped paragraph. Other blocks come back as they are,
    and no block of ``blocks`` is changed."""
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
        out.extend(_segment(blocks[i:j], order))
        i = j
    return out


def _segment(blocks: list["Block"], order: dict[int, int]) -> list[tuple["Block", bool]]:
    """One stretch of neighbouring OCR text blocks, which may run over several pages."""
    pages: dict[int | None, list] = {}
    for block in blocks:
        pages.setdefault(block.page, []).append(block)
    lines: list[_Line] = []
    pitches: list[float] = []
    heights: dict[int | None, float | None] = {}
    for page, group in pages.items():
        found = _page_lines(group, order)
        _runs(found)
        pitch = [b.middle - a.middle for a, b in zip(found, found[1:]) if a.run == b.run]
        height = [line.bottom - line.top for line in found]
        pitches.extend(pitch)
        heights[page] = sorted(height)[int(0.9 * len(height))] if len(height) >= MIN_LINES else None
        if sum(1 for line in found if line.end - line.start < line.bottom - line.top) * 2 > len(found):
            # Most lines stand on end: the page is turned, and the boxes say nothing about paragraphs.
            return [(block, False) for block in blocks]
        lines.extend(found)
    if len(pitches) < 2:
        return [(block, False) for block in blocks]
    lines.sort(key=lambda line: line.block)  # stable: the blocks' own order, each block's lines in order
    ids: dict[tuple[int | None, int], int] = {}
    for line in lines:
        line.run = ids.setdefault((line.page, line.run), len(ids))
    _measure(lines)
    relations = _relations(lines, heights)
    words = _vocabulary(lines)
    by_index = {order[id(block)]: block for block in blocks}
    out: list[tuple[Block, bool]] = []
    start = 0
    for k in range(1, len(lines) + 1):
        if k == len(lines) or relations[k - 1] == "break":
            first = by_index[lines[start].block]
            block = copy.copy(first)
            block.text = _paragraph_text(lines[start:k], relations[start:k - 1], words)
            block.lines = None
            block.bbox = None
            block.flags = list(first.flags)
            out.append((block, True))
            start = k
    return out


def view_blocks(doc, blocks: list["Block"]) -> list[tuple["Block", bool]]:
    """What the text, Markdown and Word views walk: ``paragraphs(blocks)``, or the blocks as they are when the
    document was read with ``join_paragraphs=False`` (or was not made by ``extract``)."""
    if doc._join_paragraphs:
        return paragraphs(list(blocks))
    return [(block, False) for block in blocks]
