"""Rows of an unruled table on a page read by OCR.

Tesseract reads a page block by block. On an unruled table (amounts, dates and codes in columns, with
no rulings for ``ocrtables`` to find) each column can be a block of its own, so the table came out
column by column: every cell of the first column, then every cell of the next. Its words and numbers
were there, in an order no reader of the page would follow.

This module uses geometry and the OCR readings to find these tables and return their cells in rows.

- **Pieces.** The page's words are cut into pieces at column gaps (``COLUMN_GAP_HEIGHTS`` line heights,
  at least ``COLUMN_GAP_MIN_PT``), each keeping Tesseract's word order.
- **Rows.** A Tesseract line's pieces stay in one row. A line joins the row it overlaps most, when that
  overlap is at least ``SAME_ROW`` of the smaller height.
- **Runs.** At least ``MIN_ROWS`` consecutive rows, each with two pieces or more, each piece short
  (``MAX_CELL_WORDS`` words: prose in columns has longer lines), each row close to the one before
  (``NEAR`` line heights; ``NEAR_AMOUNTS`` where both rows are a label and its amounts).
  A row of column names (``_names``) can stand that far above such rows.
- **Read apart.** A run is a table only when Tesseract read it apart: at least ``SPLIT_ROWS`` of its rows
  are made of two Tesseract lines or more. A table Tesseract read row by row keeps its order.
- **Columns.** The run's gutters, strips free of ink in every row, at least ``GUTTER_HEIGHTS`` line
  heights wide. A row that puts two pieces in one column makes the run unstable, and it is left as
  Tesseract read it.
- **Lines of one cell** (``cell_lines``, photos read piece by piece). A row with a single short piece
  that stands under a cell of the row above, one line gap away, is the next line of that cell, not a row
  of its own: the line gaps of a run fall in two groups (a line gap inside a cell, and the larger gap
  between rows), and a line is joined only when its gap is in the smaller group, it leaves a column
  empty, and it continues a column the row already has. A run whose gaps do not fall in two groups
  keeps one row to a line.
- **Every word once.** A number Tesseract split over two blocks, and read again whole, can give the same
  reading twice; the repeat is dropped (``duplicates``). A line cut across the table's edge would lose
  words, so such a table is left as read.
"""

from __future__ import annotations

import bisect
from itertools import groupby
import math
import re
import statistics
from dataclasses import dataclass, field, replace
from typing import Any

from heocr.ocr.tesseract import OcrLine, OcrWord

COLUMN_GAP_HEIGHTS = 2.5
COLUMN_GAP_MIN_PT = 24.0
MIN_ROWS = 3
MAX_CELL_WORDS = 4
TALL = 2.0  # line heights: a taller piece is no cell
LONG_CELL_WORDS = 9  # with ``cell_lines``, one cell of a row of three or more can be a longer label
NEAR = 1.5  # line heights between one row's bottom and the next row's top ...
NEAR_AMOUNTS = 3.5  # ... and between two rows of a label and its amounts, as a form's list of charges has them
SAME_ROW = 0.5  # two pieces are one row when their vertical overlap is at least this share of the smaller
# A gutter, free of ink in every row of the run, is at least this many line heights wide. It can be
# narrower than a column gap: two date columns side by side are a line height apart, and Tesseract
# already reads them as lines of their own.
GUTTER_HEIGHTS = 0.8
GUTTER_NARROW = 0.5  # photos: the narrowest strip between two columns that tilt
SIDE_GAP = 2.0  # line heights: a free strip this wide between two parts of the page can cut them apart
SIDE_WIDEST = 0.5  # pieces wider than this share of the page are not counted in finding a strip (a heading over both)
SIDE_CROSSED = 0.03  # at most this share of the pieces may cross the strip
SIDE_ALIGNED = 0.3  # line heights: rows of two sides at this height are one row
SIDE_DRIFT = 0.1  # the two halves of one table have the same row pitch, give or take this much
SIDE_ANCHORS = 3  # rows at the start and the end of the larger part tried as the smaller part's first and last row
SIDE_ROWS = 4  # rows each part of the page has, at least
SIDE_MATCHING = 0.6  # parts are tables of their own when at most this share of the smaller part's rows has a counterpart in the other
DIVIDER = 0.8  # a vertical rule this share of the text's height, with the text on both sides of it, stands between two page columns ...
DIVIDER_MATCHING = 0.75  # ... when at most this share of their rows are level: those of a table in two columns all are
VERSE_ROWS = 8  # ... or, rows level or not, when each side has this many rows at least ...
VERSE_WORDS = 3  # ... whose pieces are mostly phrases (two words of letters or more, no figure), this many words in the middle one ...
VERSE_SHARE = 0.8  # ... this share of them: columns of verse are set on one leading, and a table is not phrases on both sides
VERSE_GUTTER = 0.5  # line heights: with no rule, a strip of bare paper this wide, that hardly a piece crosses, divides them ...
VERSE_EDGE, VERSE_STRAIGHT = 0.7, 0.6  # ... when this share of each side's lines begins within this many line heights of one straight edge
VERSE_GUTTER_SHARE = 0.7  # ... and this share of their pieces are phrases: the straight edges say more, and verse has lines of a word
VERSE_LEVEL = 0.55  # ... and this share of the shorter side's rows stands level with the other's: one leading; notes beside running text don't
SIDE_LABELLED = 1 / 3  # scans: ... and at least this share of each part's rows is a label with its amounts
SIDE_GAP_TEXT = 1.0  # scans: a strip this wide is enough between two page columns with running text in each
SIDE_TEXT_WORDS = 6  # a line of running text has this many words ...
SIDE_TEXT_WIDE = 0.6  # ... and is this share of its side's width, at least
SIDE_TEXT_LINES = 3  # such lines in both sides together, and one in each
LEAN_MOST = 0.3  # columns lean at most this much (sideways per unit down) on a tilted photo
LEAN_STEPS = 30
LINE_GAP_SPREAD = 1.35  # the larger gaps of a run are this many times the smaller ones (medians), or no line is joined
LINE_GAP_MOST = 1.8  # line heights: a gap between two lines of one cell is at most this (centre to centre)
LINES_IN_CELL = 6  # a cell goes on over at most this many lines
LINE_GAPS_PER_ROW = 2  # joined lines are at most this many times the number of row gaps
SPLIT_ROWS = 0.5  # at least this share of a run's rows is made of two Tesseract lines or more
LEFTOVER_CHARS = 3  # at most this many characters left over inside a number's box
DUPLICATE_OVERLAP = 0.9  # a piece whose text is in another's, with this share of its box inside the other's, is that piece again
_POINTED = re.compile(r"[א-ת][\u05b0-\u05bb\u05c7]")
_AMOUNT = re.compile(r"[₪$€+−-]?\s*\d[\d.,:/−–-]*\s*[%₪$€]?")
_LIST_NUMBER = re.compile(r"^\s*(?:\((\d{1,4})\)|(\d{1,4})[.)])\s+[^\W\d_]")
_HEBREW_FINALS = str.maketrans("ךםןףץ", "כמנפצ")


@dataclass
class Piece:
    """Consecutive words of one OCR line with no column gap between them."""

    line: OcrLine
    words: list[OcrWord]

    @property
    def bbox(self) -> list[float]:
        return [min(w.bbox[0] for w in self.words), min(w.bbox[1] for w in self.words),
                max(w.bbox[2] for w in self.words), max(w.bbox[3] for w in self.words)]

    @property
    def text(self) -> str:
        return " ".join(w.text for w in self.words)


@dataclass
class TableRows:
    """A table found in an OCR result: its rows of cells (in reading order), and the lines it took."""

    rows: list[list[list[Piece]]]  # row -> cell -> pieces (a cell can be empty)
    lines: list[OcrLine] = field(default_factory=list)  # the lines it took
    duplicates: int = 0  # pieces given twice (same text, same box), dropped
    column: tuple[float, float] | None = None  # from where to where, in pixels, the column of a scanned page goes that it stands in
    horizontal_rules: bool = False
    header_rows: int = 0
    spans: dict[tuple[int, int], int] = field(default_factory=dict)
    leading_form_words: set[int] = field(default_factory=set)  # form rows cut from the start of this run
    row_major: bool = False
    closed: bool = False  # ruling lines close off each of its cells (``heocr.ocr.ruledcells``)
    taken: set[int] = field(default_factory=set)  # of the lines found on the page, those in its cells
    wrapped_body: bool = False
    detector_score: float | None = None  # found by the scan-table detector (``heocr.pdf.scantables``), how sure
    cell_boxes: list[list[list[float]]] | None = None  # pixels: each cell's place, where the table's grid is known
    detector_box: list[float] | None = None  # pixels: the detector's box of it
    link_signature: Any = None  # its ink, for the link head (heocr.pdf.scanlinks), when it is near the top or bottom of the page
    rowspans: dict[tuple[int, int], int] = field(default_factory=dict)

    @property
    def bbox(self) -> list[float]:
        boxes = [p.bbox for row in self.rows for cell in row for p in cell]
        return [min(b[0] for b in boxes), min(b[1] for b in boxes), max(b[2] for b in boxes), max(b[3] for b in boxes)]


def lines_left(lines: list[OcrLine], table: TableRows) -> list[OcrLine]:
    """The page's ``lines`` the table did not take. Of a line it took only some words of, the other words are left."""
    taken = {id(line) for line in table.lines}
    placed = {id(word) for row in table.rows for cell in row for piece in cell for word in piece.words}
    left = []
    for line in lines:
        if id(line) in taken:
            continue
        words = [word for word in line.words if id(word) not in placed]
        if len(words) == len(line.words):
            left.append(line)
        elif words:
            box = [f(word.bbox[k] for word in words) for k, f in enumerate((min, min, max, max))]
            left.append(replace(line, text=" ".join(word.text for word in words), bbox=box, words=words,
                                confidences=[word.confidence for word in words]))
    return left


def _pieces(line: OcrLine, gap: float) -> list[Piece]:
    """The line cut at column gaps. Each piece keeps Tesseract's word order (its reading order)."""
    order = {id(w): i for i, w in enumerate(line.words)}
    out: list[list[OcrWord]] = []
    reach = None
    for word in sorted(line.words, key=lambda w: w.bbox[0]):
        if out and word.bbox[0] - reach < gap:
            out[-1].append(word)
        else:
            out.append([word])
        reach = word.bbox[2] if reach is None or len(out[-1]) == 1 else max(reach, word.bbox[2])
    return [Piece(line, sorted(group, key=lambda w: order[id(w)])) for group in out]


def _overlap(a: list[float], b: list[float]) -> float:
    inter = min(a[3], b[3]) - max(a[1], b[1])
    return inter / max(1e-6, min(a[3] - a[1], b[3] - b[1]))


def _same(a: Piece, b: Piece) -> bool:
    """One reading given twice. A number Tesseract split over two neighbouring blocks is read again
    whole (``pdf.reader._reread_number_words``): one piece then carries the whole number and its box,
    and the other carries it too, or keeps its own part of it, or a few leftover marks, inside that box."""
    big, small = (a, b) if len(a.text) >= len(b.text) else (b, a)
    # The other piece's own part of the number, or what is left of it: a few marks inside the number's box.
    # A short overlapping label is not a stray numeric mark. Dropping it would silently
    # lose text when OCR boxes overlap (for example in a crowded table).
    leftover = (len(small.text) <= LEFTOVER_CHARS and not any(ch.isalpha() for ch in small.text)
                and any(ch.isdigit() for ch in big.text))
    if small.text not in big.text and not leftover:
        return False
    bb, bs = big.bbox, small.bbox
    ix = min(bb[2], bs[2]) - max(bb[0], bs[0])
    iy = min(bb[3], bs[3]) - max(bb[1], bs[1])
    if ix <= 0 or iy <= 0:
        return False
    return ix * iy >= DUPLICATE_OVERLAP * (bs[2] - bs[0]) * (bs[3] - bs[1])


def _rows(pieces: list[Piece]) -> list[list[Piece]]:
    """Pieces in visual rows. A Tesseract line's pieces stay in one row: when Tesseract read a row as one
    line, its order is kept. A line joins the row it overlaps most, if that overlap is at least
    ``SAME_ROW`` of the smaller height; on a skewed scan a cell can touch the row above as well as its own."""
    units: dict[int, list[Piece]] = {}
    for piece in pieces:
        units.setdefault(id(piece.line), []).append(piece)
    def centre(unit):
        return (min(p.bbox[1] for p in unit) + max(p.bbox[3] for p in unit)) / 2
    rows: list[list[Piece]] = []
    for unit in sorted(units.values(), key=centre):
        best, best_overlap = None, 0.0
        for row in rows[-3:]:  # rows are built top down; only the last few can still take a line
            overlap = max(_overlap(p.bbox, q.bbox) for p in unit for q in row)
            if overlap > best_overlap:
                best, best_overlap = row, overlap
        if best is not None and best_overlap >= SAME_ROW:
            best.extend(unit)
        else:
            rows.append(list(unit))
    return [sorted(row, key=lambda p: p.bbox[0]) for row in rows]


def _top(row) -> float:
    return min(p.bbox[1] for p in row)


def _bottom(row) -> float:
    return max(p.bbox[3] for p in row)


def _source_row_gap(above, below, source_box) -> float:
    bottom = max(source_box(w.bbox)[3] for piece in above for w in piece.words)
    top = min(source_box(w.bbox)[1] for piece in below for w in piece.words)
    return top - bottom


def _across(piece: Piece, lean: float = 0.0) -> tuple[float, float]:
    """The piece's left and right edge, moved sideways by ``lean`` per unit down the page (columns of a tilted page lean)."""
    box = piece.bbox
    shift = lean * (box[1] + box[3]) / 2
    return box[0] + shift, box[2] + shift


def _gutters(rows: list[list[Piece]], width: float, lean: float = 0.0) -> list[tuple[float, float]]:
    spans = sorted(_across(p, lean) for row in rows for p in row)
    left, right = spans[0][0], max(s[1] for s in spans)
    out, reach = [], left
    for x0, x1 in spans:
        if x0 - reach >= width:
            out.append((reach, x0))
        reach = max(reach, x1)
    return [g for g in out if g[0] > left and g[1] < right]


CROSSING_ROWS = 0.1  # a gap between columns that this share of a table's rows crosses is still a gutter ...
CROSSING_MOST = 2  # ... when no more rows than this cross it


def _open_gutters(rows: list[list[Piece]], width: float, lean: float = 0.0) -> list[tuple[float, float]]:
    """The gaps between columns that all but a few rows leave open: a piece read across two columns (amounts set close in
    one row) closes a gap for ``_gutters``, not here."""
    spans = [_across(p, lean) for row in rows for p in row]
    left, right = min(s[0] for s in spans), max(s[1] for s in spans)
    most = min(CROSSING_MOST, int(CROSSING_ROWS * len(rows)))
    edges = sorted({x for span in spans for x in span})
    out, start = [], None
    for x0, x1 in zip(edges, edges[1:]):
        middle = (x0 + x1) / 2
        open_ = sum(1 for a, b in spans if a < middle < b) <= most
        if open_ and start is None:
            start = x0
        elif not open_ and start is not None:
            out.append((start, x0))
            start = None
    return [g for g in out if g[1] - g[0] >= width and g[0] > left and g[1] < right]


def _cut_at(piece: Piece, gutters, lean: float = 0.0) -> list[Piece]:
    """A piece cut where it crosses a gutter: at the space between two of its words that overlaps the gutter most. Whole when
    no such space overlaps it (a word lies across the whole gutter)."""
    words = sorted(piece.words, key=lambda w: w.bbox[0])
    shift = lean * (piece.bbox[1] + piece.bbox[3]) / 2
    x0, x1 = _across(piece, lean)
    cuts = set()
    for a, b in gutters:
        if not x0 < (a + b) / 2 < x1 and not (x0 < a and b < x1):
            continue
        spaces = [(min(b, words[i + 1].bbox[0] + shift) - max(a, words[i].bbox[2] + shift), i) for i in range(len(words) - 1)]
        best = max(spaces, default=(0.0, None))
        if best[0] > 0:
            cuts.add(best[1])
    if not cuts:
        return [piece]
    parts, start = [], 0
    for i in sorted(cuts) + [len(words) - 1]:
        part = words[start:i + 1]
        parts.append(Piece(piece.line, [w for w in piece.words if any(w is k for k in part)]))
        start = i + 1
    return parts


def _band(piece: Piece, gutters, lean: float = 0.0) -> int:
    x0, x1 = _across(piece, lean)
    centre = (x0 + x1) / 2
    return sum(1 for g in gutters if (g[0] + g[1]) / 2 < centre)


def _leaning(rows: list[list[Piece]], width: float) -> float:
    """How far the columns of a run lean: the sideways move per unit down the page that leaves the most room between them
    (found on a coarse grid, then on a fine one around the best)."""
    def score(lean):
        free = _gutters(rows, width, lean)
        return len(free), sum(b - a for a, b in free) - abs(lean) * width

    best = max((step * LEAN_MOST / LEAN_STEPS for step in range(-LEAN_STEPS, LEAN_STEPS + 1)), key=lambda lean: (score(lean), -abs(lean)))
    fine = LEAN_MOST / LEAN_STEPS
    return max((best + k * fine / 10 for k in range(-10, 11)), key=lambda lean: (score(lean), -abs(lean)))


def _ordered_list(grid: list[list[list[Piece]]]) -> bool:
    """Look for one sequence that continues down the columns in reading order."""
    if len(grid) < 6 or not 2 <= len(grid[0]) <= 3 or any(len(cell) != 1 for row in grid for cell in row):
        return False
    pieces = [cell[0] for row in grid for cell in row]
    # Never claim a piece of a line whose other words belong elsewhere.
    held = {id(word) for piece in pieces for word in piece.words}
    if any(id(word) not in held for piece in pieces for word in piece.line.words):
        return False
    columns = [[cell[0].text for cell in col] for col in zip(*grid, strict=True)]
    numbers = [_LIST_NUMBER.match(text) for col in columns for text in col]
    if all(numbers):
        values = [int(found[1] or found[2]) for found in numbers]
        return values == list(range(values[0], values[0] + len(values)))

    if any(any(ch.isdigit() or ch in ":☐☑☒" for ch in text) for col in columns for text in col):
        return False
    lengths = [statistics.median(len(text.split()) for text in col) for col in columns]
    if max(lengths) - min(lengths) > 1:
        return False
    keys = [["".join(ch for ch in text.casefold().translate(_HEBREW_FINALS) if ch.isalpha()) for text in col]
            for col in columns]
    if any(not key for col in keys for key in col):
        return False
    if any(len({key[0] for key in col}) < 3 for col in keys):
        return False
    # A glossary or other paired table may be sorted on one side. Require
    # distinct alphabetical ranges that advance across every column, as
    # well as the order down each column. Allow nearby spellings to swap
    # within a letter, but require the initial letters to advance.
    if any(max(first) >= min(second) for first, second in zip(keys, keys[1:])):
        return False
    edges = [(a, b) for col in keys for a, b in zip(col, col[1:])]
    return all(a[0] <= b[0] for a, b in edges) and sum(a >= b for a, b in edges) <= .15 * len(edges)


def place_column_lists(lines: list[OcrLine], lists: list[list[Piece]]) -> list[OcrLine]:
    """Keep a confirmed list together and below the text above its first row."""
    for number, group in enumerate(lists):
        held = {id(piece.line) for piece in group}
        positions = [i for i, line in enumerate(lines) if id(line) in held]
        if len(positions) != len(held):
            continue
        top = min(piece.bbox[1] for piece in group)
        bottom = max(piece.bbox[3] for piece in group)
        # A separate flow on the same band makes its position ambiguous.
        if any(min(bottom, line.bbox[3]) > max(top, line.bbox[1]) for line in lines if id(line) not in held):
            continue
        rest = [line for line in lines if id(line) not in held]
        at = max((i + 1 for i, line in enumerate(rest) if line.bbox[3] <= top), default=positions[0])
        paragraph = ("column-list", str(number))
        ordered = []
        seen = set()
        for piece in group:
            line = piece.line
            if len(piece.words) == len(line.words):
                ordered.append(replace(line, paragraph=paragraph))
                continue
            # Keep original words and boxes. Credit line-level OCR repairs
            # once, to the first fragment of the line that carried them.
            conf = [word.confidence for word in piece.words]
            if id(line) in seen:
                ordered.append(OcrLine(piece.text, piece.bbox, conf, paragraph, piece.words))
            else:
                ordered.append(replace(line, text=piece.text, bbox=piece.bbox, confidences=conf,
                                       paragraph=paragraph, words=piece.words))
                seen.add(id(line))
        lines = rest[:at] + ordered + rest[at:]
    return lines


def _grid(run: list[list[list[Piece]]], gutters, rtl: bool, lean: float = 0.0) -> list[list[list[Piece]]] | None:
    """The run's pieces in the columns between the gutters; None when two pieces of one row fall in one column."""
    count = len(gutters) + 1
    grid = []
    for logical in run:
        cells: list[list[Piece]] = [[] for _ in range(count)]
        for row in logical:
            seen = set()
            for piece in row:
                band = _band(piece, gutters, lean)
                if band in seen:
                    return None
                seen.add(band)
                cells[band].append(piece)
        grid.append(cells[::-1] if rtl else cells)
    return grid


def _table(run: list[list[list[Piece]]], width: float, rtl: bool, layout: bool = False, lean: float = 0.0,
           column_lists: list[list[Piece]] | None = None) -> TableRows | None:
    """``run`` holds logical rows, each a list of visual rows (more than one when a cell goes on in a second line)."""
    visual = [row for logical in run for row in logical]
    # Tesseract's order is wrong only where it read the columns apart: a row put together from lines of
    # its own. When most rows are one line each (cut at a wide gap), Tesseract read the table row by row,
    # and its order stands.
    split = sum(1 for row in visual if len({id(p.line) for p in row}) >= 2) >= SPLIT_ROWS * len(visual)
    if not split and not layout and (column_lists is None or len(run) < 6):
        return None
    gutters = _gutters(visual, width, lean)
    if not gutters:
        return None
    grid = _grid(run, gutters, rtl, lean)
    if grid is None and len(visual) > 1 / CROSSING_ROWS:
        # A few pieces read across two columns hide a gutter that the other rows keep open: cut them there, between their words.
        wider = _open_gutters(visual, width, lean)
        if len(wider) > len(gutters):
            run = [[[part for piece in row for part in _cut_at(piece, wider, lean)] for row in logical] for logical in run]
            visual = [row for logical in run for row in logical]
            gutters = wider
            grid = _grid(run, gutters, rtl, lean)
    if grid is None:
        return None  # two pieces of one row in one column: the columns are not stable
    if column_lists is not None and _ordered_list(grid):
        column_lists.append([cell[0] for column in zip(*grid, strict=True) for cell in column])
        return None
    if not split and not layout:
        return None
    if not split:
        # A stable amount/ID column corroborates cell segmentation when the engine
        # already read across the rows. Pure prose columns keep their existing flow.
        populated = [[cell[0].text for cell in col if cell] for col in zip(*grid, strict=True)]
        if not any(
            sum(bool(_AMOUNT.fullmatch(text)) for text in col) >= max(3, .75 * len(run))
            for col in populated
        ):
            return None
    lines = []
    for row in visual:
        for piece in row:
            if not any(piece.line is line for line in lines):
                lines.append(piece.line)
    return TableRows(grid, lines)


def _centre(row) -> float:
    return (_top(row) + _bottom(row)) / 2


HEADER_LINES = 3  # lines of column names over a table read in pieces
HEADER_WORDS = 5  # words of one column's name in one line
HEADER_GAP = 1.5  # line heights between a line of names and the row under it
HEADER_SPLIT_GAPS = 2.0  # word gaps of the page: the narrowest gap between two cells of a line read across the columns


def with_header_lines(tables: list[TableRows], lines: list[OcrLine], rtl: bool) -> list[TableRows]:
    """Tables read in pieces, with the lines of column names just above them as their first rows. Names set close together
    are read as one line across the columns, too many words for a row of cells: a line whose words each stand over the
    figures of one column at most (a name is often wider than its figures) is a row of names, each word in the column it
    stands over, or the nearest. The climb starts at the line just above the table and stops at the first line that is
    not one (a title, a paragraph). A line that names fewer columns than the line above it goes on that line's cells (a
    wrapped name); the topmost line must name two columns at least. A line with figures in two of its cells is a row of
    the table that was read as one line, and joins it as a body row; above a line of names the climb stops at one. Where
    the line's words pass from one cell to the next the gap between them is wider than a word gap (``HEADER_SPLIT_GAPS``
    of the page's): a line of prose whose last words happen to stand over another column is a paragraph, not a row."""
    heights = [line.bbox[3] - line.bbox[1] for line in lines if line.bbox[3] > line.bbox[1]]
    if not tables or not heights:
        return tables
    height = statistics.median(heights)
    word_gap = _word_gap(lines, height)
    taken = {id(line) for table in tables for line in table.lines}
    for table in sorted(tables, key=lambda t: t.bbox[1]):
        width = max(len(row) for row in table.rows)
        full = [row for row in table.rows if len(row) == width]
        spans = []
        for c in range(width):
            boxes = [p.bbox for row in full for p in row[c]]
            if not boxes:
                break
            spans.append((min(b[0] for b in boxes), max(b[2] for b in boxes)))
        if width < 2 or len(spans) < width:
            continue
        order = sorted(range(width), key=lambda c: spans[c][0])
        if any(spans[a][1] > spans[b][0] for a, b in zip(order, order[1:])):
            continue  # columns that overlap give no gap to read names by
        left, right = min(s[0] for s in spans) - height, max(s[1] for s in spans) + height
        above = [line for line in lines if id(line) not in taken and line.words and line.bbox[3] <= table.bbox[1] + height / 2
                 and line.bbox[0] < right and line.bbox[2] > left]
        found, top = [], table.bbox[1]
        for row in reversed(_rows([Piece(line, list(line.words)) for line in above])):
            if len(found) == HEADER_LINES or top - max(p.bbox[3] for p in row) > HEADER_GAP * height:
                break
            words = [w for p in row for w in p.words]
            over = [[min(w.bbox[2], b) - max(w.bbox[0], a) for a, b in spans] for w in words]
            if any(w.bbox[0] < left or w.bbox[2] > right or sum(o > height / 2 for o in o_) > 1 for w, o_ in zip(words, over)):
                break  # a word well over the figures of two columns: no name of one column
            cells: dict[int, list[OcrWord]] = {}
            for w, o_ in zip(words, over):
                cells.setdefault(max(range(width), key=lambda c: o_[c]), []).append(w)  # its column, or the nearest
            if any(len(ws) > HEADER_WORDS for ws in cells.values()):
                break
            column = {id(w): c for c, ws in cells.items() for w in ws}
            by_x = sorted(words, key=lambda w: w.bbox[0])
            if any(column[id(a)] != column[id(b)] and b.bbox[0] - a.bbox[2] < HEADER_SPLIT_GAPS * word_gap
                   for a, b in zip(by_x, by_x[1:])):
                break  # cells parted by no more than a word gap: a line of prose over the columns, not a row of them
            figures = sum(any(_AMOUNT.fullmatch(w.text.strip('()"\'׳״')) for w in ws) for ws in cells.values()) >= 2
            if figures and any(not f for _, _, f in found):
                break  # figures above the names: another table, or none
            found.append((row, cells, figures))
            top = min(p.bbox[1] for p in row)
        while found and len(found[-1][1]) < 2:
            found.pop()  # a line of one cell is the wrapped end of a line above it, or nothing of the table
        if not found:
            continue
        added: list[list[list[Piece]]] = []
        names = 0
        for row, cells, figures in reversed(found):  # top down
            pieces = {c: [Piece(p.line, [w for w in p.words if any(w is k for k in ws)]) for p in row
                          if any(w is k for w in p.words for k in ws)] for c, ws in cells.items()}
            if added and not figures and len(cells) < sum(bool(cell) for cell in added[-1]):
                for c, ps in pieces.items():
                    added[-1][c] += ps
                continue
            added.append([pieces.get(c, []) for c in range(width)])
            names += not figures
        table.rows[:0] = added
        table.spans = {(r + len(added), c): n for (r, c), n in table.spans.items()}
        # The names are the first rows; rows of figures under them push the table's own heading rows into its body.
        table.header_rows = names + (table.header_rows if names == len(added) else 0)
        table.lines += [p.line for row, _, _ in found for p in row]
        taken.update(id(p.line) for row, _, _ in found for p in row)
    return tables


def _word_gap(lines: list[OcrLine], height: float) -> float:
    """The page's gap between two words of a line: the median of the gaps inside lines narrower than a line height."""
    gaps = []
    for line in lines:
        xs = sorted((w.bbox[0], w.bbox[2]) for w in line.words)
        gaps += [b[0] - a[1] for a, b in zip(xs, xs[1:]) if 0 < b[0] - a[1] < height]
    return statistics.median(gaps) if gaps else height / 3


def split_table_sidebar(table: TableRows, scale: float, rtl: bool) -> tuple[TableRows, list[OcrLine]] | None:
    """Refit a piece-read grid whose sparse trailing text follows its own baselines."""
    if len(table.rows) < 4 or len(table.rows[0]) < 4 or table.duplicates:
        return None
    outer = [piece for row in table.rows for piece in row[-1]]
    core = [piece for row in table.rows for cell in row[:-1] for piece in cell]
    if (len(outer) < 3 or sum(not row[-1] for row in table.rows) < 2
            or any(any(ch.isdigit() for ch in p.text) or len(p.words) < 2 for p in outer)):
        return None
    if sum(sum(any(_AMOUNT.fullmatch(p.text) for p in cell) for cell in column) >= .75 * (len(table.rows) - 1)
           for column in list(zip(*table.rows, strict=True))[:-1]) < 2:
        return None
    outer.sort(key=lambda p: _centre([p]))
    height = statistics.median(p.bbox[3] - p.bbox[1] for p in core)
    edge = 2 if rtl else 0
    if max(p.bbox[edge] for p in outer) - min(p.bbox[edge] for p in outer) > height:
        return None
    gap = (min(p.bbox[0] for p in core) - max(p.bbox[2] for p in outer) if rtl
           else min(p.bbox[0] for p in outer) - max(p.bbox[2] for p in core))
    if gap < 2 * height:
        return None
    grid_centres = [statistics.median(_centre([p]) for p in row)
                    for row in _rows(core) if len(row) >= 3]
    if (len(grid_centres) < 4 or abs(_centre(outer[:1]) - grid_centres[0]) > .6 * height
            or sum(min(abs(_centre([p]) - y) for y in grid_centres) > .24 * height for p in outer[1:]) < 2):
        return None
    sidebar = {id(p.line) for p in outer}
    if any(id(p.line) in sidebar for p in core):
        return None
    source = [line for line in table.lines if id(line) not in sidebar]
    fitted = table_rows(source, scale, rtl, cell_lines=True)
    if (len(fitted) != 1 or len(fitted[0].lines) != len(source)
            or len(fitted[0].rows) < len(table.rows) or len(fitted[0].rows[0]) != len(table.rows[0]) - 1):
        return None
    return fitted[0], [p.line for p in outer]


def _parts(run, width: float, rtl: bool, layout: bool, lean: float) -> list[TableRows]:
    """A run whose rows have no columns in common (a table with its sums below, at other places), as the longest tables it begins with."""
    out = []
    while sum(len(r[0]) >= 2 for r in run) >= MIN_ROWS:
        for end in range(len(run) - 1, MIN_ROWS - 1, -1):
            if sum(len(r[0]) >= 2 for r in run[:end]) >= MIN_ROWS and (table := _table(run[:end], width, rtl, layout, lean)) is not None:
                out.append(table)
                run = run[end:]
                break
        else:
            run = run[1:]
    return out


def _line_gap(rows: list[list[Piece]], height: float) -> float:
    """The gap (centre to centre) below which a line is the next line of a cell, or 0 when the run's gaps do not fall in two groups.
    The gaps are split where that separates them best (largest difference of the logarithms' means between the groups)."""
    gaps = sorted(_centre(b) - _centre(a) for a, b in zip(rows, rows[1:]))
    if len(gaps) < 2 or gaps[0] <= 0:
        return 0.0
    logs = [math.log(g) for g in gaps]

    def between(k):
        low, high = logs[:k], logs[k:]
        return k * (len(logs) - k) * (sum(high) / len(high) - sum(low) / len(low)) ** 2

    k = max(range(1, len(gaps)), key=between)
    small, large = gaps[:k], gaps[k:]
    if (statistics.median(large) < LINE_GAP_SPREAD * statistics.median(small) or small[-1] > LINE_GAP_MOST * height
            or len(small) > LINE_GAPS_PER_ROW * len(large)):
        return 0.0
    return (small[-1] * large[0]) ** .5


def _full(rows, i) -> bool:
    """Whether the rows just above and below row ``i`` fill most of the columns: a single piece between them is of the same table."""
    usual = statistics.median(len(row) for row in rows if len(row) >= 2)
    return 0 < i < len(rows) - 1 and min(len(rows[i - 1]), len(rows[i + 1])) >= max(3, usual - 1)


def _field_row(row: list[Piece], rtl: bool) -> bool:
    """A row of printed captions ending in colons, each followed by its value."""
    pieces = iter(reversed(row) if rtl else row)

    def caption(text):
        return ":" in text and any(ch.isalpha() for ch in text.split(":", 1)[0])

    for piece in pieces:
        if not caption(piece.text):
            return False
        if not piece.text.split(":", 1)[1].strip():
            value = next(pieces, None)
            if value is None or caption(value.text):
                return False
    return len(row) >= 2


def _table_runs(rows: list[list[Piece]], height: float, rtl: bool, lean: float = 0.0
                ) -> list[tuple[int, int, list[list[Piece]]]]:
    """Split at repeated form fields and keep the cut rows with the run that follows."""
    def separate(fields, neighbours):
        if len(neighbours) < MIN_ROWS:
            return False
        spans = [[_across(p, lean) for p in row] for row in neighbours]

        def off_track(piece):
            x0, x1 = _across(piece, lean)
            return sum(any(min(abs(x0 - a), abs(x1 - b), abs(x0 + x1 - a - b) / 2) <= .65 * height for a, b in row)
                       for row in spans) < 2

        return sum(any(off_track(piece) for piece in row) for row in fields) >= 2

    ranges = []
    start = 0
    leading = []
    groups = [list(group) for _, group in groupby(range(len(rows)), key=lambda i: _field_row(rows[i], rtl))]
    for n, indices in enumerate(groups):
        a, b = indices[0], indices[-1] + 1
        if b - a < 2 or not _field_row(rows[a], rtl):
            continue
        before = [rows[i] for i in groups[n - 1] if len(rows[i]) >= 2] if n else []
        after = [rows[i] for i in groups[n + 1] if len(rows[i]) >= 2] if n + 1 < len(groups) else []
        titled = (b + 1 < len(rows) and len(rows[b]) == 1 and len(after) >= MIN_ROWS and len(after[0]) >= 3
                  and all(any(ch.isalpha() for ch in piece.text) and not any(ch.isdigit() for ch in piece.text)
                          for piece in after[0]))
        if titled or separate(rows[a:b], before[-MIN_ROWS:]) or separate(rows[a:b], after[:MIN_ROWS]):
            if a > start:
                ranges.append((start, a, leading))
            start = b
            leading = rows[a:b]
    if start < len(rows):
        ranges.append((start, len(rows), leading))
    return ranges


def _logical(rows: list[list[Piece]], height: float, width: float, lean: float = 0.0, rtl: bool = True) -> list[list[list[list[Piece]]]]:
    """A run whose rows may include rows of a single piece, as runs of logical rows: a single piece joins the row above when it
    is the next line of one of its cells; one that does not ends the run, as it did before. A label with its own amounts is a row,
    also when a column of notes is empty beside it."""
    core = [row for row in rows if len(row) >= 2]
    gutters = _gutters(core, width, lean) if len(core) >= MIN_ROWS else []
    cut = _line_gap(rows, height) if gutters else 0.0
    runs: list[list[list[list[Piece]]]] = [[]]

    def bands(row):
        return {_band(p, gutters, lean) for p in row}

    def fits(row):
        return all(not any(a < g[1] and b > g[0] for g in gutters) for a, b in (_across(p, lean) for p in row))

    for i, row in enumerate(rows):
        above = runs[-1][-1] if runs[-1] else None
        follows = (cut and above is not None and _centre(row) - _centre(rows[i - 1]) < cut and fits(row)
                   and bands(row) <= bands(rows[i - 1]) and len(above) < LINES_IN_CELL and not _label_and_amounts(row, rtl)
                   and (len(bands(row)) < len(gutters) + 1 or len(bands(rows[i - 1])) < len(gutters) + 1))
        if follows:
            above.append(row)
        elif len(row) >= 2 or (gutters and above is not None and fits(row) and _full(rows, i)):
            runs[-1].append([row])
        else:
            runs.append([])
    return [run for run in runs if run]


def _heights(pieces: list[Piece]) -> list[float]:
    """Where the rows of these pieces are (their middles, top down)."""
    return [_centre(row) for row in _rows(pieces)]


def _matching(small: list[float], big: list[float], height: float, flat: bool = False) -> float:
    """The share of ``small`` that has a counterpart in ``big`` within ``SIDE_ALIGNED`` line heights, after the best map of one onto the
    other that keeps the row pitch (the two halves of one photographed table drift apart a little). On a ``flat`` page, a scan, the
    rows of one table are level, and nothing is mapped: two tables with the same row pitch would always fit."""
    big = sorted(big)

    def near(y):
        k = bisect.bisect_left(big, y)
        return min(abs(y - big[j]) for j in (k - 1, k) if 0 <= j < len(big))

    span = small[-1] - small[0]
    best = sum(near(y) <= SIDE_ALIGNED * height for y in small) / len(small)  # as they stand: the smaller part may lie in the middle of the other
    if flat:
        return best
    for lo in small[:SIDE_ANCHORS]:
        for hi in small[-SIDE_ANCHORS:]:
            if hi - lo < 0.5 * span:
                continue
            for first in big[:SIDE_ANCHORS]:
                for last in big[-SIDE_ANCHORS:]:
                    if last - first < 0.5 * span:
                        continue
                    scale = (last - first) / (hi - lo)
                    if abs(scale - 1) > SIDE_DRIFT:
                        continue
                    share = sum(near(first + scale * (y - lo)) <= SIDE_ALIGNED * height for y in small) / len(small)
                    best = max(best, share)
    return best


def _is_text(piece: Piece) -> bool:
    """Whether a piece is a line of running text: enough words of two letters or more, not the marks and boxes of a form."""
    return sum(sum(ch.isalpha() for ch in word.text) >= 2 for word in piece.words) >= SIDE_TEXT_WORDS


def _text_lines(part: list[Piece]) -> int:
    """The lines of running text that go over most of this part of the page."""
    width = max(p.bbox[2] for p in part) - min(p.bbox[0] for p in part)
    return sum(_is_text(p) and p.bbox[2] - p.bbox[0] >= SIDE_TEXT_WIDE * width for p in part)


def _phrases(part: list[Piece], share: float = VERSE_SHARE) -> bool:
    """Whether a side of the page is set in phrases, as verse is: most pieces two words of letters or more and no figure, and
    ``VERSE_WORDS`` words in the middle one. The cells of a table's column are labels, figures or single words."""
    pieces = [p for p in part if p.words]
    if not pieces:
        return False
    phrases = sum(sum(sum(ch.isalpha() for ch in word.text) >= 2 for word in p.words) >= 2 and not any(ch.isdigit() for ch in p.text)
                  for p in pieces)
    return phrases >= share * len(pieces) and statistics.median(len(p.words) for p in pieces) >= VERSE_WORDS


def _numbered_verse(table: TableRows, scale: float, rulings) -> bool:
    """Wide spaces in pointed verse can line up like cells. Look for consecutive
    numbers attached to phrases at the left edge, with the preceding verses
    ending in *different* columns. Separate figures still belong in a table."""
    previous = None
    consecutive = False
    for row in table.rows:
        cells = [" ".join(p.text for p in cell) for cell in row]
        if any(c.isdigit() for text in cells[:-1] for c in text):
            return False
        edge = cells[-1]
        if not any(c.isdigit() for c in edge):
            previous = None
            continue
        phrase, _, number = edge.rpartition(" ")
        if len(row[-1]) != 1 or not number.isdecimal() or len(number) > 3:
            return False
        if not _POINTED.search(phrase) or any(c.isdigit() for c in phrase):
            return False
        end = max((i for i, text in enumerate(cells[:-1]) if text), default=-1)
        if end < 0 or not (cells[end].endswith((":", "׃")) and _POINTED.search(cells[end])):
            return False
        current = int(number)
        if previous and current == previous[0] + 1 and end != previous[1]:
            consecutive = True
        previous = current, end
    if not consecutive:
        return False
    left, top, right, bottom = (v / scale for v in table.bbox)
    horizontal, vertical = rulings()
    # A vertical stroke through the print is not a divider in a gutter.
    spans = [(p.bbox[0] / scale, p.bbox[2] / scale) for row in table.rows for cell in row for p in cell]
    return not (any(top < r.pos < bottom and r.start < right and r.end > left for r in horizontal)
                or any(left < r.pos < right and r.start < bottom and r.end > top
                       and not any(a < r.pos < b for a, b in spans) for r in vertical))


def _divided(pieces: list[Piece], height: float, vertical, verse_only: bool = False) -> list[list[Piece]] | None:
    """The pieces on the two sides of a vertical rule between page columns, or None. ``vertical`` are (x, top, bottom), in pixels.
    Columns of verse have level rows, as a table's two columns have: they are told by their phrases. With ``verse_only`` only
    they count (a photo, whose rows are found level by leaning them)."""
    top, bottom = min(p.bbox[1] for p in pieces), max(p.bbox[3] for p in pieces)
    for x, _, _ in sorted(vertical, key=lambda rule: rule[1] - rule[2])[:3]:
        parts = [(max(a, top), min(b, bottom)) for at, a, b in vertical if abs(at - x) <= height / 2]
        if sum(max(0, b - a) for a, b in parts) < DIVIDER * (bottom - top) or sum(p.bbox[0] < x < p.bbox[2] for p in pieces) > SIDE_CROSSED * len(pieces):
            continue
        left, right = ([p for p in pieces if (p.bbox[0] + p.bbox[2] <= 2 * x) == side] for side in (True, False))
        one, two = _heights(left), _heights(right)
        if min(len(one), len(two)) >= VERSE_ROWS and _phrases(left) and _phrases(right):
            return [left, right]
        if (not verse_only and min(len(one), len(two)) >= max(SIDE_ROWS, 2 * MIN_ROWS)
                and _matching(*sorted((one, two), key=len), height, True) <= DIVIDER_MATCHING):
            return [left, right]
    return None


def _gutter_sides(pieces: list[Piece], height: float, rtl: bool) -> list[list[Piece]] | None:
    """The pieces on the two sides of the widest strip of bare paper that runs down the page, or None, when both sides are columns
    of verse: phrases (``_phrases``), ``VERSE_ROWS`` rows each at least, lines that begin at one straight edge, as a column's do,
    also when a photo leans it, and rows level from side to side. A table's two columns are labels and figures; a page in one
    column has no such strip; notes beside running text are set on a leading of their own."""
    spans = sorted(((p.bbox[0], p.bbox[2], p) for p in pieces), key=lambda s: s[:2])
    few = int(SIDE_CROSSED * len(spans))  # a heading over both may cross the strip
    edges = sorted([(s[0], 1) for s in spans] + [(s[1], -1) for s in spans])
    cuts, over, start = [], 0, None
    for x, step in edges:
        if start is not None and over + step > few:
            if x - start >= VERSE_GUTTER * height and start > spans[0][0]:
                cuts.append((x - start, (x + start) / 2))
            start = None
        over += step
        if over <= few and start is None:
            start = x
    for _, cut in sorted(cuts, reverse=True):
        if sum(s[0] < cut < s[1] for s in spans) > SIDE_CROSSED * len(spans):
            continue
        left = [s[2] for s in spans if s[1] <= cut]  # what crosses the strip is over both: a heading, a page number
        right = [s[2] for s in spans if s[0] >= cut]
        if (min(len(_heights(left)), len(_heights(right))) >= VERSE_ROWS and _phrases(left, VERSE_GUTTER_SHARE) and _phrases(right, VERSE_GUTTER_SHARE)
                and _straight_start(left, height, rtl) and _straight_start(right, height, rtl)
                and _matching(*sorted((_heights(left), _heights(right)), key=len), height) >= VERSE_LEVEL):
            return [left, right]
    return None


def _straight_start(side: list[Piece], height: float, rtl: bool) -> bool:
    """Whether most rows of a side begin at one straight edge, upright or leaning: where its lines are set."""
    rows = _rows(side)
    starts = [(_centre(row), max(p.bbox[2] for p in row) if rtl else min(p.bbox[0] for p in row)) for row in rows]
    if len(starts) < 3:
        return False
    ys = [y for y, _ in starts]
    my = statistics.fmean(ys)
    best = 0
    for slope in (k * 0.01 for k in range(-8, 9)):  # a photo leans the edge a little
        at = statistics.median(x - slope * (y - my) for y, x in starts)
        best = max(best, sum(abs(x - slope * (y - my) - at) <= VERSE_EDGE * height for y, x in starts))
    return best >= VERSE_STRAIGHT * len(starts)


def _sides(pieces: list[Piece], height: float, depth: int = 2, flat: bool = False, rtl: bool = True,
           by_text: bool = False) -> list[list[Piece]] | None:
    """The page's pieces as parts that are tables side by side, or None. A strip free of pieces (a few wide ones, such as a
    heading over both, may cross it) cuts the page in two; the parts are separate tables when their rows are not at the same
    heights. Rows at the same heights are one wide table with a wide gap in it. On a ``flat`` page each part must also have its own
    labels with amounts: the figures of one table stand a little higher or lower than its labels, and look like rows of their own.
    Where running text ends at the strip on both sides, the page is set in columns, also when their rows are level by chance: text
    above or below one wide table would cross the strip. With ``by_text`` only such columns count."""
    spans = sorted(((p.bbox[0], p.bbox[2], p) for p in pieces), key=lambda s: s[:2])
    if len(spans) < 4 * MIN_ROWS:
        return None
    total = max(s[1] for s in spans) - spans[0][0]
    narrow = [s for s in spans if s[1] - s[0] <= SIDE_WIDEST * total]
    if not narrow:
        return None
    cuts, reach = [], narrow[0][1]
    for x0, x1, _ in narrow:
        if x0 - reach >= (SIDE_GAP_TEXT if flat else SIDE_GAP) * height:
            cuts.append(((reach + x0) / 2, x0 - reach >= SIDE_GAP * height))
        reach = max(reach, x1)
    best = None
    for cut, wide in cuts:
        if sum(s[0] < cut < s[1] for s in spans) > SIDE_CROSSED * len(spans):
            continue
        left = [s[2] for s in spans if (s[0] + s[1]) / 2 <= cut]
        right = [s[2] for s in spans if (s[0] + s[1]) / 2 > cut]
        if min(len(left), len(right)) < 2 * MIN_ROWS:
            continue
        one, two = _heights(left), _heights(right)
        if min(len(one), len(two)) < SIDE_ROWS:
            continue
        over = flat and any(x0 < cut < x1 and _is_text(p) for x0, x1, p in spans)  # text over both sides: no page columns
        lines = [_text_lines(part) for part in (left, right)] if flat and not over else [0, 0]
        if min(lines) and sum(lines) >= SIDE_TEXT_LINES:
            if best is None or best[0] > 0:
                best = 0.0, left, right
            continue
        if by_text or not wide or flat and any(sum(_label_and_amounts(row, rtl) for row in _rows(part)) < max(SIDE_ROWS, SIDE_LABELLED * len(rows))
                        for part, rows in ((left, one), (right, two))):
            continue
        share = _matching(*sorted((one, two), key=len), height, flat)
        if best is None or share < best[0]:
            best = share, left, right
    if best is None or best[0] > SIDE_MATCHING:
        return None
    parts = []
    for part in best[1:]:
        more = _sides(part, height, depth - 1, flat, rtl, by_text) if depth > 1 else None
        parts += more or [part]
    return parts


def page_columns(lines: list[OcrLine], scale: float, rtl: bool) -> list[list[OcrLine]]:
    """The lines of a scan in the columns the page is set in, the first one first: one list when it has none, or when they can't be
    told by the running text in each."""
    heights = [line.bbox[3] - line.bbox[1] for line in lines if line.bbox[3] > line.bbox[1]]
    if not heights:
        return [lines]
    height = statistics.median(heights)
    pieces = [piece for line in lines if line.words for piece in _pieces(line, max(COLUMN_GAP_MIN_PT * scale, COLUMN_GAP_HEIGHTS * height))]
    sides = _sides(pieces, height, flat=True, rtl=rtl, by_text=True)
    if not sides:
        return [lines]
    sides.sort(key=lambda side: statistics.median((p.bbox[0] + p.bbox[2]) / 2 for p in side), reverse=rtl)
    of_line = {id(piece.line): k for k, side in enumerate(sides) for piece in side}
    return [[line for line in lines if of_line.get(id(line), 0) == k] for k in range(len(sides))]


def verse_columns(lines: list[OcrLine], scale: float, rtl: bool, rulings, head: list[OcrLine] | None = None) -> list[list[OcrLine]]:
    """The lines in the two columns an upright rule divides, the first one first, when both are set in phrases (``_divided``): verse
    in two columns on one leading. Without a rule, a strip of bare paper between them will do (``_gutter_sides``). One list
    otherwise. ``rulings`` gives the image's rules, in points, or is None. ``head`` receives the row at the top of the page that
    stands over both columns, such as a running head, also when it is in pieces; its lines are in the first column too."""
    heights = [line.bbox[3] - line.bbox[1] for line in lines if line.bbox[3] > line.bbox[1]]
    if len(heights) < 2 * VERSE_ROWS:
        return [lines]
    height = statistics.median(heights)
    pieces = [piece for line in lines if line.words for piece in _pieces(line, max(COLUMN_GAP_MIN_PT * scale, COLUMN_GAP_HEIGHTS * height))]
    if not pieces:
        return [lines]
    vertical = [(rule.pos * scale, rule.start * scale, rule.end * scale) for rule in rulings()[1]] if rulings is not None else []
    sides = (_divided(pieces, height, vertical, verse_only=True) if vertical else None) or _gutter_sides(pieces, height, rtl)
    if not sides:
        return [lines]
    sides.sort(key=lambda side: statistics.median((p.bbox[0] + p.bbox[2]) / 2 for p in side), reverse=rtl)
    side_of = {id(piece): k for k, side in enumerate(sides) for piece in side}
    of_line = {}
    for piece in pieces:  # a line with pieces on both sides, or one over the strip, is over both columns
        k = side_of.get(id(piece))
        of_line[id(piece.line)] = k if of_line.get(id(piece.line), k) == k else None
    of_line = {key: k for key, k in of_line.items() if k is not None}
    middle = statistics.median((p.bbox[1] + p.bbox[3]) / 2 for side in sides for p in side)
    top = min(p.bbox[1] for side in sides for p in side) + height
    edge = 2 if rtl else 0
    starts = [statistics.median(p.bbox[edge] for p in side) for side in sides]
    # What begins where a column's lines begin is that column's own, too long for it: what stands beside it is the other's.
    over = [p.bbox for p in pieces if id(p) not in side_of and p.bbox[1] < top and all(abs(p.bbox[edge] - start) > height for start in starts)]
    for line in lines:  # a running head in pieces is one row: what stands beside the piece over the strip is over both columns too
        if line.bbox[1] < top and any(min(line.bbox[3], b[3]) - max(line.bbox[1], b[1]) > (line.bbox[3] - line.bbox[1]) / 2 for b in over):
            of_line.pop(id(line), None)
            if head is not None:
                head.append(line)
    for line in lines:  # over both columns: read before them when above their middle, else after them
        of_line.setdefault(id(line), 0 if line.bbox[1] + line.bbox[3] < 2 * middle else len(sides) - 1)
    return [[line for line in lines if of_line[id(line)] == k] for k in range(len(sides))]


def _label_and_amounts(row: list[Piece], rtl: bool) -> bool:
    """Whether a row is words where reading begins and nothing but amounts after them."""
    ordered = sorted(row, key=lambda p: p.bbox[0], reverse=rtl)
    return (len(ordered) >= 2 and any(ch.isalpha() for ch in ordered[0].text)
            and all(_AMOUNT.fullmatch(piece.text.strip()) for piece in ordered[1:]))


_YEAR = re.compile(r"(?:19|20)\d{2}")
_PERIOD = re.compile(r"(?:רבעון [1-4]|חודש (?:[1-9]|1[0-2])|שנת? (?:19|20)\d{2})")
_ITEM_NAMES = {"סעיף", "פריט", "תיאור", "שירות", "רכיב"}
_BIDI_MARKS = str.maketrans("", "", "\u200e\u200f")


def _period_name(text):
    text = text.translate(_BIDI_MARKS).strip()
    return bool(_YEAR.fullmatch(text) or _PERIOD.fullmatch(text))


def _names(row: list[Piece], below: list[Piece], boxes=(), *, rtl: bool = True) -> bool:
    """Column names above an amount list. The label and column alignment guard digit-bearing names."""
    top, bottom = _top(row), _bottom(row)
    if (len(row) < 2 or not 0 <= len(below) - len(row) <= (1 if len(below) > 2 else 0)
            or any(top <= (box[1] + box[3]) / 2 <= bottom for box in boxes)):
        return False
    names = [piece.text.translate(_BIDI_MARKS).strip() for piece in row]
    if any(any(ch in ":☐☑☒" for ch in name) for name in names):
        return False

    def words(name):
        return any(ch.isalpha() for ch in name) and not any(ch.isdigit() for ch in name)

    if all(words(name) for name in names):
        return True
    # A bare year can be a field value. Require a clear item heading and a
    # full row on the same column tracks as the amounts immediately below.
    first, rest = (names[-1], names[:-1]) if rtl else (names[0], names[1:])
    if len(row) != len(below) or first not in _ITEM_NAMES:
        return False
    if not all(words(name) or _period_name(name) for name in rest):
        return False
    for header, body in zip(row, below, strict=True):
        a, b = header.bbox, body.bbox
        if min(abs(a[0] - b[0]), abs(a[2] - b[2])) > 2 * (b[3] - b[1]):
            return False
    return True


def _add_period_names(tables, rows, boxes, rtl, height):
    """Attach an exact, unused heading to a table across a broken first row."""
    claimed = {id(line) for table in tables for line in table.lines}
    for table in tables:
        if len(table.rows) < MIN_ROWS:
            continue
        first_rows = [[cell[0] for cell in row] for row in table.rows[:MIN_ROWS]
                      if all(len(cell) == 1 for cell in row)]
        if len(first_rows) != MIN_ROWS or not all(_label_and_amounts(row, rtl) for row in first_rows):
            continue
        supports = [sorted(row, key=lambda p: p.bbox[0]) for row in first_rows]
        if any(_period_name(p.text) for p in supports[0]) and _names(supports[0], supports[1], boxes, rtl=rtl):
            continue
        top = _top(supports[0])
        eligible = []
        for header in rows:
            if not 0 <= top - _bottom(header) <= 10 * height:
                continue
            if not any(_period_name(p.text) for p in header):
                continue
            lines = {id(p.line): p.line for p in header}
            if lines.keys() & claimed:
                continue
            words = {id(w) for piece in header for w in piece.words}
            if not all(id(w) in words for line in lines.values() for w in line.words):
                continue
            if all(_names(header, body, boxes, rtl=rtl) for body in supports):
                eligible.append((header, lines))
        if len(eligible) == 1:
            header, lines = eligible[0]
            table.rows.insert(0, [[p] for p in (header[::-1] if rtl else header)])
            table.lines[:0] = lines.values()
            claimed.update(lines)


def _headed_rows(rows, height, rtl, width, boxes):
    """Table structure when OCR already read across rows with stable numeric columns."""
    tables = []
    start = 0
    while start + 3 < len(rows):
        header, first = rows[start:start + 2]
        size = len(header)
        if (size < 3 or len(first) != size or len({id(p.line) for p in header}) != 1
                or not _names(header, first, boxes, rtl=rtl)):
            start += 1
            continue
        numeric = [_AMOUNT.fullmatch(piece.text.strip()) is not None for piece in first]
        if sum(numeric) < 2 or (not all(numeric) and numeric.count(False) != 1):
            start += 1
            continue
        end = start + 1
        for row in rows[end:]:
            if (len(row) != size or len({id(p.line) for p in row}) != 1
                    or _top(row) - _bottom(rows[end - 1]) > NEAR_AMOUNTS * height
                    or any(":" in piece.text or bool(_AMOUNT.fullmatch(piece.text.strip())) != number
                           for piece, number in zip(row, numeric))):
                break
            end += 1
        visual = rows[start:end]
        if (end - start >= 4
                and all(sum(len(p.words) for p in row) == len(row[0].line.words) for row in visual)
                and not any(_top(header) <= (box[1] + box[3]) / 2 <= _bottom(visual[-1]) for box in boxes)):
            table = _table([[row] for row in visual], width, rtl, layout=True)
            if table is not None and all(len(row) == size and all(row) for row in table.rows):
                table.row_major = True
                tables.append(table)
                start = end
                continue
        start += 1
    return tables


def table_rows(lines: list[OcrLine], scale: float, rtl: bool, *, layout: bool = False, cell_lines: bool = False,
               boxes=(), flat: bool = True, column_lists: list[list[Piece]] | None = None, rulings=None,
               source_box=None) -> list[TableRows]:
    """Unruled tables in an OCR result whose ``scale`` is pixels per point. A line any of whose words
    falls in a table belongs to it whole: a table is returned only when every word of its lines is
    one of its cells' words. With ``cell_lines``, the next line of a cell is part of that cell, not a row of its own.
    ``boxes`` are the tick and digit boxes painted out of the page before it was read, in its pixels.
    ``rulings`` supplies image rules in points when needed to corroborate a short table body.
    ``source_box`` recovers the original box of a word after shallow levelling.
    ``flat`` says that the page is no photo: its rows are level, and page columns whose rows are not hold no table across both."""
    if not lines:
        return []
    heights = [line.bbox[3] - line.bbox[1] for line in lines if line.bbox[3] > line.bbox[1]]
    if not heights:
        return []
    height = statistics.median(heights)
    gap = max(COLUMN_GAP_MIN_PT * scale, COLUMN_GAP_HEIGHTS * height)
    pieces: list[Piece] = []
    twins: list[tuple[Piece, Piece]] = []  # (duplicate, the piece it repeats)
    for piece in (p for line in lines if line.words for p in _pieces(line, gap)):
        twin = next((k for k in pieces if _same(k, piece)), None)
        if twin is None:
            pieces.append(piece)
        elif len(piece.text) > len(twin.text):
            # The whole reading is kept, its part dropped.
            pieces[pieces.index(twin)] = piece
            twins = [(dup, piece if kept is twin else kept) for dup, kept in twins] + [(twin, piece)]
        else:
            twins.append((piece, twin))
    lists = (column_lists if column_lists is not None else []) if flat and not cell_lines else None

    def find(group: list[Piece]) -> list[TableRows]:
        # A stray mark as tall as several lines (a shadow, the edge of the sheet) overlaps them all and would make one row of them.
        rows = _rows([p for p in group if p.bbox[3] - p.bbox[1] <= TALL * height] if cell_lines else group)
        found_tables: list[TableRows] = []
        run: list[list[Piece]] = []
        wide: list[int] = []  # where the run goes on over a space that only rows of amounts may have
        named = False  # its first row is there as their column names: it does not count as one of the rows a table needs

        def close():
            if not cell_lines:
                # When the whole run is no table, it may be one without its column names, or its parts between the wide spaces.
                for start, end, leading in _table_runs(run, height, rtl):
                    cuts = [i for i in wide if start < i < end]
                    for ends in ([start, end], [start, *cuts[:1], end], [start, *cuts, end]):
                        before = len(lists) if lists is not None else 0
                        made = []
                        for a, b in zip(ends, ends[1:]):
                            if b - a < MIN_ROWS + (named and a == 0):
                                continue
                            table = _table([[row] for row in run[a:b]], GUTTER_HEIGHTS * height, rtl, layout,
                                           column_lists=lists)
                            if table is not None:
                                if a == start:
                                    table.leading_form_words = {id(w) for row in leading for p in row for w in p.words}
                                made.append(table)
                        if made or lists is not None and len(lists) > before:
                            found_tables.extend(made)
                            break
                return
            core = [row for row in run if len(row) >= 2]
            if len(core) < MIN_ROWS:
                return
            best: list[TableRows] = []
            for gutter in (GUTTER_HEIGHTS, GUTTER_NARROW):  # a narrower strip between columns, when the first leaves two pieces in one
                width = gutter * height
                lean = _leaning(core, width)
                groups = [g for a, b, _ in _table_runs(run, height, rtl, lean)
                          for g in _logical(run[a:b], height, width, lean, rtl) if sum(len(r[0]) >= 2 for r in g) >= MIN_ROWS]
                built = [_table(g, width, rtl, layout, lean) for g in groups]
                made = []
                for g, t in zip(groups, built):
                    made += [t] if t is not None else _parts(g, width, rtl, layout, lean)
                if sum(len(t.lines) for t in made) > sum(len(t.lines) for t in best):
                    best = made
                if all(t is not None for t in built):
                    break
            found_tables.extend(best)

        for row in rows:
            over = sum(len(p.words) > MAX_CELL_WORDS for p in row)
            short = not over or cell_lines and over == 1 and len(row) >= 3 and all(len(p.words) <= LONG_CELL_WORDS for p in row)
            cellish = len(row) >= 2 and short
            space = (_top(row) - _bottom(run[-1])) / height if run else 0.0
            if source_box is not None and cellish and run and space > NEAR:
                # Levelling can shrink each row's envelope and open a new gap
                # between two rows of the same table. Keep the spacing evidence
                # from the source scan while assigning cells in level geometry.
                space = min(space, _source_row_gap(run[-1], row, source_box) / height)
            near = run and space <= NEAR
            if cellish and run and not near and not cell_lines and space <= NEAR_AMOUNTS and _label_and_amounts(row, rtl) and (
                    _label_and_amounts(run[-1], rtl) or len(run) == 1 and _names(run[0], row, boxes, rtl=rtl)):
                named = named or not _label_and_amounts(run[-1], rtl)
                wide.append(len(run))
                run.append(row)
                continue
            if cellish and (not run or near):
                run.append(row)
                continue
            if cell_lines and run and near and len(row) == 1 and short:
                run.append(row)  # perhaps the next line of a cell: ``_logical`` decides
                continue
            close()
            run, wide, named = [row] if cellish else [], [], False
        close()
        return found_tables

    tables = find(pieces)
    flat = flat and not cell_lines
    sides = _sides(pieces, height, flat=flat, rtl=rtl) if tables and (cell_lines or flat) else None
    by_rule = False
    if sides is None and tables and (flat or cell_lines) and rulings is not None:
        sides = _divided(pieces, height, [(rule.pos * scale, rule.start * scale, rule.end * scale) for rule in rulings()[1]],
                         verse_only=not flat)
        by_rule = sides is not None
    parts = [find(side) for side in sides] if sides else []
    if sum(bool(part) for part in parts) >= 2 or sides and (flat or by_rule):
        tables = [table for part in parts for table in part]
        if flat:
            for side, part in zip(sides, parts):
                for table in part:
                    table.column = min(p.bbox[0] for p in side), max(p.bbox[2] for p in side)
    # A line cut across a table's edge (part in the table, part out) would lose words: such a table is dropped.
    out = []
    for table in tables:
        held = {id(p) for row in table.rows for cell in row for p in cell}
        # A piece given twice goes with the table that holds its twin, and is not read again.
        repeats = [dup for dup, twin in twins if id(twin) in held]
        for dup in repeats:
            if not any(dup.line is line for line in table.lines):
                table.lines.append(dup.line)
        taken = {id(w) for row in table.rows for cell in row for p in cell for w in p.words} | {id(w) for d in repeats for w in d.words}
        if all(id(w) in taken for line in table.lines for w in line.words):
            table.duplicates = len(repeats)
            out.append(table)
    if out and not cell_lines and any(_period_name(piece.text) for piece in pieces):
        _add_period_names(out, _rows(pieces), boxes, rtl, height)
    if cell_lines:
        if rtl and rulings is not None:
            return [table for table in out if len(table.rows[0]) < 3 or not _numbered_verse(table, scale, rulings)]
        return out
    from heocr.pdf.ocrheaders import with_wrapped_headings

    out = with_wrapped_headings(out, lines, height, scale, rtl, boxes, rulings)
    if flat and not layout:
        taken = {id(line) for table in out for line in table.lines}
        taken.update(id(piece.line) for group in lists or () for piece in group)
        out.extend(_headed_rows(_rows([p for p in pieces if id(p.line) not in taken]), height,
                                rtl, GUTTER_HEIGHTS * height, boxes))
    return out
