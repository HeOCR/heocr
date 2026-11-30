"""Rows of an unruled table on a page read by OCR.

Tesseract reads a page block by block. On an unruled table (amounts, dates and codes in columns, with
no rulings for ``ocrtables`` to find) each column can be a block of its own, so the table came out
column by column: every cell of the first column, then every cell of the next. Its words and numbers
were there, in an order no reader of the page would follow.

This module finds such tables in the OCR result, from geometry only, and gives their cells back in
rows:

- **Pieces.** The page's words are cut into pieces at column gaps (``COLUMN_GAP_HEIGHTS`` line heights,
  at least ``COLUMN_GAP_MIN_PT``), each keeping Tesseract's word order.
- **Rows.** A Tesseract line's pieces stay in one row. A line joins the row it overlaps most, when that
  overlap is at least ``SAME_ROW`` of the smaller height.
- **Runs.** Several short rows establish a possible table. Adjacent rows with longer cells must
  fit the same gutters and have a corroborating amount column. An unresolved neighboring row
  that continues a table lane prevents a partial claim.
- **Side-by-side lists.** A dominant middle gutter between independently read panels prevents
  one table claim from joining them.
- **Read apart.** A run is a table only when Tesseract read it apart: at least ``SPLIT_ROWS`` of its rows
  are made of two Tesseract lines or more. A table Tesseract read row by row keeps its order.
- **Columns.** The run's gutters, strips free of ink in every row, at least ``GUTTER_HEIGHTS`` line
  heights wide. A row that puts two pieces in one column makes the run unstable, and it is left as
  Tesseract read it.
- **Every word once.** A number Tesseract split over two blocks, and read again whole, can give the same
  reading twice; the repeat is dropped (``duplicates``). A line cut across the table's edge would lose
  words, so such a table is left as read.
"""

from __future__ import annotations

import re
import statistics
from dataclasses import dataclass, field

from heocr.ocr.tesseract import OcrLine, OcrWord

COLUMN_GAP_HEIGHTS = 2.5
COLUMN_GAP_MIN_PT = 24.0
MIN_ROWS = 3
MAX_CELL_WORDS = 4
NEAR = 1.5  # line heights between one row's bottom and the next row's top
SAME_ROW = 0.5  # two pieces are one row when their vertical overlap is at least this share of the smaller
# A gutter, free of ink in every row of the run, is at least this many line heights wide. It can be
# narrower than a column gap: two date columns side by side are a line height apart, and Tesseract
# already reads them as lines of their own.
GUTTER_HEIGHTS = 0.8
PANEL_GAP_HEIGHTS = 3.0
PANEL_GAP_RATIO = 1.8
SPLIT_ROWS = 0.5  # at least this share of a run's rows is made of two Tesseract lines or more
LEFTOVER_CHARS = 3  # at most this many characters left over inside a number's box
DUPLICATE_OVERLAP = 0.9  # a piece whose text is in another's, with this share of its box inside the other's, is that piece again
_AMOUNT = re.compile(r"[₪$€+−-]?\s*\d[\d.,:/−–-]*\s*[%₪$€]?")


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

    @property
    def bbox(self) -> list[float]:
        boxes = [p.bbox for row in self.rows for cell in row for p in cell]
        return [min(b[0] for b in boxes), min(b[1] for b in boxes), max(b[2] for b in boxes), max(b[3] for b in boxes)]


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


def _gutters(rows: list[list[Piece]], width: float) -> list[tuple[float, float]]:
    spans = sorted((p.bbox[0], p.bbox[2]) for row in rows for p in row)
    left, right = spans[0][0], max(s[1] for s in spans)
    out, reach = [], left
    for x0, x1 in spans:
        if x0 - reach >= width:
            out.append((reach, x0))
        reach = max(reach, x1)
    return [g for g in out if g[0] > left and g[1] < right]


def _band(piece: Piece, gutters) -> int:
    centre = (piece.bbox[0] + piece.bbox[2]) / 2
    return sum(1 for g in gutters if (g[0] + g[1]) / 2 < centre)


def _text_cell(text: str) -> bool:
    return sum(ch.isalpha() for ch in text) > sum(ch.isdecimal() for ch in text)


def _lane_kind(lane, row_count):
    if len(lane) >= .5 * row_count:
        if sum(bool(_AMOUNT.fullmatch(text)) for text in lane) >= .75 * len(lane):
            return "amount"
        if sum(_text_cell(text) for text in lane) >= .75 * len(lane):
            return "label"
    return None


def _separate_panels(grid, gutters, height, lanes):
    """Decline independently read panels unless one side is the table's amount columns."""
    widths = [right - left for left, right in gutters]
    for i in range(1, len(gutters) - 1):
        width = widths[i]
        if width < PANEL_GAP_HEIGHTS * height or width < PANEL_GAP_RATIO * max(widths[:i] + widths[i+1:]):
            continue
        left_lanes, right_lanes = lanes[:i + 1], lanes[i + 1:]
        if (("label" in left_lanes and all(kind == "amount" for kind in right_lanes))
                or ("label" in right_lanes and all(kind == "amount" for kind in left_lanes))):
            continue
        left = {id(piece.line) for row in grid for cell in row[:i + 1] for piece in cell}
        right = {id(piece.line) for row in grid for cell in row[i + 1:] for piece in cell}
        if left.isdisjoint(right):
            return True
    return False


def _short_row(row):
    return all(len(piece.words) <= MAX_CELL_WORDS for piece in row)


def _continues_lane(single, edge):
    """A nearby single piece from an aligned OCR column may be an incomplete row."""
    left, _, right, _ = single.bbox
    return any(
        single.line.paragraph[0] == piece.line.paragraph[0]
        and min(right, piece.bbox[2]) - max(left, piece.bbox[0]) >= .5 * min(right - left, piece.bbox[2] - piece.bbox[0])
        for piece in edge
    )


def _table(run: list[list[Piece]], width: float, rtl: bool, layout: bool, neighbors) -> TableRows | None:
    # Tesseract's order is wrong only where it read the columns apart: a row put together from lines of
    # its own. When most rows are one line each (cut at a wide gap), Tesseract read the table row by row,
    # and its order stands.
    split = sum(1 for row in run if len({id(p.line) for p in row}) >= 2) >= SPLIT_ROWS * len(run)
    if not split and not layout:
        return None
    gutters = _gutters(run, width)
    if not gutters:
        return None
    count = len(gutters) + 1
    grid = []
    for row in run:
        cells: list[list[Piece]] = [[] for _ in range(count)]
        for piece in row:
            band = _band(piece, gutters)
            if cells[band]:
                return None  # two pieces of one row in one column: the columns are not stable
            cells[band].append(piece)
        grid.append(cells)
    populated = [[cell[0].text for cell in col if cell] for col in zip(*grid, strict=True)]
    lanes = [_lane_kind(col, len(run)) for col in populated]
    if _separate_panels(grid, gutters, width / GUTTER_HEIGHTS, lanes):
        return None
    for single, edge in neighbors:
        if _continues_lane(single, edge):
            # A wrapped label or adjacent heading can sit on its own baseline.
            # Keep it in body text when the aligned lane and several amount
            # columns independently support the table's complete rows.
            if (lanes.count("amount") < 3 or lanes[_band(single, gutters)] != "label"
                    or not _text_cell(single.text)):
                return None
    if not split or not all(_short_row(row) for row in run):
        # An amount column corroborates an extended region or a row-wise engine reading.
        support = max(3, (.5 if split else .75) * len(run))
        if not any(sum(bool(_AMOUNT.fullmatch(text)) for text in col) >= support for col in populated):
            return None
    lines = []
    for row in run:
        for piece in row:
            if not any(piece.line is line for line in lines):
                lines.append(piece.line)
    return TableRows([row[::-1] for row in grid] if rtl else grid, lines)


def table_rows(lines: list[OcrLine], scale: float, rtl: bool, *, layout: bool = False) -> list[TableRows]:
    """Unruled tables in an OCR result whose ``scale`` is pixels per point. A line any of whose words
    falls in a table belongs to it whole: a table is returned only when every word of its lines is
    one of its cells' words."""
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
    rows = _rows(pieces)
    tables: list[TableRows] = []
    first = None

    def close(start, stop):
        run = rows[start:stop]
        if sum(_short_row(row) for row in run) < MIN_ROWS:
            return
        neighbors = []
        if start and _top(run[0]) - _bottom(rows[start - 1]) <= NEAR * height:
            neighbors.append((rows[start - 1], run[0]))
        if stop < len(rows) and _top(rows[stop]) - _bottom(run[-1]) <= NEAR * height:
            neighbors.append((rows[stop], run[-1]))
        singles = [(row[0], edge) for row, edge in neighbors if len(row) == 1]
        table = _table(run, GUTTER_HEIGHTS * height, rtl, layout, singles)
        if table is not None:
            tables.append(table)

    for i, row in enumerate(rows):
        multi = len(row) >= 2
        if first is not None and (not multi or _top(row) - _bottom(rows[i - 1]) > NEAR * height):
            close(first, i)
            first = None
        if first is None and multi:
            first = i
    if first is not None:
        close(first, len(rows))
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
    return out
