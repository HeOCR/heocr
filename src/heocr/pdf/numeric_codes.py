"""A column of codes beside the row names of a number sheet: "Code | Industry", or the same in Hebrew at the other edge.

The sheet's columns come from its figures, and all text on one side of them is one column. Where short codes stand at the
outer edge with an empty strip between them and the names, they are a column of their own.
"""

from __future__ import annotations

from dataclasses import replace
import re
from statistics import median

from heocr.pdf.numeric_grid import _number
from heocr.pdf.numeric_wraps import _name_lines, _words
from heocr.pdf.ocrrows import Piece, TableRows

LINES = 5  # lines of the names with a code before them, at least ...
SHARE = 0.3  # ... and this share of all of them
STRIP = 0.5  # figure heights: the empty strip is this wide, at least; it is little more than a space between words ...
CLEAR = 1.0  # ... so below this width other lines have to show it too: names behind it with no code, or with a short one
SHOWN = 2  # that stands this far off, as where codes are centred. Such lines, at least
ACROSS = 0.1  # of the lines run over the strip, at most
CODES = 2  # columns of codes at one edge, at most
WORDS = 4  # of one code, at most: "16, 17, 18"
TILT = 0.02  # of a page that lies a little turned, at most: how far an edge runs sideways, per pixel down
COUNTED = 0.7  # of the numbers follow the one before, at least, where they only number the rows
_CODE = re.compile(r"(?!(18|19|20)\d\d$)\d{1,4}([-–,./]+\d{0,4})*|[A-Z]([-–,][A-Z\d]+)*([-–,]\d+)*")


def _upright(word, k, tilt) -> float:
    """The word's left (0) or right (2) edge, had the page not been turned."""
    return word.bbox[k] - tilt * (word.bbox[1] + word.bbox[3]) / 2


def _tilt(lines, height, side) -> float:
    """How far the edge where the names start runs sideways per pixel down, from the lines with a code before the name."""
    edge = []
    for words in lines:
        ordered = sorted(words, key=lambda w: side * w.bbox[0 if side > 0 else 2])
        coded = [bool(_CODE.fullmatch(w.text.strip("\u200e\u200f|.,"))) for w in ordered]
        if coded and coded[0] and not all(coded):
            name = ordered[coded.index(False)]
            edge.append((name.bbox[0 if side > 0 else 2], (name.bbox[1] + name.bbox[3]) / 2))
    slopes = [(b[0] - a[0]) / (b[1] - a[1]) for i, a in enumerate(edge) for b in edge[i + 1 :] if b[1] - a[1] >= 3 * height]
    tilt = median(slopes) if len(edge) >= LINES and slopes else 0.0
    return tilt if abs(tilt) <= TILT else 0.0


def _strip(lines, height, side, words_of_code, tilt=0.0):
    """Where the strip between codes and names is, with the first and the last line that has a code, or None. ``side``: 1
    when the outer edge is the left one, else -1. ``words_of_code``: how many words a code can have; what follows is a name."""
    found = []  # for each line: where its codes end and where its names start, from the outer edge on
    for words in lines:
        spans = []
        for w in words:
            text = w.text.strip("\u200e\u200f|.,")
            code = bool(_CODE.fullmatch(text))
            if code or len(text) > 1:  # a speck at the edge is neither
                low, high = sorted((side * _upright(w, 0, tilt), side * _upright(w, 2, tilt)))
                spans.append((low, high, code))
        spans.sort()
        k = next((k for k, span in enumerate(spans) if not span[2] or k == words_of_code), len(spans))
        if spans:
            found.append((spans[k - 1][1] if k else None, spans[k][0] if k < len(spans) else None))
    pairs = [r for r, (code, name) in enumerate(found) if code is not None and name is not None]
    if len(pairs) < LINES:
        return None
    # Titles stand above the first code, notes below the last one.
    found = found[pairs[0] : pairs[-1] + 1]
    if sum(code is not None for code, _ in found) < SHARE * len(found):
        return None
    ends, starts = sorted(code for code, _ in found if code is not None), sorted(name for _, name in found if name is not None)
    low, high = ends[int((1 - ACROSS) * (len(ends) - 1))], starts[int(ACROSS * (len(starts) - 1))]
    shown = sum(name is not None and name >= high and (code is None or name - code >= CLEAR * height) for code, name in found)
    if high - low < STRIP * height or high - low < CLEAR * height and shown < SHOWN:
        return None
    return side * (low + high) / 2, pairs[0], pairs[-1]


def _counted(lines, side) -> bool:
    """Whether the lines are numbered 1, 2, 3 ... The count can start again, and with dots ("21.") it can go on from another page."""
    first = [min(words, key=lambda w: side * w.bbox[0 if side > 0 else 2]).text.strip("\u200e\u200f|,()") for words in lines if words]
    first = [text for text in first if re.fullmatch(r"\.?\d{1,3}\.?", text)]
    count = [int(text.strip(".")) for text in first]
    steps = sum(b in (a + 1, a + 2, 1) for a, b in zip(count, count[1:]))  # a number can be missing or misread
    dotted = sum("." in text for text in first)
    if len(count) < 2 or steps < COUNTED * (len(count) - 1):
        return False
    return 2 * dotted > len(first) or min(count) <= 2 and median(count) <= len(count)  # 111, 112, 113 are codes


def _two_headings(cell, outer) -> bool:
    """Whether one row of the heading has a word over the codes (``outer``) and one over the names."""
    lettered = [id(w) in outer for w in _words([cell]) if any(map(str.isalpha, w.text))]
    return any(lettered) and not all(lettered)


def _only_codes(lines) -> bool:
    coded = [all(_CODE.fullmatch(w.text.strip("\u200e\u200f|.,")) for w in words) for words in lines]
    return sum(coded) >= LINES and 2 * sum(coded) > len(coded)


def _outside(cell, cut, strip, side, height, tilt=0.0) -> set[int]:
    """The words of the cell that stand in the column of codes. A line of text that runs over the strip, as titles and notes
    do, stays whole with the names."""
    held: set[int] = set()
    for words in _name_lines(cell, height):
        outer = [w for w in words if side * (_upright(w, 0, tilt) + _upright(w, 2, tilt)) / 2 < side * cut]
        inner = [w for w in words if side * (_upright(w, 0, tilt) + _upright(w, 2, tilt)) / 2 >= side * cut]
        ends = [side * w.bbox[2 if side > 0 else 0] for w in outer]
        if outer and (not inner or min(side * w.bbox[0 if side > 0 else 2] for w in inner) - max(ends) >= strip):
            held.update(id(w) for w in outer)
    return held


def apart(table: TableRows) -> TableRows:
    """The table with a column for the codes at each edge that has them, or the table itself."""
    if not table.cell_boxes or table.spans or table.rowspans:
        return table
    figures = [[w for w in _words(row) if _number(w.text)] for row in table.rows]
    body = [r for r, found in enumerate(figures) if len(found) >= 3]
    if not body:
        return table
    height = median(w.bbox[3] - w.bbox[1] for found in figures for w in found)
    rows, boxes = table.rows, table.cell_boxes
    rightward = boxes[0][0][0] < boxes[0][-1][0]
    for last in (True, False):
        side = 1 if last != rightward else -1
        stands = False  # whether a column of codes stands at this edge already
        for deep in range(CODES):  # the second column of codes stands inside the first
            c = len(rows[0]) - 1 - deep if last else deep
            lines = [(r, line) for r in range(body[0], body[-1] + 1) for line in _name_lines(rows[r][c], height)]
            # A single word first: the names it stands before can be a second column of codes.
            texts = [line for _, line in lines]
            for tilt in (_tilt(texts, height, side), 0.0):
                if found := _strip(texts, height, side, 1, tilt) or _strip(texts, height, side, WORDS, tilt):
                    break
            if found is None:
                if not _only_codes(texts):
                    break
                stands = True
                continue  # the names can have a second one before them
            cut, first, end = found
            inside = range(lines[first][0], lines[end][0] + 1)
            # Outside the codes' rows, a title can have a space between two words just there.
            outer = [_outside(row[c], cut, (STRIP if r in inside else CLEAR) * height, side, height, tilt) for r, row in enumerate(rows)]
            heads = [r for r in range(inside[0]) if r not in body]  # a row of totals can stand above the first code
            if _counted(texts, side) and not any(_two_headings(rows[r][c], outer[r]) for r in heads):
                break  # the rows are numbered, under the heading of the names
            if stands and not (any(outer[r] for r in heads) and any(_words([rows[r][c + 1 if last else c - 1]]) for r in heads)):
                break  # without a heading over each, the two can be one column
            new, places = [], []
            for row, box, held in zip(rows, boxes, outer):
                codes, names = ([Piece(piece.line, words) for piece in row[c] if (words := [w for w in piece.words if (id(w) in held) == own])]
                                for own in (True, False))
                a, top, b, bottom = box[c]
                at = min(max(cut + tilt * (top + bottom) / 2, a), b)
                left, right = [a, top, at, bottom], [at, top, b, bottom]
                pair = [(codes, left), (names, right)] if side > 0 else [(names, left), (codes, right)]
                if not rightward:
                    pair.reverse()
                new.append([*row[:c], *(cells for cells, _ in pair), *row[c + 1 :]])
                places.append([*box[:c], *(place for _, place in pair), *box[c + 1 :]])
            rows, boxes = new, places
    return table if rows is table.rows else replace(table, rows=rows, cell_boxes=boxes)


def divided(whole: TableRows, table: TableRows) -> TableRows | None:
    """The cells of ``whole`` that ``apart`` took to pieces in ``table``, as they were, one in a row. None if there is none."""
    held = {tuple(map(id, piece.words)) for row in table.rows for cell in row for piece in cell}
    cells = [cell for row in whole.rows for cell in row if any(tuple(map(id, piece.words)) not in held for piece in cell)]
    return replace(whole, rows=[[cell] for cell in cells], spans={}, rowspans={}, cell_boxes=None, header_rows=0) if cells else None
