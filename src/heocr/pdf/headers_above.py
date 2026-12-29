"""Column names of a dense scanned number table that were left above it: the lines close above its first row."""

from __future__ import annotations

from dataclasses import replace
import re
from statistics import median

from heocr.pdf.numeric_headers import _body, _number, _pieces, _x
from heocr.pdf.ocrrows import TableRows

CLOSE = 1.6  # figure heights: lines of one header are no further apart than this
NEAR = 0.7  # figure heights: words this near are one phrase
ASIDE = 1.5  # figure heights: a name's lines share their middle, a heading over several columns stands further aside
OTHER = 0.25  # of the letters above a table are in its second language, at least


def _y(word):
    return (word.bbox[1] + word.bbox[3]) / 2


def _lines(words, h):
    """A cell's words as text lines, from the top."""
    lines = []
    for word in sorted(words, key=_y):
        if lines and _y(word) - _y(lines[-1][-1]) <= 0.5 * h:
            lines[-1].append(word)
        else:
            lines.append([word])
    return lines


def _amount(text) -> bool:
    """A figure that is no year and no column number."""
    return _number(text) and len(re.findall(r"\d", text)) > 2 and not re.fullmatch(r"\D*(1[5-9]|20)\d\d\D*", text)


def _two_languages(names, h) -> bool:
    """Whether column names are given in Hebrew and again in English, on lines of their own. ``names``: the words of each."""
    def languages(words):
        found = set()
        for one in _lines(words, h):
            text = " ".join(w.text for w in one)
            hebrew, latin = bool(re.search("[א-ת]", text)), bool(re.search("[A-Za-z]{2}", text))
            if hebrew != latin:
                found.add(hebrew)
        return len(found) == 2

    return sum(map(languages, names)) >= 2


def _half(names, above) -> bool:
    """Whether the names are in one language and a good part of the lines above the table in the other: then the names were
    found in one language of two."""
    def count(words):
        text = "".join(w.text for w in words)
        return len(re.findall("[א-ת]", text)), len(re.findall("[A-Za-z]", text))

    hebrew, latin = count([w for words in names for w in words])
    all_hebrew, all_latin = count([w for words in above for w in words])
    total = OTHER * (all_hebrew + all_latin)
    return hebrew > 9 * latin and all_latin > total or latin > 9 * hebrew and all_hebrew > total


def _aside(row, taken, h) -> bool:
    """Whether the phrases above a one-line header stand beside the middle of its names: they are headings of several columns."""
    def middle(words):
        return (min(w.bbox[0] for w in words) + max(w.bbox[2] for w in words)) / 2

    steps = []
    for k, cell in enumerate(row):
        name, phrase = [w for piece in cell for w in piece.words], [w for _, cells in taken for w in cells[k]]
        if name and phrase:
            steps.append(abs(middle(name) - middle(phrase)))
    return len(steps) >= 2 and median(steps) > ASIDE * h


def _over_several(cells, names, h) -> bool:
    """Whether a line of phrases holds a heading of several columns: it stands beside the name below it, on the side of a
    column with a name of its own. ``cells``, ``names``: the words of each column, in this line and below it."""
    def ends(words):
        return min(w.bbox[0] for w in words), max(w.bbox[2] for w in words)

    for k, phrase in enumerate(cells):
        if not phrase or not names[k]:
            continue
        (a, b), (c, d) = ends(phrase), ends(names[k])
        step = (a + b - c - d) / 2
        beside = k + (1 if step > 0 else -1)
        # The lines of one name share their middle, or an edge where names are set to one side.
        if (abs(step) > ASIDE * h and min(abs(a - c), abs(b - d)) > 0.5 * h
                and 0 <= beside < len(cells) and names[beside] and not cells[beside]):
            return True
    return False


def with_lines_above(table: TableRows, others, rtl: bool) -> TableRows | None:
    """The table with the lines of its header that were left above it: lines close above one another,
    each phrase over one column only, and names for most columns between them. A title runs over several columns."""
    places = table.cell_boxes
    n = len(places[0])
    bounds = sorted(places[0])
    edges = [b[0] for b in bounds] + [bounds[-1][2]]
    cut = _body(table.rows)
    figures: list[list] = [[] for _ in range(n)]
    for row in table.rows[cut:]:
        for k, cell in enumerate(row):
            figures[n - 1 - k if rtl else k].extend(w for piece in cell for w in piece.words if _number(w.text))
    if cut > 3 or sum(len(column) >= 3 for column in figures) < 3:
        return None
    h = median(w.bbox[3] - w.bbox[1] for column in figures for w in column)
    centres = [median(map(_x, f)) if len(f) >= 3 else (a + b) / 2 for f, a, b in zip(figures, edges, edges[1:])]
    inside = [w for row in table.rows[: cut + 1] for cell in row for piece in cell for w in piece.words]
    top = min(w.bbox[1] for w in inside)
    sources = {id(w): line for line in others for w in line.words}
    above = _lines([w for line in others for w in line.words if _y(w) < top and edges[0] - 2 * h <= _x(w) <= edges[-1] + 2 * h], h)
    taken, heading = [], None  # ``heading``: the place in ``taken`` of the first line with a heading of several columns
    below: list[list] = [[] for _ in range(n)]  # the last line of names, for each column
    for row in table.rows[:cut][:1]:
        for k, cell in enumerate(row):
            below[n - 1 - k if rtl else k].extend(w for piece in cell for w in piece.words)
    for words in reversed(above):
        if top - max(w.bbox[3] for w in words) > CLOSE * h:
            break
        phrases: list[list] = []
        for w in sorted(words, key=lambda w: w.bbox[0]):
            if phrases and w.bbox[0] - max(x.bbox[2] for x in phrases[-1]) <= NEAR * h:
                phrases[-1].append(w)
            else:
                phrases.append([w])
        # A phrase that stands wholly beside the table is a note or a page number.
        phrases = [p for p in phrases if p[0].bbox[0] < edges[-1] and max(w.bbox[2] for w in p) > edges[0]]
        words = [w for p in phrases for w in p]
        if not words or sum(_amount(w.text) for w in words) >= 3:
            break  # a row of figures, of this table or of one above it
        cells: list[list] = [[] for _ in range(n)]
        for phrase in phrases:
            left, right = phrase[0].bbox[0], max(w.bbox[2] for w in phrase)
            if sum(left < x < right for x in centres) > 1:
                break
            k = min(range(n), key=lambda i: abs(centres[i] - (left + right) / 2))
            cells[k].extend(phrase)
        else:
            if heading is None and _over_several(cells, below, h):
                heading = len(taken)
            below = [cell or name for cell, name in zip(cells, below)]
            top = min(w.bbox[1] for w in words)
            taken.append((words, cells))
            continue
        break

    def drop_title():
        while taken and sum(map(bool, taken[-1][1])) < 2:  # one phrase on top can be a short title
            taken.pop()

    def joined():
        names: list[list] = [[] for _ in range(n)]
        for _, cells in taken:
            for k, words in enumerate(cells):
                names[k].extend(words)
        for row in table.rows[:cut]:
            for k, cell in enumerate(row):
                for piece in cell:
                    names[n - 1 - k if rtl else k].extend(piece.words)
                    sources.update((id(w), piece.line) for w in piece.words)
        return names

    drop_title()  # first: a title is no sign of names in two languages
    if heading is not None and not _two_languages(joined(), h):  # with a row for each printed line a heading joins no name
        taken = taken[:heading]
    drop_title()
    if not taken or len({k for _, cells in taken for k in range(n) if cells[k]}) < max(3, n / 2):
        return None
    # The names are wrapped, each at its own heights: one cell for each column, down to the first figures.
    names = joined()
    if _half(names, above) or cut == 1 and _aside(table.rows[0][::-1] if rtl else table.rows[0], taken, h):
        return None
    top, low = min(w.bbox[1] for words, _ in taken for w in words), places[cut][0][1]
    order = range(n - 1, -1, -1) if rtl else range(n)

    def header_boxes(y0, y1):
        # A padded grid can start above the names. Keep its cells in place and
        # stop the added row at its own top when there is no gap to fill.
        return [[edges[k], y0, max(edges[k], edges[k + 1]), max(y0, y1)] for k in order]

    if _two_languages(names, h):  # such tables are made with a row for each printed line
        tops = [min(w.bbox[1] for w in words) for words, _ in reversed(taken)] + [places[0][0][1]]
        rows = [[_pieces([cells[k]] if cells[k] else [], sources) for k in order] for _, cells in reversed(taken)] + table.rows
        boxes = [header_boxes(a, b) for a, b in zip(tops, tops[1:])] + places
    else:
        rows = [[_pieces(_lines(names[k], h), sources) for k in order], *table.rows[cut:]]
        boxes = [header_boxes(top, low), *places[cut:]]
    placed = {id(w) for words, _ in taken for w in words}
    # A line that also holds a note beside the table is not the table's: the reader keeps the rest of it (``ocrrows.lines_left``).
    used = {id(line) for line in others if line.words and all(id(w) in placed for w in line.words)}
    return replace(table, rows=rows, cell_boxes=boxes, lines=[*(line for line in others if id(line) in used), *table.lines])
