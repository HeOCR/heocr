"""Number tables that stand below each other on a scanned page, which the page's one grid of figures runs into one.

Tables cut from one publication have the same columns, so one grid fits them all. What tells them apart is the heading: its
column names are printed again, each over its own column, below the figures of the table before. The lines between those
figures and the names are the next table's title, and go back to the text of the page.
"""

from __future__ import annotations

from dataclasses import replace
from difflib import SequenceMatcher
import re

from heocr.pdf.ocrrows import Piece, TableRows, lines_left

NAMES = 3  # words of the first heading, at least, that come back ...
NAMED_COLUMNS = 2  # ... in this many columns, at least
AGAIN = 0.6  # of the first heading's words come back over the same columns, at least ...
AGAIN_TITLED = 0.3  # ... or this much, where that much of the page's title comes back above them
WHOLE = 0.9  # ... and this much where no title stands between
ALIKE = 0.75  # two readings of one word are this alike, at least
PHRASE = 3.0  # line heights: words of a title stand no further apart; the names of columns do
BROAD = 0.3  # of the table's width: a line that runs over several columns is this wide, at least
FIGURE_ROWS = 2  # each table has, at least
_FIGURE = re.compile(r"\W*\d[\d.,:/]*\W*")
_NAME = re.compile(r"[^\W\d_]{2,}")


def _text(cell):
    return " ".join(word.text for piece in cell for word in piece.words)


def _figures(row) -> bool:
    """Whether the row is one of figures: most of its filled cells are, and two at least."""
    texts = [text for text in map(_text, row) if any(ch.isalnum() for ch in text)]
    count = sum(bool(_FIGURE.fullmatch(text)) for text in texts)
    return count >= 2 and 2 * count >= len(texts)


def _names(text):
    return _NAME.findall(text.replace('"', "").replace("״", ""))


def _among(name, names) -> bool:
    return any(name == other or SequenceMatcher(None, name, other).ratio() >= ALIKE for other in names)


def _slice(table: TableRows, rows) -> TableRows:
    """The table's ``rows``, with the lines whose words stand in them."""
    held = {id(word) for r in rows for cell in table.rows[r] for piece in cell for word in piece.words}
    return replace(table, rows=[table.rows[r] for r in rows], cell_boxes=[table.cell_boxes[r] for r in rows],
                   lines=[line for line in table.lines if any(id(word) in held for word in line.words)])


def _share(names, rows) -> float:
    """How much of ``names`` (by column) the rows have again, each name in its own column."""
    there = [[name for row in rows for name in _names(_text(row[c]))] for c in range(len(names))]
    found = [c for c, column in enumerate(names) for name in column if _among(name, there[c])]
    if len(found) < NAMES or len(set(found)) < NAMED_COLUMNS:
        return 0.0
    return len(found) / sum(map(len, names))


def _phrase(row) -> bool:
    """Whether the row's words are one line of text, with no wide gap: a title, not the names of several columns."""
    words = sorted((word.bbox for cell in row for piece in cell for word in piece.words if any(ch.isalnum() for ch in word.text)),
                   key=lambda box: box[0])
    height = max((box[3] - box[1] for box in words), default=0)
    return all(b[0] - a[2] <= PHRASE * height for a, b in zip(words, words[1:]))


def without_edge_prose(table: TableRows) -> TableRows:
    """Leave paragraphs above and below a fitted grid to the text reader.

    A pair of numbers in a sentence can extend the fit beyond the table. Look at
    whole OCR lines, before fitting headers or joining wrapped rows. A short
    heading or final line can stand outside the paragraph, but never extend the
    cut inward over a column name or the continuation of a row label.
    """
    if not table.cell_boxes or len(table.cell_boxes[0]) < 3 or table.spans or table.rowspans:
        return table
    rows = table.rows
    places = sorted(table.cell_boxes[0])
    width = places[-1][2] - places[0][0]
    cuts = [box[0] for box in places[1:]]

    def edge(indices, above):
        count = take = 0
        for distance, i in enumerate(indices, 1):
            row = rows[i]
            pieces = [piece for cell in row for piece in cell]
            if not pieces or not _phrase(row):
                break
            line = pieces[0].line
            if any(piece.line is not line for piece in pieces) or sum(len(p.words) for p in pieces) != len(line.words):
                break
            words = [w for w in line.words if any(c.isalnum() for c in w.text)]
            names = sum(bool(_NAME.search(w.text)) for w in words)
            if not names or 2 * names < len(words):
                break
            a, _, b, _ = line.bbox
            if names < 6 or b - a < BROAD * width or sum(a < x < b for x in cuts) < 2:
                continue
            # A grid cut through a word contradicts the reading as separate labels.
            if any(word.bbox[0] < x < word.bbox[2] for word in words for x in cuts):
                count += 1
                take = distance
            # A line in between may happen to fit the cuts. It gives no evidence itself.
        if count < 2 or take == len(rows):
            return 0
        # A side-by-side paragraph can share a baseline with real cells.
        # Require white space between the last prose line and the grid.
        near = rows[indices[take]]
        boxes = [piece.bbox for cell in near for piece in cell]
        if not boxes:
            return 0
        last = next(piece.line for cell in rows[indices[take - 1]] for piece in cell)
        _, top, _, bottom = last.bbox
        gap = min(box[1] for box in boxes) - bottom if above else top - max(box[3] for box in boxes)
        return take if gap >= (bottom - top) / 2 else 0

    first = edge(range(len(rows)), True)
    end = len(rows) - edge(range(len(rows) - 1, -1, -1), False)
    if (not first and end == len(rows)) or sum(_figures(row) for row in rows[first:end]) < FIGURE_ROWS:
        return table
    return _slice(table, range(first, end))


def _title_line(row, places) -> bool:
    """Whether the row's form is a title's: one phrase, which runs over several columns or stands in the middle of the table."""
    boxes = [word.bbox for cell in row for piece in cell for word in piece.words if any(ch.isalnum() for ch in word.text)]
    if not boxes or not _phrase(row):
        return False
    left, right = min(box[0] for box in boxes), max(box[2] for box in boxes)
    edges = min(box[0] for box in places), max(box[2] for box in places)
    return (right - left >= BROAD * (edges[1] - edges[0]) and sum(left < (box[0] + box[2]) / 2 < right for box in places) > 1
            or abs(left + right - sum(edges)) / 2 <= max(box[3] - box[1] for box in boxes))


def _above(table: TableRows, others):
    """The loose lines above the grid, as rows of its columns, from the top: ``(title, heading)``. The first table's upper
    column names can stand there too: they are the lines below the last one that has the form of a title."""
    places, top = table.cell_boxes[0], table.bbox[1]
    words = [(word, line) for line in others for word in line.words if (word.bbox[1] + word.bbox[3]) / 2 < top]
    lines, last = [], None
    for word, line in sorted(words, key=lambda item: item[0].bbox[1] + item[0].bbox[3]):
        middle = (word.bbox[1] + word.bbox[3]) / 2
        if last is None or middle - last > 0.5 * (word.bbox[3] - word.bbox[1]):
            lines.append([])
        lines[-1].append((word, line))
        last = middle
    rows = []
    for line in lines:
        pieces = []  # the words that stand close to each other: a name, or a title
        for word, source in sorted(line, key=lambda item: item[0].bbox[0]):
            if pieces and word.bbox[0] - max(w.bbox[2] for w in pieces[-1].words) <= word.bbox[3] - word.bbox[1]:
                pieces[-1].words.append(word)
            else:
                pieces.append(Piece(source, [word]))
        rows.append([[] for _ in places])
        for piece in pieces:
            x = (piece.words[0].bbox[0] + max(w.bbox[2] for w in piece.words)) / 2
            rows[-1][min(range(len(places)), key=lambda c: max(places[c][0] - x, x - places[c][2]))].append(piece)
    # A short title can stand at one side: then it is the top line, if that is one phrase.
    cut = next((r + 1 for r in reversed(range(len(rows))) if _title_line(rows[r], places)), int(bool(rows) and _phrase(rows[0])))
    return rows[:cut], rows[cut:]


def _heading(rows, places, names, title) -> int:
    """Where the heading starts in ``rows``: every row of column names is in it, the title and what stands above are not.
    A row speaks for the heading by the names it has in their own columns, and for the title by the title's words. Where
    neither has more, its form decides. The cut that most of this agrees with wins, the higher one of two."""
    says = []
    for row in rows:
        words = [(c, name) for c, cell in enumerate(row) for name in _names(_text(cell))]
        named, titled = sum(_among(name, names[c]) for c, name in words), sum(_among(name, title) for _, name in words)
        if not any(ch.isalnum() for cell in row for ch in _text(cell)):
            says.append(0)
        elif _title_line(row, places):
            says.append(named - titled or -0.5)
        else:  # a title's words are column names too, where they stand apart and each over its column
            says.append(named if 2 * named > len(words) and not _phrase(row) else named - titled or 0.5)
    return max((r for r, said in enumerate(says) if said), key=lambda r: sum(says[r:]) - sum(says[:r]))


def _next_table(rows, names, title) -> bool:
    """Whether ``rows``, which stand between figures, hold the heading of a further table."""
    again = _share(names, rows)
    words = [[(c, name) for c, cell in enumerate(row) for name in _names(_text(cell))] for row in rows]
    in_title = [sum(_among(name, title) for _, name in row) for row in words]
    in_names = [sum(_among(name, names[c]) for c, name in row) for row in words]
    titles = [r for r, row in enumerate(words) if 2 * in_title[r] > len(row) and in_title[r] > in_names[r]]
    there = [name for r in titles for _, name in words[r]]
    shown = sum(_among(name, there) for name in title) / len(title) if titles else 0
    if shown < AGAIN:  # some of the title's words can be column names too
        titles = [r for r in titles if _phrase(rows[r])]
    if titles:
        if again < (AGAIN if shown < AGAIN else AGAIN_TITLED):
            return False
    else:  # a title of other words, or one that is part of the grid in both tables
        first = next((r for r, row in enumerate(words) if 2 * in_names[r] > len(row)), None)
        if first is None or again < AGAIN:
            return False
        titled = any(len(row) >= NAMES and _phrase(rows[r]) for r, row in enumerate(words[:first]))
        if not titled and (again < WHOLE or sum(map(bool, words)) < 2):
            return False  # column names, or the label of a part, can come back within one table
    return True


def tables_below(table: TableRows, others) -> list[TableRows]:
    """The tables of the grid from the top, or the grid alone. ``others``: the page's lines outside the grid."""
    if table.spans or table.rowspans or not table.cell_boxes or len({len(row) for row in table.rows}) != 1:
        return [table]  # not a plain grid
    figures = [_figures(row) for row in table.rows]
    if sum(figures) < 2 * FIGURE_ROWS:
        return [table]
    start = figures.index(True)
    texts = [[_text(cell).strip() for cell in row] for row in table.rows]
    if texts.count(texts[start]) > 1 and any(map(_names, texts[start])):  # columns named by numbers: "1 | 2 | 3 or more"
        figures = [is_figures and text != texts[start] for is_figures, text in zip(figures, texts)]
        if sum(figures) < 2 * FIGURE_ROWS:
            return [table]
        start = figures.index(True)
    names = [[name for row in texts[:start] for name in _names(row[c])] for c in range(len(texts[0]))]
    top = table.bbox[1]
    title = [name for line in others if line.bbox[1] < top for name in _names(line.text)]
    over, upper = _above(table, others)
    places = table.cell_boxes[0]
    inside = 0
    if not over:  # The title can be in the grid: all its words in one cell, unlike names that say the same side by side.
        inside = next((r + 1 for r in reversed(range(start)) if sum(map(bool, texts[r])) == 1 and _title_line(table.rows[r], places)), 0)
        if inside:
            over, upper = [*upper, *table.rows[:inside]], []
    heading = [*upper, *table.rows[inside:start]]
    titled = [name for row in over for cell in row for name in _names(_text(cell))]
    all_names = [[name for row in heading for name in _names(_text(row[c]))] for c in range(len(places))]
    parts, begin, r = [], 0, start
    while r < len(figures):
        end = next((k for k in range(r, len(figures)) if figures[k] != figures[r]), len(figures))
        if not figures[r] and end < len(figures) and _next_table(table.rows[r:end], names, title):
            parts.append(range(begin, r))
            begin = r + _heading(table.rows[r:end], places, all_names, titled)
        r = end
    parts.append(range(begin, len(figures)))
    if len(parts) == 1 or any(sum(figures[r] for r in part) < FIGURE_ROWS for part in parts):
        return [table]
    return [_slice(table, part) for part in parts]


def lines_beside(lines, table: TableRows, parts) -> list:
    """The page's ``lines`` that no table of ``parts`` took, with the words that stand between the tables of the grid
    ``table``. A line can have words in two rows, one of them a table's and one between: those words are left too."""
    def words(tables):
        return {id(word) for one in tables for row in one.rows for cell in row for piece in cell for word in piece.words}

    between = words([table]) - words(parts)
    return lines_left(lines, replace(table, rows=[row for part in parts for row in part.rows], cell_boxes=None, spans={}, rowspans={},
                                     lines=[line for part in parts for line in part.lines
                                            if not any(id(word) in between for word in line.words)]))
