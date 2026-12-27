"""Number tables that stand below each other on a scanned page, which the page's one grid of figures runs into one.

Tables cut from one publication have the same columns, so one grid fits them all. What tells them apart is the heading: its
column names are printed again, each over its own column, below the figures of the table before. The lines between those
figures and the names are the next table's title, and go back to the text of the page.
"""

from __future__ import annotations

from dataclasses import replace
from difflib import SequenceMatcher
import re

from heocr.pdf.ocrrows import TableRows

NAMES = 3  # words of the first heading, at least, that come back ...
NAMED_COLUMNS = 2  # ... in this many columns, at least
AGAIN = 0.6  # of the first heading's words come back over the same columns, at least ...
AGAIN_TITLED = 0.3  # ... or this much, where that much of the page's title comes back above them
WHOLE = 0.9  # ... and this much where no title stands between
ALIKE = 0.75  # two readings of one word are this alike, at least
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
    return replace(table, rows=[table.rows[r] for r in rows], cell_boxes=table.cell_boxes and [table.cell_boxes[r] for r in rows],
                   lines=[line for line in table.lines if any(id(word) in held for word in line.words)])


def _share(names, rows) -> float:
    """How much of ``names`` (by column) the rows have again, each name in its own column."""
    there = [[name for row in rows for name in _names(_text(row[c]))] for c in range(len(names))]
    found = [c for c, column in enumerate(names) for name in column if _among(name, there[c])]
    if len(found) < NAMES or len(set(found)) < NAMED_COLUMNS:
        return 0.0
    return len(found) / sum(map(len, names))


def _next_table(rows, names, title):
    """Where in ``rows``, which stand between figures, the heading of a further table starts; None where there is none."""
    again = _share(names, rows)
    words = [[(c, name) for c, cell in enumerate(row) for name in _names(_text(cell))] for row in rows]
    in_title = [sum(_among(name, title) for _, name in row) for row in words]
    in_names = [sum(_among(name, names[c]) for c, name in row) for row in words]
    titles = [r for r, row in enumerate(words) if 2 * in_title[r] > len(row) and in_title[r] > in_names[r]]
    if titles:
        there = [name for r in titles for _, name in words[r]]
        shown = sum(_among(name, there) for name in title) / len(title)
        if again < (AGAIN if shown < AGAIN else AGAIN_TITLED):
            return None
        first = titles[-1] + 1
    else:  # a title of other words, or one that is part of the grid in both tables
        first = next((r for r, row in enumerate(words) if 2 * in_names[r] > len(row)), None)
        if first is None or again < AGAIN or again < WHOLE and not any(len(row) >= NAMES for row in words[:first]):
            return None  # column names alone can come back within one table, over its next part
    return next((r for r in range(first, len(rows)) if any(ch.isalnum() for cell in rows[r] for ch in _text(cell))), None)


def tables_below(table: TableRows, others) -> list[TableRows]:
    """The tables of the grid from the top, or the grid alone. ``others``: the page's lines outside the grid."""
    if table.spans or table.rowspans or len({len(row) for row in table.rows}) != 1:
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
    parts, begin, r = [], 0, start
    while r < len(figures):
        end = next((k for k in range(r, len(figures)) if figures[k] != figures[r]), len(figures))
        if not figures[r] and end < len(figures) and (head := _next_table(table.rows[r:end], names, title)) is not None:
            parts.append(range(begin, r))
            begin = r + head
        r = end
    parts.append(range(begin, len(figures)))
    if len(parts) == 1 or any(sum(figures[r] for r in part) < FIGURE_ROWS for part in parts):
        return [table]
    return [_slice(table, part) for part in parts]
