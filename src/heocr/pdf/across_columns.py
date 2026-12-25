"""Tables without rules that lie across the gap between two columns of running text.

The table finders look at a few lines at a time. Where two columns of notices stand side by side, some lines of the
one and of the other look like the rows of a table, and the page falls into bands: above the table, the table, below it.
What tells is the rest of the page: the white strip inside such a table goes on above or below it as the gap between
the columns.
"""

from __future__ import annotations

SIDE_LINES = 8  # lines outside the table on each side of the strip, at least
TEXT_LINES = 3  # ... of them running text on each side, at least
TEXT_WORDS = 4  # a line of running text has this many words with letters ...
TEXT_FILL = 0.7  # ... and is at least this share of its side's width
CROSSING = 0.1  # share of the lines outside the table that may cross the strip (headings over both columns)
PLACES = 24  # places in a strip that are tried


def tables_without_columns(find, lines, *, across: bool, others: bool):
    """The page's tables without rules, less those that are two columns of running text: ``(tables, scores, boxes dropped)``.

    ``find(refused)`` gives the tables and the detector's scores. It leaves out boxes that hold columns of text and adds
    them to ``refused``, unless that is None. ``across`` asks for ``lies_across`` too. Where a table remains, or the page
    has ``others``, nothing is dropped: real tables that stand side by side look like two columns of text as well."""
    refused: list = []
    tables, scores = find(refused)
    if across:
        false = [table for table in tables if not table.horizontal_rules and lies_across(table, lines)]
        tables = [table for table in tables if not any(table is other for other in false)]
        refused += [table.bbox for table in false]
    if refused and (tables or others):
        (tables, scores), refused = find(None), []
    return tables, scores, refused


def _strips(table):
    """The white strips between neighbouring columns of the table, as (left, right)."""
    spans: dict[int, list[float]] = {}
    for row in table.rows:
        for c, cell in enumerate(row):
            for piece in cell:
                low, high = spans.setdefault(c, [piece.bbox[0], piece.bbox[2]])
                spans[c] = [min(low, piece.bbox[0]), max(high, piece.bbox[2])]
    order = sorted(spans.values())
    return [(a[1], b[0]) for a, b in zip(order, order[1:]) if b[0] > a[1]]


def _running_text(lines) -> int:
    """How many of one side's lines are running text."""
    width = max(line.bbox[2] for line in lines) - min(line.bbox[0] for line in lines)
    return sum(line.bbox[2] - line.bbox[0] >= TEXT_FILL * width
               and sum(any(ch.isalpha() for ch in word.text) for word in line.words) >= TEXT_WORDS for line in lines)


def lies_across(table, lines) -> bool:
    """Whether one of the table's strips is the gap between two text columns in the ``lines`` outside it."""
    own = {id(line) for line in table.lines}
    rest = [line for line in lines if line.words and id(line) not in own]
    words = [word.bbox for line in rest for word in line.words]
    for left, right in _strips(table):
        # The strip can be much wider than the gap: a table's cells are short. The gap is where the fewest words cross.
        places = [left + (right - left) * k / PLACES for k in range(1, PLACES)]
        middle = min(places, key=lambda x: (sum(b[0] < x < b[2] for b in words), abs(x - (left + right) / 2)))
        before = [line for line in rest if line.bbox[2] <= middle]
        after = [line for line in rest if line.bbox[0] >= middle]
        crossing = len(rest) - len(before) - len(after)
        if (min(len(before), len(after)) >= SIDE_LINES and crossing <= CROSSING * len(rest)
                and min(_running_text(before), _running_text(after)) >= TEXT_LINES):
            return True
    return False
