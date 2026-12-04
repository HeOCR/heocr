"""Find wrapped column names above a corroborated table body."""

from __future__ import annotations

from bisect import bisect_right
from statistics import median

from heocr.pdf.ocrrows import Piece, TableRows, _AMOUNT, _bottom, _centre, _pieces, _rows, _top

MAX_HEADER_LINES = 12  # seven lines in a cell, a spanning name, and a few staggered baselines
MAX_HEADER_WORDS = 5
WORD_GAP = .75
NEAR_HEADER = 1.55
ABOVE_DATA = 2.6
NEAR_BODY = 2.8


def _middle(piece):
    box = piece.bbox
    return (box[0] + box[2]) / 2


def _between(centres):
    return [(a + b) / 2 for a, b in zip(centres, centres[1:])]


def _limits(centres):
    return centres[0] - .55 * (centres[1] - centres[0]), centres[-1] + .55 * (centres[-1] - centres[-2])


def _amount(piece):
    return bool(_AMOUNT.fullmatch(piece.text.strip('()"\'׳״')))


def _numeric_row(row):
    return (len(row) >= 2 and sum(map(_amount, row)) >= max(2, len(row) - 1)
            and all(len(piece.words) <= MAX_HEADER_WORDS for piece in row))


def _fit(row, centres, cuts, extent):
    cells = [[] for _ in centres]
    for piece in row:
        x = _middle(piece)
        if not extent[0] <= x <= extent[1]:
            return None
        cells[bisect_right(cuts, x)].append(piece)
    return cells


def _fit_names(row, centres, cuts, extent):
    """The body cuts can split a line even where its inter-column gap is small."""
    cells = [[] for _ in centres]
    for piece in row:
        by_column = {}
        for word in piece.words:
            x = (word.bbox[0] + word.bbox[2]) / 2
            if not extent[0] <= x <= extent[1]:
                return None
            by_column.setdefault(bisect_right(cuts, x), []).append(word)
        if len(by_column) > 1:
            first, last = min(by_column), max(by_column)
            if piece.bbox[2] - piece.bbox[0] < .94 * (centres[last] - centres[first]):
                cells[bisect_right(cuts, _middle(piece))].append(piece)
                continue
        for index, words in by_column.items():
            cells[index].append(Piece(piece.line, words))
    return cells


def _body_run(rows, start, height):
    """Repeated short rows with amounts in multiple stable columns."""
    first = rows[start]
    if not _numeric_row(first):
        return None
    centres = [_middle(piece) for piece in first]
    cuts, extent = _between(centres), _limits(centres)
    end = start + 1
    for row in rows[end:]:
        if not _numeric_row(row) or len(row) != len(centres) or _top(row) - _bottom(rows[end - 1]) > NEAR_BODY * height:
            break
        cells = _fit(row, centres, cuts, extent)
        if not cells or any(len(cell) != 1 for cell in cells):
            break
        end += 1
    if end - start < 3:
        return None
    visual = rows[start:end]
    centres = [median(map(_middle, column)) for column in zip(*visual, strict=True)]
    return centres, _limits(centres), [[[piece] for piece in row] for row in visual]


def _ruled_body(rows, start, horizontal, height):
    """A pair of rules can establish even a single row of figures and short values."""
    row = rows[start]
    if len(row) < 2 or sum(any(c.isdigit() for c in p.text) for p in row) < 2:
        return None
    if any(len(piece.words) > MAX_HEADER_WORDS for piece in row):
        return None
    left, right = row[0].bbox[0], max(p.bbox[2] for p in row)
    nearby = [(y, a, b) for y, a, b in horizontal if a - height / 2 <= left and b + height / 2 >= right]
    above = [(y, a, b) for y, a, b in nearby if 0 <= _top(row) - y <= height]
    below = [y for y, _, _ in nearby if _bottom(row) <= y <= _top(row) + 4 * height]
    if not (above and below):
        return None
    _, a, b = max(above)
    lower = min(below)
    centres = [_middle(piece) for piece in row]
    cuts = _between(centres)
    body = [[piece] for piece in row]
    for continuation in rows[start + 1:]:
        if _centre(continuation) >= lower:
            break
        cells = _fit(continuation, centres, cuts, (a, b))
        if cells is None or any(len(p.words) > MAX_HEADER_WORDS for p in continuation):
            return None
        # A continuation leaves most columns empty. A form row with labelled
        # amounts and dates can fill the columns without any bare amount.
        if sum(bool(cell) for cell in cells) > max(1, (len(cells) - 1) // 2) or any(_amount(p) for p in continuation):
            return None
        for column, extra in zip(body, cells, strict=True):
            column.extend(extra)
    return centres, (a, b), [body]


def _parent_row(row, centres, cuts, children):
    """A group name is centred over a boundary with two named columns beneath it."""
    linked = []
    for piece in row:
        x = _middle(piece)
        index = min(range(len(cuts)), key=lambda i: abs(cuts[i] - x))
        pair = children[index:index + 2]
        if not all(pair) or (linked and index <= linked[-1][0] + 1):
            return []
        a, b = (median(map(_middle, column)) for column in pair)
        separation = centres[index + 1] - centres[index]
        if abs(x - (a + b) / 2) > .14 * separation or piece.bbox[2] - piece.bbox[0] > 1.12 * separation:
            return []
        linked.append((index, piece))
    return linked


def _headings(rows, start, centres, extent, height, boxes, rtl):
    cuts = _between(centres)
    leaves = [[] for _ in centres]
    above = rows[start]
    parents = {}
    seen_rows = 0
    title_above = False
    for row in reversed(rows[max(0, start - MAX_HEADER_LINES):start]):
        max_gap = ABOVE_DATA if not seen_rows else NEAR_HEADER
        if _top(above) - _bottom(row) > max_gap * height or any(
            len(p.words) > MAX_HEADER_WORDS or not any(c.isalpha() for c in p.text) or any(c in p.text for c in ":☐☑☒")
            for p in row
        ):
            break
        if any(_top(row) <= (b[1] + b[3]) / 2 <= _bottom(row) and extent[0] <= (b[0] + b[2]) / 2 <= extent[1] for b in boxes):
            break
        cells = _fit_names(row, centres, cuts, extent)
        if not cells:
            break
        # A preceding row of labelled figures can be a body row even when
        # its values contain words such as a currency label or a date label.
        if sum(any(ch.isdigit() for p in cell for ch in p.text) for cell in cells) >= 2:
            break
        linked = _parent_row(row, centres, cuts, leaves) if seen_rows and len(row) < len(centres) else []
        if linked and (not parents or all(index in parents for index, _ in linked)):
            for index, piece in linked:
                parents.setdefault(index, []).insert(0, piece)
            above = row
            continue
        if parents:
            break
        if seen_rows == 1 and len(row) == 1 and len(leaves) >= 3 and all(leaves):
            name_height = median(p.bbox[3] - p.bbox[1] for p in above)
            if (_bottom(row) - _top(row) >= 1.35 * name_height
                    and _top(above) - _bottom(row) >= 1.4 * name_height):
                # A larger, separated line over a complete row of names is the table's title.
                title_above = True
                break
        # A blank body cell can hide a column. Widely separated names on the
        # same baseline then land in one band, which is evidence against the cut.
        if any(len(cell) > 1 and max(p.bbox[0] for p in cell) - min(p.bbox[2] for p in cell) > height
               for cell in cells):
            return [], {}
        for cell, incoming in zip(leaves, cells, strict=True):
            cell[:0] = incoming[::-1] if rtl else incoming
        above = row
        seen_rows += 1
    if not all(leaves) or not (title_above or parents or seen_rows >= 2 and any(len(cell) >= 2 for cell in leaves)):
        return [], {}
    if not parents:
        return [leaves[::-1] if rtl else leaves], {}
    parent = []
    spans = {}
    order = range(len(centres) - 1, -1, -1) if rtl else range(len(centres))
    parent_at = {i + 1 if rtl else i: pieces for i, pieces in parents.items()}
    covered = {i if rtl else i + 1 for i in parents}
    for i in order:
        if i in covered:
            continue
        pieces = parent_at.get(i)
        if pieces:
            spans[(0, len(parent))] = 2
        parent.append(pieces or [])
    return [parent, leaves[::-1] if rtl else leaves], spans


def with_wrapped_headings(tables, lines, height, scale, rtl, boxes, rulings):
    if not any(c.isdigit() for line in lines for c in line.text):
        return tables
    visual = _rows([piece for line in lines if line.words for piece in _pieces(line, WORD_GAP * height)])
    horizontal = None
    added = set()
    for start, row in enumerate(visual):
        if start < 2 or len(row) < 2 or not any(any(c.isdigit() for c in p.text) for p in row):
            continue
        body = _body_run(visual, start, height)
        if body is None and rulings is not None:
            if horizontal is None:
                rules, _ = rulings()
                horizontal = [(rule.pos * scale, rule.start * scale, rule.end * scale) for rule in rules]
            body = _ruled_body(visual, start, horizontal, height)
        if body is None:
            continue
        centres, extent, cells = body
        headers, spans = _headings(visual, start, centres, extent, height, boxes, rtl)
        if not headers:
            continue
        candidate = headers + ([row[::-1] for row in cells] if rtl else cells)
        pieces = [piece for row in candidate for cell in row for piece in cell]
        line_ids = {id(piece.line) for piece in pieces}
        words = {id(word) for piece in pieces for word in piece.words}
        held = [line for line in lines if id(line) in line_ids]
        if line_ids & added or any(id(word) not in words for line in held for word in line.words):
            continue
        overlaps = [table for table in tables if any(id(line) in line_ids for line in table.lines)]
        if any(table.column is not None or table.duplicates or any(id(line) not in line_ids for line in table.lines)
               for table in overlaps):
            continue
        replacing = {id(table) for table in overlaps}
        tables = [table for table in tables if id(table) not in replacing]
        leading = overlaps[0].leading_form_words if len(overlaps) == 1 else set()
        tables.append(TableRows(candidate, held, header_rows=len(headers), spans=spans,
                               leading_form_words=leading if not leading & words else set()))
        added.update(line_ids)
    return tables
