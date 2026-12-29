"""Numbered descriptions whose prices are printed on the last line of each entry."""

from __future__ import annotations

import re

from heocr.pdf.ocrheaders import _headings, _middle
from heocr.pdf.ocrrows import TableRows, _AMOUNT, _BIDI_MARKS, _bottom, _top


def _number(piece):
    match = re.match(r"^\(([0-9]{1,4})\)\s+[^\W\d_]", piece.text.translate(_BIDI_MARKS))
    return int(match[1]) if match else None


def _entries(rows, start, centres, height, left, right):
    """Require the entire run, including any continuation, to fit one set of columns."""
    body = []
    wrapped = False
    previous = None
    i = start
    while i < len(rows):
        row = rows[i]
        if i > start and _top(row) - _bottom(rows[i - 1]) > 2 * height:
            if _number(row[-1]) is not None:
                return None
            break
        number = _number(row[-1])
        if number is None or previous is not None and number != previous + 1:
            return None
        previous = number
        label = [row[-1]]
        if len(row) == 1:
            i += 1
            if i == len(rows) or _top(rows[i]) - _bottom(row) > height:
                return None
            row = rows[i]
            extra = row[-1]
            if (_number(extra) is not None or not any(c.isalpha() for c in extra.text)
                    or not label[0].bbox[0] - height <= extra.bbox[0] < extra.bbox[2] <= label[0].bbox[2]):
                return None
            label.append(extra)
            wrapped = True
        # The description and prices must actually share an OCR line. Do not
        # combine neighbouring page columns that happen to share a baseline.
        if len(row) != len(centres) or any(p.line is not row[-1].line for p in row):
            return None
        if any(p.bbox[0] <= centres[-2] + height for p in label):
            return None
        if row[0].bbox[0] < left - height or label[0].bbox[2] > right + height:
            return None
        for piece, centre in zip(row[:-1], centres[:-1], strict=True):
            value = piece.text.translate(_BIDI_MARKS).strip()
            if abs(_middle(piece) - centre) > height or not (_AMOUNT.fullmatch(value) or value in {"-", "–", "—"}):
                return None
        body.append([label] + [[p] for p in reversed(row[:-1])])
        i += 1
    if len(body) < 4 or not wrapped:
        return None
    # The numbers line up even where a dash stands for a missing price.
    for k, column in enumerate(zip(*body, strict=True)):
        edges = [cell[0].bbox[2] for cell in column]
        if max(edges) - min(edges) > height:
            return None
        if k and sum(any(c.isdigit() for c in cell[0].text) for cell in column) < 3:
            return None
    return body


def numbered_rates(rows, height, scale, boxes, rulings):
    """Find a headed RTL price schedule only when no other structure claimed the page."""
    if rulings is None or boxes:
        return []
    horizontal = None
    tables = []
    taken = set()
    for start in range(2, len(rows) - 3):
        header, first = rows[start - 1:start + 1]
        if len(header) < 3 or _number(first[-1]) is None or any(
                not any(c.isalpha() for c in p.text) or any(c.isdigit() for c in p.text) for p in header):
            continue
        if horizontal is None:
            horizontal = rulings()[0]
        centres = [_middle(p) for p in header]
        for rule in horizontal:
            left, right, y = rule.start * scale, rule.end * scale, rule.pos * scale
            if not (y - height <= _bottom(header) <= y <= _top(first) <= y + height
                    and left <= centres[0] and centres[-1] <= right):
                continue
            body = _entries(rows, start, centres, height, left, right)
            if not body:
                continue
            bottom = max(p.bbox[3] for cell in body[-1] for p in cell)
            if any(y < r.pos * scale < bottom and r.start * scale < centres[0] and r.end * scale > centres[-1]
                   for r in horizontal):
                continue
            names, spans = _headings(rows, start, centres, (left, right), height, boxes, True)
            if not names:
                continue
            # Wrapped cells use the piece reader. Whole-line rereading requires
            # a rectangular grid with exactly one piece per cell.
            grid = names + body
            pieces = [p for row in grid for cell in row for p in cell]
            lines = {id(p.line): p.line for p in pieces}
            words = {id(w) for p in pieces for w in p.words}
            if taken.intersection(lines) or any(id(w) not in words for line in lines.values() for w in line.words):
                continue
            tables.append(TableRows(grid, list(lines.values()), header_rows=len(names), spans=spans))
            taken.update(lines)
            break
    return tables
