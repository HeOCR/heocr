"""Recover a single interruption between numbered runs of an unruled scan table."""

from __future__ import annotations

import re
from dataclasses import replace

from heocr.pdf.ocrrows import MAX_CELL_WORDS, Piece, TableRows


def _index(piece: Piece) -> int | None:
    match = re.fullmatch(r"([0-9]{1,5})[.)]?", piece.text)
    return int(match[1]) if match else None


def _aligned(column: list[Piece], tolerance: float) -> bool:
    # A column can be left or right aligned, but it must keep the same edge.
    boxes = [p.bbox for p in column]
    return any(max(b[k] for b in boxes) - min(b[k] for b in boxes) <= tolerance for k in (0, 2))


def _bridge(a: TableRows, b: TableRows, pieces, height, rtl, scale, rulings) -> TableRows | None:
    if any(t.column or t.leading_form_words or t.spans or t.rowspans or t.header_rows for t in (a, b)):
        return None
    rows = a.rows[-2:] + b.rows[:2]
    width = len(rows[0])
    if width < 3 or any(len(row) != width or any(len(c) != 1 for c in row) for row in rows):
        return None
    columns = [[c[0] for c in col] for col in zip(*rows)]
    if not all(_aligned(col, height * .6) for col in columns):
        return None
    bottom, top = a.bbox[3], b.bbox[1]
    if not 0 < top - bottom <= 4 * height:
        return None
    gap = [p for p in pieces if bottom < (p.bbox[1] + p.bbox[3]) / 2 < top]
    if len(gap) not in (1, width):
        return None
    # Never take part of a line, or a second baseline from the gap.
    if any(len(p.words) != len(p.line.words) for p in gap):
        return None
    if max(p.bbox[1] for p in gap) >= min(p.bbox[3] for p in gap):
        return None
    if min(p.bbox[1] for p in gap) < bottom or max(p.bbox[3] for p in gap) > top:
        return None
    if rulings and any(bottom < r.pos * scale < top and r.start * scale < a.bbox[2] and r.end * scale > a.bbox[0]
                       for r in rulings()[0]):
        return None

    gap.sort(key=lambda p: p.bbox[0], reverse=rtl)
    # Demand consecutive serials on an outside edge, including the recovered row.
    indexed = False
    for k in (0, -1):
        edge = columns[k]
        sequence = edge[:2] + [gap[k]] + edge[2:] if len(gap) > 1 else edge
        serials = [_index(p) for p in sequence]
        first, second, penultimate, last = serials[0], serials[1], serials[-2], serials[-1]
        if first is None or penultimate is None or second != first + 1 or last != penultimate + 1:
            continue
        # Both edges may look like indices. Neither may contradict the join.
        if serials != list(range(first, first + len(serials))):
            return None
        indexed = True
    if not indexed:
        return None

    if len(gap) == width:
        if sum(len(p.words) > MAX_CELL_WORDS for p in gap) != 1:
            return None
        if not all(_aligned(col + [p], height * .6) for col, p in zip(columns, gap)):
            return None
        # A long description must still leave the other columns clear.
        bands = sorted((min(p.bbox[0] for p in col + [piece]), max(p.bbox[2] for p in col + [piece]))
                       for col, piece in zip(columns, gap))
        if any(left[1] >= right[0] for left, right in zip(bands, bands[1:])):
            return None
        middle = [a.rows[-1], [[p] for p in gap]]
    else:
        # A short continuation tucked against the preceding long label. A
        # centred caption, an amount or an equally distant note stays outside.
        p, = gap
        x, y, right, end = p.bbox
        if not p.text.isalpha() or y - bottom >= top - end:
            return None
        targets = [k for k, col in enumerate(columns) if len(col[1].words) >= 2
                   and _aligned(col + [p], height * .6)
                   and col[1].bbox[0] - height * .3 <= x < right <= col[1].bbox[2] + height * .3]
        if len(targets) != 1:
            return None
        row = a.rows[-1].copy()
        row[targets[0]] = [*row[targets[0]], p]
        middle = [row]
    return replace(a, rows=a.rows[:-1] + middle + b.rows, lines=a.lines + [p.line for p in gap] + b.lines,
                   duplicates=a.duplicates + b.duplicates)


def uninterrupted(tables: list[TableRows], pieces: list[Piece], height: float, rtl: bool, scale: float, rulings) -> list[TableRows]:
    """Join only adjacent, independently detected tables across a corroborated row or label."""
    out = []
    for table in tables:
        if out:
            merged = _bridge(out[-1], table, pieces, height, rtl, scale, rulings)
            if merged:
                out[-1] = merged
                continue
        out.append(table)
    return out
