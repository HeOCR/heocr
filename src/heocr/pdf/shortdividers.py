"""Short rulings inside cells of a known scan grid.

A short vertical stroke need not be a ruling. Look only at a column boundary
already established elsewhere, and require the stroke to bridge the two rules
bounding the cell. A horizontal divider may stop at any of the recovered
columns. In particular a room, label or amount can span several printed rows.
"""

from __future__ import annotations

from dataclasses import replace

from heocr.ocr.regions import paper_level
from heocr.pdf.ocrtables import FAINT_RULE_DELTA, MIN_CELL_PT, MIN_RULE_PT, SHORT_ROW_PT
from heocr.pdf.tables import Table

UNCERTAIN = "table_cell_dividers_uncertain"
RECOVERED = "table_short_dividers"


def _stroke(ink, at, start, end, unit):
    """True for a narrow continuous line, None for a broken one, False for no line.

    Rows run across the stroke. Allow a little drift, without counting the
    intersecting rules at its ends or an entire dark patch as the stroke.
    """
    import numpy as np

    strip = ink[start + unit:end - unit, at - unit:at + unit + 1]
    if min(strip.shape) == 0:
        return False
    along = strip.any(axis=1)
    coverage = along.mean()
    if coverage < .55:
        return False
    flank = ink[start + unit:end - unit, [at - 2 * unit, at + 2 * unit]]
    if flank.any(axis=1).mean() > .45:
        return False
    first, last = along[:unit].any(), along[-unit:].any()
    if not first and not last:
        return False
    if not first or not last:
        return None
    if coverage >= .90 and np.diff(np.flatnonzero(along)).max(initial=0) <= unit + 1:
        return True
    return None


def _split(image, scale, xs, ys):
    """Return new rectangles in grid coordinates, an empty list for no change, or None for doubt."""
    import numpy as np

    left, top = round(xs[0] * scale), round(ys[0] * scale)
    box = (left, top, round(xs[-1] * scale), round(ys[-1] * scale))
    crop = image.crop(box).convert("L")
    ink = np.asarray(crop) < paper_level(crop) - FAINT_RULE_DELTA
    unit = max(1, round(scale))  # one point in pixels, for drift and the margins at intersections
    x = [round(v * scale) - left for v in xs]
    y = [round(v * scale) - top for v in ys]
    if min(b - a for axis in (x, y) for a, b in zip(axis, axis[1:])) < 3 * unit:
        return []
    dividers = [_stroke(ink, at, 0, y[-1], unit) for at in x[1:-1]]
    if all(line is False for line in dividers):
        return []
    if not all(dividers):
        # A missing divider among its peers could be a genuine merge or a dropout.
        return None
    rectangles = []
    for col, (left_edge, right_edge) in enumerate(zip(x, x[1:])):
        first = 0
        for j in range(1, len(ys)):
            edge = j == len(ys) - 1 or _stroke(ink.T, y[j], left_edge, right_edge, unit)
            if edge is None:
                return None
            if edge:
                if xs[col + 1] - xs[col] < MIN_CELL_PT or ys[j] - ys[first] < MIN_CELL_PT:
                    return None
                rectangles.append((col, first, j))
                first = j
    return rectangles


def _divide(table: Table, image, scale: float) -> Table:
    """Replace a span and its placeholders together, before any cell is cropped."""
    if not getattr(table, "ys", None) or len(table.ys) != len(table.rows) + 1:
        return table
    rows = [list(row) for row in table.rows]
    flags = set()
    for r, row in enumerate(table.rows):
        for cell in row:
            if cell["placeholder"] or cell["colspan"] < 2 or cell.get("redacted"):
                continue
            left, top, right, bottom = cell["box"]
            if not SHORT_ROW_PT <= bottom - top < MIN_RULE_PT:
                continue
            c, height = cell["col"], cell["rowspan"]
            xs = table.xs[c:c + cell["colspan"] + 1]
            ys = table.ys[r:r + height + 1]
            if not xs or (left, top, right, bottom) != (xs[0], ys[0], xs[-1], ys[-1]):
                continue
            parts = _split(image, scale, xs, ys)
            if parts is None:
                rows[r][rows[r].index(cell)] = {**cell, UNCERTAIN: True}
                flags.add(UNCERTAIN)
            elif parts:
                flags.add(RECOVERED)
                for j in range(r, r + height):
                    rows[j] = [item for item in rows[j] if item["col"] != c]
                for col, first, last in parts:
                    for j in range(first, last):
                        rows[r + j].append(dict(col=c + col, colspan=1, placeholder=j != first,
                                                rowspan=last - first if j == first else 1,
                                                box=[xs[col], ys[first], xs[col + 1], ys[last]] if j == first else None))
    if not flags:
        return table
    for row in rows:
        row.sort(key=lambda item: item["col"])
    return replace(table, rows=rows, flags=[*table.flags, *sorted(flags)])

def _hidden_rows(table):
    # A detected horizontal boundary with no new cell anywhere on it.
    return {i for i, row in enumerate(table.rows) if row and all(c["placeholder"] for c in row)}


def recover(table: Table, image, scale: float) -> Table:
    """Check again for faint column tracks only if a whole row is still hidden."""
    from heocr.pdf.ocrtables import _tables_at

    divided = _divide(table, image, scale)
    if not getattr(divided, "ys", None) or not (hidden := _hidden_rows(divided)):
        return divided
    spans = [(r, i) for r, row in enumerate(divided.rows) for i, cell in enumerate(row)
             if not cell["placeholder"] and not cell.get("redacted")
             and SHORT_ROW_PT <= cell["box"][3] - cell["box"][1] < MIN_RULE_PT
             and any(r < boundary < r + cell["rowspan"] for boundary in hidden)]
    if not spans:
        return divided

    def retained(old, new):
        # Thresholding can move the centre of a thick rule by a pixel.
        return all(any(abs(a - b) * scale <= 1 for b in new) for a in old)

    # A short partial crossbar survived but even the long column rules
    # may have fallen below the page threshold. Require the same frame
    # and every original track. Never replace a redaction or an open grid.
    if not table.flags and not any(c.get("redacted") for row in table.rows for c in row):
        for other in _tables_at(image, scale, paper_level(image) - FAINT_RULE_DELTA):
            if (other.flags or other.bbox != table.bbox or len(other.xs) <= len(table.xs)
                    or not retained(table.xs, other.xs) or not retained(table.ys, other.ys)):
                continue
            candidate = _divide(other, image, scale)
            if RECOVERED in candidate.flags and UNCERTAIN not in candidate.flags and not _hidden_rows(candidate):
                return candidate

    # There is still a line across part of this span. The crop cannot
    # establish which columns it separates, even when OCR reports text.
    rows = [list(row) for row in divided.rows]
    for r, i in spans:
        rows[r][i] = {**rows[r][i], UNCERTAIN: True}
    flags = list(dict.fromkeys([*divided.flags, UNCERTAIN]))
    return replace(divided, rows=rows, flags=flags)
