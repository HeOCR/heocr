"""Join a column name printed over several columns that the grid of a number table cut into words, one over each column.

The words of one printed line that stand close together are one phrase. A phrase goes back into one cell only where the
cells it was cut into hold nothing else, so the names of two columns never share a cell.
"""

from __future__ import annotations

from dataclasses import replace
from statistics import median

import numpy as np

from heocr.pdf.boxed_headers import _first_figures, _language
from heocr.pdf.numeric_grid import _rule_runs
from heocr.pdf.numeric_headers import _number, _pieces
from heocr.pdf.ocrrows import TableRows

GAP = 0.9  # figure heights: words of a phrase are no further apart than this
OWN = 0.2  # of a column's width: parts that all stand this near the middle of their columns are names of their own
CENTRED = 0.13  # of the table's width: how far from its middle a line over the whole table may stand
RULED = 3.0  # figure heights: how far below a name the line under it is, at most


def _figure_height(rows) -> float:
    heights = [w.bbox[3] - w.bbox[1] for row in rows for cell in row for piece in cell for w in piece.words if _number(w.text)]
    return median(heights) if heights else 0


def _runs(row, h):
    """The phrases of a row: lists of (place of the cell, word), from left to right."""
    words = sorted(((k, w) for k, cell in enumerate(row) for piece in cell for w in piece.words if w.text.strip()), key=lambda q: q[1].bbox[0])
    runs: list[list] = []
    for k, word in words:
        if runs:
            before = runs[-1][-1][1]
            level = min(before.bbox[3], word.bbox[3]) - max(before.bbox[1], word.bbox[1]) > 0.4 * h
            near = word.bbox[0] - max(w.bbox[2] for _, w in runs[-1]) <= GAP * h
            if level and near and "|" not in before.text + word.text and _language([before]) * _language([word]) >= 0:
                runs[-1].append((k, word))
                continue
        runs.append([(k, word)])
    return runs


def _own_names(run, boxes) -> bool:
    """Whether each part of the phrase stands over the middle of its own column: names of columns printed close together."""
    for k in {k for k, _ in run}:
        left, right = min(w.bbox[0] for j, w in run if j == k), max(w.bbox[2] for j, w in run if j == k)
        if abs(left + right - boxes[k][0] - boxes[k][2]) / 2 >= OWN * (boxes[k][2] - boxes[k][0]):
            return False
    return True


def _cut(row, boxes, h, lowest) -> list[tuple[int, int, list]]:
    """The phrases of a row that were cut over several cells: first cell, last cell, words."""
    runs = _runs(row, h)
    found = []
    for run in runs:
        first, last = min(k for k, _ in run), max(k for k, _ in run)
        if first == last or sum(_number(w.text) for _, w in run) > 1:
            continue
        ours = {id(w) for _, w in run}
        if any(id(w) not in ours for cell in row[first : last + 1] for piece in cell for w in piece.words):
            continue
        # The lowest row holds the columns' own names.
        if len(runs) > 1 and (lowest or _own_names(run, boxes)):
            continue
        found.append((first, last, run))
    return found


def _under_a_line(run, boxes, gray, h, below) -> list[int]:
    """The cells over which the line printed right under the phrase runs."""
    left, right = min(w.bbox[0] for _, w in run), max(w.bbox[2] for _, w in run)
    foot = max(w.bbox[3] for _, w in run)
    end = min(foot + RULED * h, max(foot + 0.6 * h, below + 0.3 * h))
    dark = _rule_runs(gray[max(0, round(foot) - 2) : round(end)] < 195, max(20, round(1.9 * h)))
    best = (0, 0)
    for line in dark:
        at = np.flatnonzero(line)
        for part in np.split(at, np.flatnonzero(np.diff(at) > 1.5 * h) + 1):
            if len(part) and part[0] <= left + h and part[-1] >= right - h and part[-1] - part[0] > best[1] - best[0]:
                best = int(part[0]), int(part[-1])
    return [k for k, b in enumerate(boxes) if min(b[2], best[1]) - max(b[0], best[0]) > 0.5 * (b[2] - b[0])]


def _alone(first, last, run, boxes, gray, h, body, title, below) -> tuple[int, int]:
    """The cells that a phrase alone in its row covers: those over the line under it, else, above all names, the whole table
    if the phrase stands in its middle, or its columns of figures."""
    lined = _under_a_line(run, boxes, gray, h, below)
    if 0 < len(lined) < len(boxes):  # one under the whole table says nothing about the phrase
        return min(first, lined[0]), max(last, lined[-1])
    text = " ".join(w.text for _, w in run)
    if not title or text.count("(") != text.count(")"):  # half a pair of brackets: only a part of its name was read
        return first, last
    left, right = min(b[0] for b in boxes), max(b[2] for b in boxes)
    middle = (min(w.bbox[0] for _, w in run) + max(w.bbox[2] for _, w in run)) / 2
    if abs(middle - (left + right) / 2) < CENTRED * (right - left):
        return 0, len(boxes) - 1
    figures = []
    for k in range(len(boxes)):
        texts = ["".join(w.text for piece in row[k] for w in piece.words) for row in body if len(row) == len(boxes) and row[k]]
        if texts and 2 * sum(map(_number, texts)) >= len(texts):
            figures.append(k)
    if figures and figures[0] <= first and last <= figures[-1] and len(figures) == figures[-1] - figures[0] + 1:
        return figures[0], figures[-1]
    return first, last


def join(table: TableRows, gray) -> TableRows | None:
    """The table with each cut phrase of its heading in one cell; None where there is none."""
    if not table.cell_boxes:
        return None
    cut = _first_figures(table.rows)
    h = _figure_height(table.rows[cut:])
    if not cut or h < 3:
        return None
    gray = np.asarray(gray)
    rows, places, spans = list(table.rows), list(table.cell_boxes), dict(table.spans)
    title, changed = True, False  # title: no row so far holds several phrases
    for r in range(cut):
        row, boxes = rows[r], places[r]
        alone = len(_runs(row, h)) <= 1
        if any((r, k) in table.rowspans for k in range(len(row))):
            title = False
            continue
        parts = {}
        for first, last, run in _cut(row, boxes, h, r == cut - 1):
            if alone and len(row) == len(rows[cut]) and not any((r, k) in spans for k in range(len(row))):
                tops = [w.bbox[1] for cell in rows[r + 1] for piece in cell for w in piece.words]
                first, last = _alone(first, last, run, boxes, gray, h, rows[cut:], title, median(tops) if tops else 0)
            parts[first] = last, run
        title = title and alone
        if not parts:
            continue
        changed = True
        cells, corners, widths = [], [], {}
        k = 0
        while k < len(row):
            last, run = parts.get(k, (k, None))
            width = sum(spans.pop((r, j), 1) for j in range(k, last + 1))
            if width > 1:
                widths[r, len(cells)] = width
            if run is None:
                cells.append(row[k])
                corners.append(boxes[k])
            else:
                lines = {id(w): piece.line for cell in row[k : last + 1] for piece in cell for w in piece.words}
                cells.append(_pieces([[w for _, w in run]], lines))
                box = np.array(boxes[k : last + 1])
                corners.append([*box[:, :2].min(axis=0).tolist(), *box[:, 2:].max(axis=0).tolist()])
            k = last + 1
        rows[r], places[r] = cells, corners
        spans.update(widths)
    return replace(table, rows=rows, cell_boxes=places, spans=spans) if changed else None
