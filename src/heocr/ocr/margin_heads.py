"""Separate a fused OCR margin heading from the line alongside it.

A heading must stand outside the edge shared by the section's running lines.
Find the gutter in the word boxes and corroborate it with neighbouring rows
before splitting a line. Leave the placement of the resulting lines to the
heading orderer.
"""

from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass, replace
import re
from statistics import median

from heocr.ocr.beside import _pieces
from heocr.ocr.tesseract import OcrLine, OcrWord


_HEBREW_WORD = re.compile(r"[א-ת]{3}")
_SECTION = re.compile(r"\.?\d{1,3}(?:\.\d{1,2})*[.)]?|[א-ת][.)]")
_AMOUNT = re.compile(r"[₪$€%]|\d[,.]\d")
EDGE_MATCH = 0.85  # tolerance in median word heights, including slight skew


@dataclass
class _Row:
    index: int
    words: list[OcrWord]
    inner: float
    outer: float
    top: float
    bottom: float

    @property
    def y(self) -> float:
        return (self.top + self.bottom) / 2


def _row(index: int, words: list[OcrWord], right: bool) -> _Row:
    inner = min(w.bbox[0] if right else -w.bbox[2] for w in words)
    outer = max(w.bbox[2] if right else -w.bbox[0] for w in words)
    return _Row(index, words, inner, outer, min(w.bbox[1] for w in words), max(w.bbox[3] for w in words))


def _prose(row: _Row, height: float) -> bool:
    return row.outer - row.inner >= 12 * height and sum(bool(_HEBREW_WORD.search(w.text)) for w in row.words) >= 4


def _heading(row: _Row, height: float) -> bool:
    if len(row.words) > 5 or sum("א" <= c <= "ת" for w in row.words for c in w.text) < 3:
        return False
    if any(_AMOUNT.search(w.text) for w in row.words):
        return False
    words = sorted(row.words, key=lambda w: w.bbox[0])
    return all(b.bbox[0] - a.bbox[2] <= height for a, b in zip(words, words[1:]))


def _edge(rows: list[_Row], height: float) -> float | None:
    edges = sorted(row.outer for row in rows)
    if len(edges) < 5:
        return None
    windows = [(i, bisect_right(edges, x + 0.7 * height)) for i, x in enumerate(edges)]
    a, b = max(windows, key=lambda window: window[1] - window[0])
    return median(edges[a:b]) if b - a >= max(4, len(rows) / 5) else None


def _marker(words: list[OcrWord], height: float) -> bool:
    first = max(words, key=lambda w: w.bbox[2])
    return first.bbox[2] - first.bbox[0] <= 1.9 * height and bool(_SECTION.fullmatch(first.text))


def _near(row: _Row, other: _Row, height: float) -> bool:
    return min(abs(row.y - other.y), abs(row.top - other.top)) <= 0.65 * height


def _different(note: _Row, body: _Row, height: float) -> bool:
    size = lambda row: median(w.bbox[3] - w.bbox[1] for w in row.words)
    base = lambda row: median(w.bbox[3] for w in row.words)
    return abs(size(note) - size(body)) >= 0.2 * height or abs(base(note) - base(body)) >= 0.28 * height


def _candidates(
    lines: list[OcrLine], height: float, right: bool,
) -> tuple[dict[int, tuple[_Row, _Row]], list[_Row], dict[int, int]]:
    rows = [_row(i, line.words, right) for i, line in enumerate(lines) if line.words]
    prose = [row for row in rows if _prose(row, height)]
    edge = _edge(prose, height)
    if edge is None:
        return {}, [], {}
    near_edge = [r for r in prose if edge - 4 * height <= r.outer <= edge + (4 if right else 0.8) * height]
    outside = [row for row in rows if row.inner >= edge + 0.7 * height and _heading(row, height)]
    found: dict[int, tuple[_Row, _Row]] = {}
    numbered = [row for row in near_edge if _marker(row.words, height)]
    targets = {}
    for note in outside:
        adjacent = [body for body in numbered if _near(note, body, height)]
        if len(adjacent) == 1:
            targets[note.index] = adjacent[0].index
    anchored = [r for r in outside if r.index in targets]
    for row in rows:
        line = lines[row.index]
        if row.outer < edge + 2.4 * height or len(line.confidences) != len(line.words) or line.text != " ".join(w.text for w in line.words):
            continue
        words = sorted(row.words, key=lambda w: w.bbox[2] if right else -w.bbox[0], reverse=True)
        for n in range(1, min(len(words), 6)):
            note = _row(row.index, words[:n], right)
            body = _row(row.index, words[n:], right)
            if not _heading(note, height) or not edge - 1.5 * height <= body.outer <= edge + (6 if right else 1.1) * height:
                continue
            marker = _marker(body.words, height)
            alongside = next((r for r in near_edge if _near(body, r, height) and body.outer - r.outer <= 3.8 * height), None)
            if right and len(body.words) == 1 and marker and alongside is not None:
                paragraph = alongside
            elif _prose(body, height) or marker and sum(bool(_HEBREW_WORD.search(w.text)) for w in body.words) >= 2:
                paragraph = body
            else:
                continue
            if note.outer - note.inner > 0.45 * (paragraph.outer - paragraph.inner):
                continue
            gap = note.inner - body.outer
            if gap < 0.55 * height or gap < 0.95 * height and not _different(note, paragraph, height):
                continue
            previous = found.get(row.index)
            if previous is None or gap > previous[0].inner - previous[1].outer:
                found[row.index] = note, body
    corroborating = outside + [note for note, _ in found.values()]
    flow = near_edge + [body for _, body in found.values() if _prose(body, height)]
    anchored += [note for note, body in found.values() if _marker(body.words, height)
                 and any(body.y + 0.7 * height < row.y <= body.y + 10 * height for row in flow)]
    targets.update((r.index, r.index) for r in anchored if r.index in found)
    cuts = {i: (note, body) for i, (note, body) in found.items()
            if any(abs(note.outer - other.outer) <= EDGE_MATCH * height and -0.7 * height <= note.y - other.y <= 6.8 * height
                   for other in anchored)
            and (any(other.index != i and abs(other.outer - note.outer) <= EDGE_MATCH * height for other in corroborating)
                 or right and _marker(body.words, height) and note.inner - body.outer >= 3 * height)}
    return cuts, outside, targets


def _heading_runs(
    notes: list[_Row], targets: dict[int, int], cuts: dict[int, tuple[_Row, _Row]], height: float,
) -> dict[int, list[_Row]]:
    """Rows of the same heading, at the same edge and no further apart than its line spacing."""
    runs: list[list[_Row]] = []
    for note in sorted(notes, key=lambda r: r.y):
        if note.index in targets:
            runs.append([note])
        elif runs:
            previous = runs[-1][-1]
            if (len(runs[-1]) < 4 and abs(note.outer - previous.outer) <= EDGE_MATCH * height
                    and 0.5 * height <= note.y - previous.y <= 2.3 * height):
                runs[-1].append(note)
    return {targets[rows[0].index]: rows for rows in runs if len(rows) >= 2 and any(r.index in cuts for r in rows)}


def split(lines: list[OcrLine]) -> tuple[list[OcrLine], int]:
    """Return lines with each supported margin heading separated, and the number of cuts."""
    if len(lines) < 6:
        return lines, 0
    heights = [w.bbox[3] - w.bbox[1] for line in lines for w in line.words if _HEBREW_WORD.search(w.text)]
    if not heights or (height := median(heights)) <= 0:
        return lines, 0
    (right, outside, targets), (left, _, _) = (_candidates(lines, height, side) for side in (True, False))
    if bool(right) == bool(left):
        return lines, 0
    cuts = right or left
    pieces = {}
    for i, (note, body) in cuts.items():
        order = [note.words, body.words] if right else [body.words, note.words]
        first, second = _pieces(lines[i], order)
        heading, main = (first, second) if right else (second, first)
        pieces[i] = replace(heading, paragraph=("margin-heading", str(i))), main
    runs = _heading_runs(outside + [note for note, _ in right.values()], targets, right, height) if right else {}
    grouped = {row.index for rows in runs.values() for row in rows}
    separated = []
    for i, line in enumerate(lines):
        if i in runs:
            for row in runs[i]:
                heading = pieces[row.index][0] if row.index in pieces else lines[row.index]
                separated.append(replace(heading, paragraph=("margin-heading", str(i))))
        if i in grouped:
            if i in pieces:
                separated.append(pieces[i][1])
        else:
            if i in pieces:
                heading, main = pieces[i]
                separated.extend((heading, main) if right else (main, heading))
            else:
                separated.append(line)
    return separated, len(cuts)
