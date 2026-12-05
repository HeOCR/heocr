"""The parts of a page with a text layer in reading order, by the order network (``heocr.ocr.ordernet``)."""

from __future__ import annotations

import statistics
from types import SimpleNamespace

from heocr.ocr import ordernet
from heocr.pdf.lines import logical_text, rows
from heocr.pdf.tables import Table
from heocr.pdf.textcolumns import Part

import os
RULES_FIRST = os.environ.get('RULES_FIRST') == '1'
WORD = 0.18  # of the type size: a wider gap divides words
LEVEL = 0.5  # of the usual distance between the middles of one row's letters: columns often stand a little off each other
INK = 0.8  # of the type size is as high as a line's letters are on a scan
LONG = 4  # rows: a run of pieces this long is a part of its own; shorter ones beside each other are cells or short notes
UP = 0.7  # line heights: the next piece is in another column when it stands this much higher


def _words(row, rtl: bool):
    ordered = sorted((a for a in row if not a.is_space), key=lambda a: -a.x1 if rtl else a.x0)
    words: list[list] = []
    for a in ordered:
        gap = None if not words else (words[-1][-1].x0 - a.x1 if rtl else a.x0 - words[-1][-1].x1)
        if gap is None or gap > WORD * _size(a):
            words.append([a])
        else:
            words[-1].append(a)
    out = []
    for w in words:
        size, middle = statistics.median(_size(a) for a in w), statistics.median(a.cy for a in w)
        out.append(SimpleNamespace(atoms=w, text="".join(a.text for a in w),
                                   bbox=[min(a.x0 for a in w), middle - INK / 2 * size, max(a.x1 for a in w), middle + INK / 2 * size]))
    return out


def _size(atom) -> float:
    """The type size; the box's height where the PDF gives none that fits it."""
    return atom.size if 0.5 * atom.height <= atom.size <= 1.5 * atom.height else atom.em


def parts(atoms, tables: list[Table], rtl: bool, path: str) -> list[Part] | None:
    """The page in parts in reading order: one part when it is read in one run from top to bottom. None where the network can't
    say (too few or too many pieces) or is unsure: the rules then cut the page."""
    ordernet.LAST.clear()
    ink = [a for a in atoms if not a.is_space and a.x1 >= a.x0 and a.height > 0]
    if len(ink) < 40:
        return None
    height = statistics.median(a.em for a in ink)
    lines = []
    for row in rows(ink, height * LEVEL):
        words = _words(row, rtl)
        lines.append(SimpleNamespace(words=words, bbox=[f(w.bbox[k] for w in words) for k, f in ((0, min), (1, min), (2, max), (3, max))]))
    if len(lines) < ordernet_MIN or len(lines) > 400:
        return None
    pieces, unit = ordernet.cut(lines)
    if not 3 <= len(pieces) <= ordernet.MOST:
        return None
    for number, piece in enumerate(pieces):
        piece.number = number  # a row of the text layer says nothing about what belongs together
        piece.atoms = [a for w in piece.words for a in w.atoms]
        piece.text = logical_text(piece.atoms, rtl)[0]
    before, after = ordernet.scores(pieces, unit, path)
    order = ordernet.best_order(before, after)
    ordernet.LAST.clear()
    ordernet.LAST.update(ordernet.sureness(before, order))
    if ordernet.LAST.get("least", 1.0) < ordernet.UNSURE:
        return None
    runs: list[list] = [[pieces[order[0]]]]
    for k in order[1:]:
        piece, last = pieces[k], runs[-1][-1]
        if (piece.y0 + piece.y1 - last.y0 - last.y1) / 2 < -UP * unit:
            runs.append([piece])
        else:
            runs[-1].append(piece)

    def depth(run) -> int:
        found = 0
        low = None
        for p in run:
            if low is None or (p.y0 + p.y1) / 2 - low > 0.5 * unit:
                found, low = found + 1, (p.y0 + p.y1) / 2
        return found

    joined: list[list] = []
    short = False
    for run in runs:
        if depth(run) < LONG:
            if joined and short:
                joined[-1] += run
            else:
                joined.append(list(run))
            short = True
        else:
            joined.append(list(run))
            short = False
    if len(joined) < 2:
        return [Part(list(atoms), list(tables))]  # one run from top to bottom: the page is one part
    owner = {id(a): n for n, run in enumerate(joined) for piece in run for a in piece.atoms}
    out = [Part([], [], True) for _ in joined]
    for table in tables:
        x0, y0, x1, y1 = table.bbox
        inside = [a for a in ink if x0 <= a.cx <= x1 and y0 <= a.cy <= y1]
        if inside:
            n = statistics.mode(owner[id(a)] for a in inside)
            out[n].tables.append(table)
            owner.update({id(a): n for a in inside})
        else:
            out[0].tables.append(table)
    near = sorted(ink, key=lambda a: a.index)
    position = {a.index: owner[id(a)] for a in near}
    last = 0
    for a in sorted(atoms, key=lambda a: a.index):
        if id(a) in owner:
            last = owner[id(a)]
        elif not a.is_space:
            last = position.get(a.index, last)
        out[last].atoms.append(a)
    return [part for part in out if any(not a.is_space for a in part.atoms)]


ordernet_MIN = 4
