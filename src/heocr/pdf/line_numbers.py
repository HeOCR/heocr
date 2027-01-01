"""Separate a printed line counter from a single column of Hebrew prose.

The leftmost digits can belong to a long line, stand alone by a short one, or
look like the second column of a table next to an indented passage. Look for
the same counter across all three layouts before changing any of them.
"""

from __future__ import annotations

import statistics
from collections import defaultdict

from heocr.contract import Block, Page
from heocr.pdf.lines import Atom, BuiltLine

MIN_ROWS = 12  # require the change from one digit to two, at the same right edge
MARGIN = 0.15  # share of the page width
ALIGN = 1.0  # points of tolerance at the right edge


def counters(lines: list[BuiltLine], width: float) -> list[list[Atom]]:
    """The actual digit atoms, one group per baseline, or none if ambiguous."""
    if sum(line.bbox[0] < width * MARGIN for line in lines) < MIN_ROWS:
        return []
    rows = defaultdict(list)
    for line in lines:
        rows[line.row].extend(a for a in line.atoms if not a.is_space)
    found = []
    blank = full = short = long = smaller = 0
    for row in rows.values():
        row.sort(key=lambda a: a.x0)
        if row[0].x0 >= width * MARGIN:
            continue
        n = 0
        while n < len(row) and row[n].text in "0123456789" and len(row[n].text) == 1:
            if n and row[n].x0 - row[n - 1].x1 > row[0].em * 0.3:
                break
            n += 1
        if not 1 <= n <= 2 or row[n - 1].x1 > width * MARGIN:
            continue
        digits, body = row[:n], row[n:]
        if body and body[0].x0 - digits[-1].x1 < digits[0].em:
            continue  # punctuation, a unit or another digit close by
        if any(a.repaired or a.unsure_digit for a in digits):
            return []
        if "".join(a.text for a in digits) != str(len(found) + 1):
            return []
        if found and abs(digits[-1].x1 - found[0][-1].x1) > ALIGN:
            return []
        found.append(digits)
        if not body:
            blank += 1
            continue
        gap = body[0].x0 - digits[-1].x1
        if gap > width * 0.15:
            short += 1
        if body[-1].x1 - body[0].x0 >= 0.45 * width and sum("א" <= a.text[:1] <= "ת" for a in body) >= 25:
            long += 1
            if digits[0].em < 0.95 * statistics.median(a.em for a in body):
                smaller += 1
            if gap <= 3 * digits[0].em:
                full += 1
    # Prose wraps up to the counter, then leaves it by itself or beside
    # shorter closing lines. A parallel list of amounts need not do either.
    if len(found) < MIN_ROWS or full < 4 or long < len(found) / 3:
        return []
    # Without numbered blank lines, require smaller type in the margin.
    # A sequence in the same type could simply be an item per row.
    if not blank and (short < 2 or smaller <= long / 2):
        return []
    # A counter advances through blank lines too. Variable leading is fine,
    # with at most one interruption (a signature or illustration).
    pitch = [b[0].cy - a[0].cy for a, b in zip(found, found[1:])]
    step = statistics.median(pitch)
    if step <= 0 or min(pitch) < 0.55 * step or sum(d > 2.5 * step for d in pitch) > 1:
        return []
    return found


def record(digits: list[Atom]) -> dict:
    return {"source": "text_layer", "text": "".join(a.text for a in digits),
            "bbox": [round(v, 2) for v in (digits[0].x0, min(a.y0 for a in digits),
                                           digits[-1].x1, max(a.y1 for a in digits))]}


def prose_table(segment, digits: set[int]) -> bool:
    """The apparent second column consists entirely of the page's counters."""
    cells = segment.block.cells
    if not cells or any(len(row) != 2 for row in cells):
        return False
    side = [row[-1].text.strip() for row in cells]
    if not all(t.isascii() and t.isdigit() for t in side):
        return False
    # Validate the actual left band, not just the values. A nearby table can
    # have its own sequence of numbers, even on a page with line numbers.
    marks = [a for a in segment.atoms if id(a) in digits]
    if len(marks) != sum(map(len, side)):
        return False
    return sum(sum(ch.isalpha() for ch in row[0].text) >= 10 for row in cells) >= 2


def ocr_body(blocks: list[Block], page: Page, groups: list[list[Atom]]) -> list[Block]:
    """Keep only independently corroborated, standalone OCR digits in the margin."""
    if any(b.kind == "table" for b in blocks):
        return blocks
    positions = {m["text"]: m["bbox"] for m in map(record, groups)}
    kept, marks = [], []
    for b in blocks:
        if (b.kind == "text" and b.role == "body" and b.source == "ocr" and b.bbox
                and b.text in positions and not (b.repairs or b.checks or b.note_refs)):
            x, y, u, v = positions[b.text]
            left, top, right, bottom = b.bbox
            # The layer has font boxes, OCR has the ink inside them.
            if x - 2 <= left and right <= u + 2 and y - 3 <= top and bottom <= v + 3:
                marks.append({"text": b.text, "bbox": [round(t, 2) for t in b.bbox],
                              "source": "ocr", "ocr": b.ocr, "flags": b.flags})
                continue
        kept.append(b)
    if marks:
        page.signals["margin_line_numbers"] = sorted(marks, key=lambda m: m["bbox"][1])
        page.coverage["chars_in_margin"] = sum(len(m["text"]) for m in marks)
    return kept
