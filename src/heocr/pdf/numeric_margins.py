"""Page furniture mistaken for outside rows of an OCR number grid (D3e).

Use the settled readings, before restoring the scan's rotation. A row with no
amounts can still be a unit, total or column label. Require evidence of a
caption or page furniture as well as the geometry. Never unpick a mixed row.
"""

from __future__ import annotations

import re
from statistics import median

from heocr.contract import Block, Line
from heocr.ocr import layout_confidence
from heocr.pdf.numeric_stacks import _figures

_CAPTION = re.compile(r"^(?:באור|ביאור|רשימה|טבלה|לוח|נספח)\s+(?:\d{1,3}|[א-ת]['׳])\s*[-–:]+\s*[א-ת]")
_PAGE = re.compile(r"עמוד\s+(\d{1,4})\s+מתוך\s+(\d{1,4})")


def _envelope(boxes):
    return [min(b[0] for b in boxes), min(b[1] for b in boxes), max(b[2] for b in boxes), max(b[3] for b in boxes)]


def _edge(row, cells):
    """One whole original line, in cell order. Leave disputed digits and repairs in the table."""
    pieces = [p for cell in row for p in cell]
    if not pieces or any(len(c) > 1 for c in row) or any(c.colspan > 1 or c.rowspan > 1 for c in cells):
        return None
    line = pieces[0].line
    if (any(p.line is not line for p in pieces) or sum(len(p.words) for p in pieces) != len(line.words)
            or line.number_readings or line.numbers_replaced or line.marks_turned or line.marks_unsure
            or any(set(c.flags) - {"crnn_cell_read"} for c in cells)):
        return None
    text = " ".join(c.text.strip() for c in cells if c.text.strip())
    return line, text, _envelope([p.bbox for p in pieces])


def _enclosed(gray, table, box, h, above):
    """A horizontal rule on the far side can enclose a spanning cell."""
    import numpy as np

    x, _, right, _ = map(round, table.bbox)
    y = box[1] if above else box[3]
    lo, hi = (y - 3 * h, y) if above else (y, y + 3 * h)
    if not (0 <= x < right <= gray.width and 0 <= y <= gray.height):
        return True
    strip = np.asarray(gray.crop((x, max(0, int(lo)), right, min(gray.height, round(hi)))))
    return bool(strip.size and (strip < 170).mean(axis=1).max() > .55)


def release(block, table, gray, scale):
    """Return the original block or the same cells between ordinary text blocks."""
    rows = table.rows
    if (table.closed or table.horizontal_rules or table.header_rows or table.leading_form_words
            or not table.cell_boxes or len(rows) < 6 or len(rows) != len(block.cells)
            or block.direction != "rtl" or block.ocr.get("thin_words_dropped")):
        return [block]
    body = [r for r, row in enumerate(rows) if _figures(row)]
    if len(body) < 3:
        return [block]
    h = median(p.bbox[3] - p.bbox[1] for r in body for cell in rows[r] for p in cell)
    if h <= 0:
        return [block]
    end = len(rows)
    front, back = [], []
    top = _edge(rows[0], block.cells[0])
    if top and body[0] > 0:
        _, text, box = top
        # A numbered caption before the column labels. No separate amount.
        title = _CAPTION.match(text)
        labels = any(sum(bool(re.search("[א-ת]", c.text)) for c in row) >= 2
                     for row in block.cells[1:body[0]])
        if (title and labels and sum(map(bool, rows[0])) == 1 and not re.search(r"[\d₪%]", text[title.end():])
                and not _enclosed(gray, table, box, h, True)):
            front = [top]
        # A period and the issuer on opposite sides of the page, then a form title.
        second = _edge(rows[1], block.cells[1])
        numbers = re.findall(r"\d+", text)
        if (second and labels and box[3] < gray.height * .12 and box[2] - box[0] > .45 * gray.width
                and second[2][1] - box[3] > 1.5 * h and body[0] > 2
                and re.search(r"רבעון\s+[1-4],?\s+שנת\s+(?:19|20)\d\d$", text)
                and numbers[:-2] in ([], [numbers[-1]])
                and not _enclosed(gray, table, box, h, True)
                and re.fullmatch(r"טופס\s+\d{1,3}\s*[-–:]\s*[^\d]+", second[1])):
            front = [top, second]
    # A page counter can supply a pair of numbers all by itself. A short
    # inspection label below it is only released together with the counter.
    foot = _edge(rows[-1], block.cells[-1])
    if foot:
        extra = bool(re.fullmatch(r"מספר ביקורת\s*:", foot[1]))
        i = end - 1 - extra
        page = _edge(rows[i], block.cells[i])
        if page and (m := _PAGE.fullmatch(page[1])) and 0 < int(m[1]) <= int(m[2]):
            box = page[2]
            prev = [p.bbox[3] for cell in rows[i - 1] for p in cell]
            if (prev and box[1] > .85 * gray.height and box[1] - max(prev) > 2 * h
                    and abs(box[0] + box[2] - gray.width) < .2 * gray.width
                    and not _enclosed(gray, table, foot[2], h, False)):
                back = [page, foot] if extra else [page]

    if not front and not back:
        return [block]
    first, end = len(front), end - len(back)
    if any(r < cut < r + span for (r, _), span in table.rowspans.items() for cut in (first, end)):
        return [block]
    checks = (block.checks or {}).get("number_readings", [])
    if any("row" in entry and not first <= entry["row"] < end for entry in checks):
        return [block]
    outside = {id(line) for line, _, _ in front + back}
    if any(id(p.line) in outside for row in rows[first:end] for cell in row for p in cell):
        return [block]
    for entry in checks:
        if "row" in entry:
            entry["row"] -= first
    block.cells = block.cells[first:end]
    block.bbox = _envelope([c.bbox for row in block.cells for c in row])
    kept = [line for line in table.lines if id(line) not in outside]
    block.ocr["words"], block.ocr["mean_confidence"] = layout_confidence(kept)

    def paragraph(item):
        line, text, box = item
        bbox = [v / scale for v in box]
        size, confidence = layout_confidence([line])
        ocr = {k: v for k, v in block.ocr.items() if k in ("status", "engine", "lang", "psm", "model_route", "dpi")}
        return Block(kind="text", text=text, source=block.source, tool=block.tool, page=block.page, bbox=bbox,
                     direction="rtl", lines=[Line(text, bbox, direction="rtl")], flags=["ocr_unverified", "ocr_numeric_margin"],
                     ocr=dict(ocr, words=size, mean_confidence=confidence))

    return [*map(paragraph, front), block, *map(paragraph, back)]
