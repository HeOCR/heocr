"""Separate titles and notes caught in the tracks of a scanned number table.

Work on the deskewed ink, before projecting the same pieces into output cells.
A long rule alone could underline column names. Look for several dividers
that start or stop there, and positive evidence of a title or note outside.
"""

from __future__ import annotations

from dataclasses import replace
import re
from statistics import median

from heocr.contract import Block, Line
from heocr.pdf.lines import is_rtl
from heocr.pdf.ocrrows import TableRows

_TITLE = re.compile(r"\b(?:table|לוח|טבלה)\s*[.:\-]?\s*(?:\d|[a-zא-ת]+[./״\"\'’-])", re.I)
_PERIOD = re.compile(r"\(\s*(?:19|20)\d\d(?:/\d\d)?(?:\s*[,–—-]\s*\d{4}(?:/\d\d)?)+\s*\)")
_UNITS = re.compile(r"\b(?:at current prices|absolute numbers|in (?:thousands|millions)|במחירים שוטפים|מספרים מוחלטים)\b", re.I)
_MEASURE = re.compile(r"(?:averages?|percentages?|אחוזים|ממוצעים)", re.I)
_NOTE = re.compile(r"(?:^|\s)(?:\(\d{1,2}\)|(?:notes?|source|מקור(?: הנתונים)?|הערות?)\s*:)", re.I)


def _edges(table, image, h):
    """Wide rules and the side on which the vertical strokes continue."""
    import numpy as np
    from heocr.pdf.numeric_headers import _rules

    x, top, right, bottom = map(round, table.bbox)
    gray = np.asarray(image)
    ink = gray[:, max(0, x):right] < 180
    pad = max(2, round(.16 * h))
    for y, strength in _rules(gray, h, (x, right), int(top - 4 * h), int(bottom + 4 * h)):
        if strength < .22 or y < pad or y + pad >= len(ink):
            continue
        radius = round(.25 * h)
        if ink[max(0, y - radius):y + radius + 1].any(axis=0).mean() < .78:
            continue

        def dividers(step):
            indices = y + step * np.arange(pad, round(2 * h))
            if indices.min() < 0 or indices.max() >= len(ink):
                return None
            strokes = np.flatnonzero(ink[indices].mean(axis=0) > .8)
            # A scanner bed or binding may run down the edge of the entire page.
            return strokes[(strokes + x > h) & (strokes + x < image.width - h)]

        above, below = dividers(-1), dividers(1)
        side = None
        if above is not None and below is not None:
            for inner, outer, name in ((below, above, "top"), (above, below, "bottom")):
                if len(inner) and inner[-1] - inner[0] > .2 * ink.shape[1] and not len(outer):
                    side = name
        yield y, side


def _gap(rows, y, h):
    """A cut between whole rows, allowing a little ink from the ruling on an OCR box."""
    cut = 0
    below = False
    for i, row in enumerate(rows):
        boxes = [p.bbox for cell in row for p in cell]
        if not boxes:
            continue
        if max(b[3] for b in boxes) <= y + .15 * h and not below:
            cut = i + 1
        elif min(b[1] for b in boxes) >= y - .15 * h:
            below = True
        else:
            return None
    return cut


def _in_phrase(pieces, k):
    """A number in a sentence, with words close on both sides, can cross a fitted column cut."""
    if k == 0 or k + 1 == len(pieces):
        return False
    left, number, right = pieces[k - 1:k + 2]
    x, y, r, b = number.bbox
    return (left.line is number.line is right.line and any(c.isalpha() for c in left.text)
            and any(c.isalpha() for c in right.text) and 0 <= x - left.bbox[2] < b - y
            and 0 <= right.bbox[0] - r < b - y)


def _outside(rows, *, title):
    """Never detach a line of figures along with the prose."""
    from heocr.pdf.numeric_stacks import _figures

    text = []
    for row in rows:
        pieces = [p for cell in row for p in cell]
        line = " ".join(p.text for p in pieces)
        if _figures(row) and not (title and _PERIOD.fullmatch(line)):
            return False
        # A subtotal can have just one figure. A year in a title or a note marker is different.
        pieces.sort(key=lambda p: p.bbox[0])
        for k, piece in enumerate(pieces):
            if not re.fullmatch(r"[+−-]?[0-9][0-9,.]*%?", piece.text) or re.fullmatch(r"(?:19|20)\d\d[.,]?", piece.text):
                continue
            if title and _TITLE.search(line):
                continue
            if not title and (re.fullmatch(r"\d{1,2}\.", piece.text) or _NOTE.search(line) and _in_phrase(pieces, k)):
                continue
            return False
        # Overlapping fragments have no reliable order outside their original cells.
        boxes = sorted(p.bbox for p in pieces)
        for (x, y, r, b), (u, v, w, z) in zip(boxes, boxes[1:]):
            if r - u > .4 * min(r - x, w - u) and min(b, z) - max(y, v) > .4 * min(b - y, z - v):
                return False
        text.append(line)
    words = " ".join(text)
    if title:
        return bool(_TITLE.search(words) or _PERIOD.search(words) or _UNITS.search(words) or _MEASURE.fullmatch(words.strip()))
    return bool(text and _NOTE.search(text[0]) and sum(c.isalpha() for c in words) >= 6)


def _sections(table, image, h):
    from heocr.pdf.numeric_stacks import _figures

    rows = table.rows
    rules = list(_edges(table, image, h))
    if not rules:
        return []
    outside = []
    for i, (y, side) in enumerate(rules):
        if side is None:
            continue
        cut = _gap(rows, y, h)
        if cut is None or not 0 < cut < len(rows):
            continue
        if side == "top":
            if i and rules[i - 1][1] != "bottom":
                continue
            start = _gap(rows, rules[i - 1][0], h) if i else 0
            if start is not None and _outside(rows[start:cut], title=True):
                outside.append((start, cut))
        elif i == len(rules) - 1 and _outside(rows[cut:], title=False):
            outside.append((cut, len(rows)))
    start = 0
    sections = []
    for a, b in outside + [(len(rows), len(rows))]:
        if a == start and a not in (0, len(rows)):
            return []
        if a > start:
            if sum(map(_figures, rows[start:a])) < 2:
                return []
            sections.append((start, a, False))
        if a < b:
            sections.append((a, b, True))
        start = b
    return sections


def parts(table: TableRows, image) -> list[tuple[TableRows, bool]]:
    """Consecutive parts and whether each is text. Share every cell and piece with the original reading."""
    whole = [(table, False)]
    heights = [p.bbox[3] - p.bbox[1] for row in table.rows for cell in row for p in cell]
    if not heights or not table.cell_boxes or table.header_rows or table.closed or table.leading_form_words:
        return whole
    h = median(heights)
    sections = _sections(table, image, h) if h >= 6 else []
    if len(sections) < 2:
        return whole
    owners = {}
    parts = []
    for start, end, outside in sections:
        if any(r < end < r + span for (r, _), span in table.rowspans.items()):
            return whole
        rows = table.rows[start:end]
        for row in rows:
            for cell in row:
                for piece in cell:
                    if owners.setdefault(id(piece.line), start) != start:
                        return whole

        def spans(values):
            return {(r - start, c): v for (r, c), v in values.items() if start <= r < end}

        part = replace(table, rows=rows, lines=[], cell_boxes=table.cell_boxes[start:end],
                       spans=spans(table.spans), rowspans=spans(table.rowspans), duplicates=0)
        parts.append((part, outside))
    by_start = {start: part for (start, _, _), (part, _) in zip(sections, parts)}
    body = next((part for part, outside in parts if not outside), None)
    if body is None:
        return whole
    body.duplicates = table.duplicates
    for line in table.lines:
        by_start.get(owners.get(id(line)), body).lines.append(line)
    return parts


def _box(boxes):
    return [min(b[0] for b in boxes), min(b[1] for b in boxes), max(b[2] for b in boxes), max(b[3] for b in boxes)]


def _script(text):
    # Ignore direction marks a number or English word may have inherited from its OCR line.
    letters = " ".join(ch for ch in text if ch.isalpha())
    return is_rtl(letters) if letters else None


def _reading_order(rows, h, rtl):
    """Read parallel translations down their respective columns, then resume at the next full line."""
    i = 0
    while i < len(rows):
        row = rows[i]
        i += 1
        if len(row) == 2 and row[0].direction != row[1].direction and row[1].bbox[0] - row[0].bbox[2] > h:
            gutter = (row[0].bbox[2] + row[1].bbox[0]) / 2
            columns = [[row[0]], [row[1]]]
            while i < len(rows) and len(rows[i]) <= 2:
                sides = [int(line.bbox[0] > gutter) for line in rows[i]]
                if len(set(sides)) != len(sides) or any(
                    line.bbox[0] <= gutter <= line.bbox[2] or line.direction != row[side].direction
                    or line.bbox[1] - columns[side][-1].bbox[3] > h
                    for side, line in zip(sides, rows[i])
                ):
                    break
                for side, line in zip(sides, rows[i]):
                    columns[side].append(line)
                i += 1
            for column in reversed(columns) if rtl else columns:
                yield from column
        else:
            # Nearby notes can both be Hebrew even when the table runs left to right.
            directions = {line.direction for line in row}
            backward = directions == {"rtl"} if len(directions) == 1 else rtl
            yield from reversed(row) if backward else row


def _lines(pieces, scale, rtl):
    """Same baseline and nearby fragments make one phrase, in its own script's direction."""
    def center(item):
        return (item[0][1] + item[0][3]) / 2

    bands = []
    h = median(box[3] - box[1] for box, _, _ in pieces)
    for item in sorted(pieces, key=center):
        if (not bands or center(item) - center(bands[-1][-1]) > .5 * h
                or center(item) - center(bands[-1][0]) > h):
            bands.append([])
        bands[-1].append(item)
    rows = []
    for band in bands:
        phrases = []
        script = None
        for item in sorted(band, key=lambda p: p[0][0]):
            letters = _script(item[1])
            if (not phrases or item[0][0] - phrases[-1][-1][0][2] > 3 * h
                    or letters is not None and script is not None and letters != script):
                phrases.append([])
                script = None
            phrases[-1].append(item)
            if letters is not None:
                script = letters
        row = []
        for phrase in phrases:
            reverse = _script(" ".join(p[1] for p in phrase))
            if reverse is None:
                reverse = rtl
            if reverse:
                phrase.reverse()
            box = _box([p[0] for p in phrase])
            flags = list(dict.fromkeys(f for _, _, flags in phrase for f in flags))
            row.append(Line(" ".join(p[1] for p in phrase), [v / scale for v in box],
                            direction="rtl" if reverse else "ltr", flags=flags))
        rows.append(row)
    yield from _reading_order(rows, h / scale, rtl)


def _piece_flags(piece, flags, checks, scale):
    """A cell can contain several lines. A warning about one figure belongs only on its line."""
    from heocr.ocr.crnn import NUMBER_FLAG
    from heocr.pdf.ocrretryfigures import UNCONFIRMED

    x, y, right, bottom = piece.bbox

    def covers(entry):
        left, top, r, b = entry["bbox"]
        return x <= (left + r) * scale / 2 <= right and y <= (top + b) * scale / 2 <= bottom

    here = [entry for entry in checks if covers(entry)]
    keep = []
    for flag in flags:
        if flag == UNCONFIRMED and not any(word.unconfirmed for word in piece.words):
            continue
        if flag == NUMBER_FLAG and checks and not here:
            continue
        if any(entry.get(flag) for entry in checks) and not any(entry.get(flag) for entry in here):
            continue
        keep.append(flag)
    return keep


def as_text(part: TableRows, block: Block, scale: float, unread) -> Block:
    """Keep the settled readings and their warnings. Only the cell addresses cease to apply."""
    pieces = []
    readings = (block.checks or {}).get("number_readings", [])
    for r, (row, cells) in enumerate(zip(part.rows, block.cells)):
        for c, (held, cell) in enumerate(zip(row, cells)):
            checks = [e for e in readings if e.get("row") == r and e.get("column") == c and e.get("bbox")]
            for piece, text in zip(held, cell.text.split("\n", len(held) - 1)):
                flags = _piece_flags(piece, cell.flags, checks, scale) if len(held) > 1 else cell.flags
                pieces.append((piece.bbox, text, flags))
    lines = list(_lines(pieces, scale, block.direction == "rtl"))
    block.kind = "text"
    if all(line.direction == lines[0].direction for line in lines):
        block.direction = lines[0].direction
    block.lines = lines
    block.text = "\n".join(line.text for line in lines)
    block.bbox = _box([line.bbox for line in lines])
    block.cells = None
    table_flags = {"unruled_table", "table_horizontal_rules", "scan_table_detected"}
    block.flags = [f for f in block.flags if f not in table_flags] + ["outside_table_rule"]
    block.flags.extend(dict.fromkeys(f for line in lines for f in line.flags if f not in block.flags))
    if block.checks:
        block.checks.pop("scan_table", None)
        block.checks = block.checks or None
    for entry in readings:
        entry.pop("row", None)
        entry.pop("column", None)
    for item in unread:
        if item.bbox and block.bbox[1] <= (item.bbox[1] + item.bbox[3]) / 2 <= block.bbox[3] and item.detail:
            item.detail = re.sub(r"^row \d+, column \d+: ", "", item.detail)
    return block
