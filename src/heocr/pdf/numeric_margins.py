"""Running heads and notes fitted to the columns of a scanned number sheet."""

from __future__ import annotations

import re
from itertools import groupby
from statistics import median

from heocr.contract import Block, Line

_TITLE = re.compile(r"(?:^|\s)(?:table|לוח)\s*[-.:–]?\s*\d", re.I)
_NOTE = re.compile(r"^\s*(?:\(\d{1,2}\)|\*|(?:source|notes?|מקור|הער(?:ה|ות))\s*[:.])", re.I)
_KEEP = re.compile(r'\b(?:units?|percent|totals?|thousands?|millions?|ב?אלפי|ב?מיליוני|ב?אחוזים|סך|סה["״]?כ)\b', re.I)
_NUMBER = re.compile(r"[()+%.,0-9/–−-]+")
_WORD = re.compile(r"[א-תa-zA-Z]{2,}")


def bounds(rows):
    """A half-open interval of rows to keep. A numbered title stays with its column names."""
    whole = 0, len(rows)
    if len(rows) < 6 or len(rows[0]) < 3 or any(not c.bbox or c.rowspan > 1 for row in rows for c in row):
        return whole
    texts = [[c.text.strip() for c in row if c.text.strip()] for row in rows]
    numbers = [sum(bool(_NUMBER.fullmatch(s)) for s in row) for row in texts]
    body = [i for i, n in enumerate(numbers) if n >= 2]
    if len(body) < 3:
        return whole

    def height(i):
        return median(c.bbox[3] - c.bbox[1] for c in rows[i])

    pitch = median(height(i) for i in body)
    phrases = [" ".join(row) for row in texts]

    def prose(i, limit):
        # A long phrase forced into a few cells, in a band no taller than ordinary print.
        return (not numbers[i] and not _KEEP.search(phrases[i]) and len(_WORD.findall(phrases[i])) >= 3
                and any(len("".join(s.split())) >= 17 for s in texts[i]) and 0 < height(i) <= limit * pitch)

    first, end = whole
    for i in range(1, min(4, body[0])):
        if not prose(i - 1, 1.25) or len(texts[i - 1]) > 4 or re.search(r"\b(?:table|לוח)\b", phrases[i - 1], re.I):
            break
        if _TITLE.search(phrases[i]):
            first = i
            break
    # A note may wrap. Stop at the first doubtful row, even if there is a marker farther up.
    for i in range(len(rows) - 1, body[-1], -1):
        if not prose(i, 1.3):
            break
        if any(_NOTE.match(s) for s in texts[i]):
            end = i
    return first, end


def _box(boxes):
    return [fn(b[i] for b in boxes) for i, fn in enumerate((min, min, max, max))]


def _direction(text, fallback):
    first = re.search(r"[א-תa-zA-Z]", text)
    return ("rtl" if first[0] >= "א" else "ltr") if first else fallback or "rtl"


def _text(block, rows, checks):
    lines = []
    for row in rows:
        # Each of two translations on the same baseline has its own leading edge.
        fragments = ((c.direction or _direction(c.text, block.direction), c) for c in row if c.text.strip())
        for direction, run in groupby(fragments, key=lambda item: item[0]):
            ordered = sorted((c for _, c in run), key=lambda c: c.bbox[0], reverse=direction == "rtl")
            lines.extend(Line(c.text, c.bbox.copy(), direction=direction, flags=c.flags.copy()) for c in ordered)
    flags = list(dict.fromkeys(["ocr_unverified", "outside_numeric_grid", *(f for line in lines for f in line.flags)]))
    return Block("text", "\n".join(line.text for line in lines), source=block.source, tool=block.tool,
                 page=block.page, direction=block.direction, lines=lines, bbox=_box([line.bbox for line in lines]),
                 ocr=dict(block.ocr or {}), flags=flags, checks={"number_readings": checks} if checks else None)


def separate(block):
    """Use the finished readings, including disagreements, without recognizing a word twice."""
    rows = block.cells
    first, end = bounds(rows)
    if (first, end) == (0, len(rows)):
        return [block]
    before, kept, after = [], [], []
    top = min(c.bbox[1] for c in rows[first])
    bottom = max(c.bbox[3] for c in rows[end - 1])
    for entry in (block.checks or {}).get("number_readings", ()):
        i = entry.get("row")
        if i is None:
            box = entry.get("bbox")
            if not box:
                kept.append(entry)  # A sheet-level number check has no cell address to move.
                continue
            center = (box[1] + box[3]) / 2
            i = -1 if center < top else len(rows) if center > bottom else first
        if first <= i < end:
            kept.append({**entry, "row": i - first} if "row" in entry else entry)
        else:
            target = before if i < first else after
            target.append({k: v for k, v in entry.items() if k not in ("row", "column")})
    if block.checks and "number_readings" in block.checks:
        if kept:
            block.checks["number_readings"] = kept
        else:
            block.checks.pop("number_readings")
            block.checks = block.checks or None
    block.cells = rows[first:end]
    block.bbox = _box([c.bbox for row in block.cells for c in row])
    return ([_text(block, rows[:first], before)] if first else []) + [block] + (
        [_text(block, rows[end:], after)] if end < len(rows) else [])
