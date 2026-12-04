"""Retain corroborated short figures when a scan's table is rebuilt from pieces."""

from collections import Counter
import re
from statistics import median

SHORT = re.compile(r"[0-9]{1,3}")
SCRAPS = re.compile(r"(?:[A-Za-z]{1,2}[0-9]{0,2}|[0-9]{1,2}[A-Za-z]{1,2}|\*|)")
RETRY_DPI = 200
UNCONFIRMED = "table_figures_unconfirmed"
DIFFER = "number_readers_differ"


def _short_positions(texts):
    separators = {"+", "-", "−", "–", ".", ",", "/", "%", "₪"}
    for i, text in enumerate(texts):
        neighbours = texts[max(0, i - 1):i] + texts[i + 1:i + 2]
        if SHORT.fullmatch(text) and not any(word.strip("\u200e\u200f") in separators for word in neighbours):
            yield i


def located(words, place):
    words = list(words)
    return tuple((words[i].text, words[i].confidence, place(words[i].bbox))
                 for i in _short_positions([word.text for word in words]))


def corroborated(digits, text, independently_read):
    """Keep a figure only where its slot in the ordinary line agrees in both reads."""
    tokens = text.split()
    seen = [tokens[i] for i in _short_positions(tokens)]
    if len(seen) != len(digits):
        return ()
    raw = Counter(figure for figure, _ in independently_read)
    settled = Counter(seen)
    # The line model can consult Tesseract when settling signs and lookalikes.
    # Its settled text alone cannot supply independent agreement.
    return tuple(item for item, word in zip(digits, seen)
                 if item[0] == word and item[1] >= 50 and raw[word] == settled[word])


def _center(box, axis):
    return (box[axis] + box[axis + 2]) / 2


def _points(boxes, axis):
    return median(_center(box, axis) for box in boxes), median(box[axis + 2] - box[axis] for box in boxes)


def _matches(block, figures):
    columns = []
    for column in zip(*block.cells):
        boxes = [cell._scan_box for cell in column if cell._scan_box and SHORT.fullmatch(cell.text)]
        columns.append(_points(boxes, 0) if len(boxes) >= 2 else None)
    for r, row in enumerate(block.cells):
        boxes = [cell._scan_box for cell in row if cell._scan_box]
        if len(boxes) < 2:
            continue
        y, height = _points(boxes, 1)
        for c, (cell, column) in enumerate(zip(row, columns)):
            if column is None:
                continue
            x, width = column
            if cell._scan_box is not None and abs(_center(cell._scan_box, 0) - x) > width:
                continue
            matches = [i for i, (_, _, box) in enumerate(figures)
                       if abs(_center(box, 0) - x) <= max(5, .75 * width)
                       and abs(_center(box, 1) - y) <= max(4, .65 * height)]
            if len(matches) == 1:
                yield matches[0], block, r, c


def keep_figures(ordinary, rebuilt):
    """Keep the piece grid, using the ordinary reading at an unambiguous cell position.

    The old figure needs agreement between the full-line reader and Tesseract.
    A complete piece figure with its own support can stand.
    """
    figures = [digit for block in ordinary for item in (
        [cell for row in block.cells for cell in row] if block.cells else
        [line for line in block.lines or () if line._scan_verified]
    ) for digit in item._scan_digits]
    if not figures:
        return 0, 0
    matches = [match for block in rebuilt if block.cells for match in _matches(block, figures)]
    claims = Counter(i for i, _, _, _ in matches)
    changed = {}
    changes = difference = 0
    for i, block, r, c in matches:
        if claims[i] != 1:
            continue
        cell = block.cells[r][c]
        word, confidence, box = figures[i]
        before = cell.text
        needs_evidence = (SHORT.fullmatch(before) and (len(before) < len(word) or UNCONFIRMED in cell.flags)
                          or SCRAPS.fullmatch(before) and len(before) <= 3)
        if before == word or not needs_evidence:
            continue
        if block.checks is None:
            block.checks = {}
        checks = block.checks.setdefault("number_readings", [])
        for entry in checks:
            if entry.get("row") == r and entry.get("column") == c:
                entry["used"] = False
        checks.append({
            "first": before, "second": word, "first_confidence": None,
            "second_confidence": round(confidence, 1), "model": "ordinary_scan",
            "bbox": list(box), "row": r, "column": c, "used": True,
        })
        difference += len(word) - len(before)
        changes += 1
        cell.text = word
        cell.flags[:] = [flag for flag in cell.flags if flag != UNCONFIRMED]
        if DIFFER not in cell.flags:
            cell.flags.append(DIFFER)
        changed[id(block)] = block
    for block in changed.values():
        if DIFFER not in block.flags:
            block.flags.append(DIFFER)
        if UNCONFIRMED in block.flags and not any(UNCONFIRMED in cell.flags for row in block.cells for cell in row):
            block.flags.remove(UNCONFIRMED)
    return changes, difference
