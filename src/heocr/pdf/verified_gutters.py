"""Split OCR records at corroborated gutters using text that has already been read."""

from __future__ import annotations

from collections import Counter
from dataclasses import replace
import re
from statistics import median

from heocr.ocr import beside

_AMOUNT = re.compile(r"[+−-]?\d(?:[\d.,]*\d)?[%₪]?")
_ITEM_MARK = re.compile(r"[.(]?(?:[0-9]{1,4}|[א-ת](?=[.)]))[.)]?")
_NOTE_WORD = re.compile(r"[א-ת]{3,}")
_MIN_ROWS = 3
_NOTE_START = .72  # reserve the outer right for marginal notes


def _bounds(words, scale):
    return [operation(word.bbox[i] for word in words) / scale
            for i, operation in enumerate((min, min, max, max))]


def note_seams(lines, width):
    """Find cuts backed by the existing item and margin geometry."""
    items = beside.in_items(lines, keep_splits=True)
    if items is None:
        return {}
    role = {id(word): item.paragraph[0].split(".", 1)[0].rstrip("0123456789")
            for item in items for word in item.words}
    seams = {}
    for line in lines:
        # The notes must be on the outer right, with a true gap on this line.
        note = [word for word in line.words if role.get(id(word)) == "beside"]
        body = [word for word in line.words if role.get(id(word)) == "item"]
        if not note or not body or len(note) + len(body) != len(line.words):
            continue
        low = max(word.bbox[2] for word in body)
        high = min(word.bbox[0] for word in note)
        if low < high and (low + high) / 2 >= _NOTE_START * width:
            for word in line.words:
                seams[id(word)] = (low + high) / 2
    return seams


def _groups(words, seam):
    sides = [[], []]
    for word in words:
        if word.bbox[2] <= seam:
            sides[0].append(word)
        elif word.bbox[0] >= seam:
            sides[1].append(word)
        else:
            return None
    return sides if all(sides) else None


def split_line_crops(lines, seams):
    """Separate witnessed notes before recognition and consume their handled seams."""
    parts = []
    splits = 0
    for line in lines:
        relevant = {seams[id(word)] for word in line.words if id(word) in seams}
        groups = _groups(line.words, next(iter(relevant))) if len(relevant) == 1 else None
        if (groups is None or line.number_readings or line.latin_runs_reread or line.marks_turned or line.marks_unsure
                or any(word.inserted or word.unconfirmed for word in line.words)):
            parts.append(line)
            continue
        body, note = groups
        if not any(_NOTE_WORD.search(word.text) for word in note):
            parts.append(line)
            continue
        marker = min(note, key=lambda word: word.bbox[0])
        if _ITEM_MARK.fullmatch(marker.text) and len(note) > 1:
            # A detached item number between the two crops follows the closer body.
            note_gap = min(w.bbox[0] for w in note if w is not marker) - marker.bbox[2]
            body_gap = marker.bbox[0] - max(w.bbox[2] for w in body)
            if note_gap > 1.25 * body_gap:
                note = [w for w in note if w is not marker]
                body = [marker, *body]
        parts.extend(beside._pieces(line, [note, body]))
        for word in line.words:
            seams.pop(id(word), None)
        splits += 1
    return parts, splits


def _numeric_side(groups):
    sides = [i for i, words in enumerate(groups) if len(words) == 1 and _AMOUNT.fullmatch(words[0].text)]
    return sides[0] if len(sides) == 1 else None


def _line_cut(line, reading, seam, scale):
    words = reading.words
    groups = _groups(words, seam)
    if groups is None:
        return None
    first, second = sorted(groups, key=lambda side: side[0] is not words[0])
    cut = len(first)
    if first + second != words or line.text != " ".join(word.text for word in words):
        return None
    offset = len(" ".join(word.text for word in first)) + 1
    point = seam / scale
    if any(box["bbox"][0] < point < box["bbox"][2] for box in line.number_boxes or ()):
        return None

    def fragment(group, start, end, is_left):
        box = _bounds(group, scale)
        def belongs(bbox):
            return bbox[2] <= point if is_left else bbox[0] >= point
        scored = [{**word, "start": word["start"] - start, "end": word["end"] - start}
                  for word in line.words or () if start <= word["start"] < word["end"] <= end]
        return replace(line, text=line.text[start:end], bbox=box, flags=list(line.flags),
                       words=scored or None, _word_source=line.text[start:end] if scored else None,
                       _words=line._words[:cut] if start == 0 else line._words[cut:],
                       _scan_digits=tuple(d for d in line._scan_digits if belongs(d[2])),
                       number_boxes=[{**n, "start": n["start"] - start, "end": n["end"] - start}
                                     for n in line.number_boxes or ()
                                     if belongs(n["bbox"]) and start <= n["start"] < n["end"] <= end] or None)

    old_order = [fragment(first, 0, offset - 1, first is groups[0]),
                 fragment(second, offset, len(line.text), second is groups[0])]
    if sum(len(part.number_boxes or ()) for part in old_order) != len(line.number_boxes or ()):
        return None
    if sum(len(part._scan_digits) for part in old_order) != len(line._scan_digits):
        return None
    return old_order if first is groups[1] else old_order[::-1]


def split_notes(blocks, line_records, seams, scale):
    changed = 0
    for block in blocks:
        if not block.lines or block.kind != "text" or block.source != "ocr":
            continue
        if block.text != "\n".join(line.text for line in block.lines):
            continue
        parts = []
        for line in block.lines:
            reading = line_records.get(id(line))
            relevant = {seams[id(w)] for w in reading.words if id(w) in seams} if reading else set()
            split = _line_cut(line, reading, next(iter(relevant)), scale) if len(relevant) == 1 else None
            changed += split is not None
            parts.extend(split or [line])
        if len(parts) > len(block.lines):
            block.lines = parts
            block.text = "\n".join(line.text for line in parts)
    return changed


def _cell_words(pieces):
    return [word for piece in pieces for word in piece.words]


def _cuts(words, gap):
    """Wide spaces, each between a label and a single visibly complete amount."""
    columns = sorted(words, key=lambda word: word.bbox[0])
    for at in range(1, len(columns)):
        left, right = columns[:at], columns[at:]
        low = max(word.bbox[2] for word in left)
        high = right[0].bbox[0]
        if high - low < gap:
            continue
        other = right if len(left) == 1 and _AMOUNT.fullmatch(left[0].text) else (
            left if len(right) == 1 and _AMOUNT.fullmatch(right[0].text) else [])
        if any(ch.isalpha() for word in other for ch in word.text):
            yield (low + high) / 2


def locate_table(block, table, scale):
    """Export cell locations where both horizontal rulings and recurring column gaps support the table."""
    rows = table.rows
    if (not table.horizontal_rules or len(rows) < _MIN_ROWS or table.spans
            or len({len(row) for row in rows}) != 1):
        return 0
    heights = [word.bbox[3] - word.bbox[1]
               for row in rows for pieces in row for word in _cell_words(pieces)]
    if not heights or (minimum := .8 * median(heights)) <= 0:
        return 0
    boxes = [[_bounds(words, 1) if (words := _cell_words(pieces)) else None for pieces in row] for row in rows]
    checked = set()
    for column in range(len(rows[0]) - 1):
        pairs = [sorted((row[column], row[column + 1])) for row in boxes if row[column] and row[column + 1]]
        if len(pairs) >= _MIN_ROWS and min(hi[0] for _, hi in pairs) - max(lo[2] for lo, _ in pairs) >= minimum:
            checked.update((column, column + 1))
    count = 0
    for row, positions in zip(block.cells, boxes, strict=True):
        for column in checked:
            if positions[column] and row[column].bbox is None:
                row[column].bbox = [v / scale for v in positions[column]]
                count += 1
    return count


def split_table(block, table, scale):
    """Split one fused numeric column when several independent rows witness its gutter."""
    cells = block.cells
    if (not cells or len(cells) < _MIN_ROWS or table.spans or table.duplicates or block.checks or block.repairs
            or len({len(row) for row in cells}) != 1):
        return 0
    for column in range(len(cells[0])):
        items = [(_cell_words(pieces[column]), row[column]) for pieces, row in zip(table.rows, cells, strict=True)]
        nonempty = [(words, cell) for words, cell in items if words]
        if (len(nonempty) < _MIN_ROWS
                or any(cell.flags or cell.number_boxes or cell._scan_digits or cell.readings or cell.normalized_number
                       or cell.note_refs or cell.bidi_runs or cell.colspan != 1 or cell.rowspan != 1
                       or cell.text != " ".join(word.text for word in words)
                       for words, cell in items)):
            continue
        height = median(w.bbox[3] - w.bbox[1] for words, _ in nonempty for w in words)
        if height <= 0:
            continue
        # Three rows must show the same gap. Its centre can drift slightly
        # without penalising right-aligned values of differing lengths.
        candidates = [tuple(_cuts(words, 1.2 * height)) for words, _ in nonempty]
        votes = Counter(band for cuts in candidates for band in {round(x / height) for x in cuts})
        for band, support in votes.most_common():
            if support < _MIN_ROWS:
                break
            seam = median(x for cuts in candidates for x in cuts if round(x / height) == band)
            if any(not cuts or not any(abs(x - seam) <= height for x in cuts) for cuts in candidates):
                continue
            split = [_groups(words, seam) if words else [[], []] for words, _ in items]
            if any(groups is None for groups in split):
                continue
            numeric = {_numeric_side(groups) for groups, (words, _) in zip(split, items, strict=True) if words}
            if len(numeric) != 1 or None in numeric:
                continue
            for row, groups in zip(cells, split, strict=True):
                cell = row[column]
                sides = groups[::-1] if block.direction == "rtl" else groups
                positions = [_bounds(words, scale) if words else None for words in sides]
                row[column:column + 1] = [
                    replace(cell, text=" ".join(w.text for w in words), flags=[],
                            bbox=box, _scan_box=box if cell._scan_box is not None else None)
                    for words, box in zip(sides, positions, strict=True)
                ]
            return len(nonempty)
    return 0
