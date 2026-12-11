"""Use the ink between positioned words to check scan line and word boundaries."""

from collections import Counter
from dataclasses import replace
from math import ceil, floor
import re
from statistics import median

import numpy as np

from heocr import repairs
from heocr.ocr.beside import _pieces
from heocr.ocr.regions import INK_LEVEL
from heocr.ocr.tesseract import OcrResult
from heocr.pdf.numberflags import number_locations

_HEBREW = re.compile(r"[א-ת]{2,}")


def _box(words):
    return [min(w.bbox[0] for w in words), min(w.bbox[1] for w in words),
            max(w.bbox[2] for w in words), max(w.bbox[3] for w in words)]


def _height(box):
    return box[3] - box[1]


def _same_baseline(a, b):
    h = min(_height(a), _height(b))
    return h >= 6 and min(a[3], b[3]) - max(a[1], b[1]) >= .8 * h and abs(a[3] - b[3]) <= .25 * h


def _ink(image, box):
    x0, y0, x1, y1 = box
    crop = (max(0, ceil(x0)), max(0, ceil(y0)), min(image.width, floor(x1)), min(image.height, floor(y1)))
    if crop[0] >= crop[2] or crop[1] >= crop[3]:
        return None
    return np.asarray(image.crop(crop)) < INK_LEVEL


def _safe_words(line):
    return (len(line.words) >= 2 and line.text.split() == [word.text for word in line.words]
            and not (line.number_readings or line.numbers_replaced or line.latin_runs_reread or line.marks_turned or line.marks_unsure)
            and all(not (w.inserted or w.unconfirmed) for w in line.words)
            and sum(bool(_HEBREW.fullmatch(w.text)) for w in line.words) >= 2)


def _split(image, line):
    if not _safe_words(line) or len(line.words) < 4:
        return None
    h = median(_height(word.bbox) for word in line.words)
    if h < 6 or _height(line.bbox) < 2 * h:
        return None
    rows, bottom = [], -1
    for word in sorted(line.words, key=lambda w: w.bbox[1]):
        if not rows or word.bbox[1] >= bottom:
            rows.append([])
        rows[-1].append(word)
        bottom = max(bottom, word.bbox[3])
    if len(rows) != 2 or any(sum(bool(_HEBREW.fullmatch(w.text)) for w in row) < 2 for row in rows):
        return None
    a, b = map(_box, rows)
    gap = b[1] - a[3]
    if (not .2 * h <= gap <= 1.1 * h or max(_height(a), _height(b)) > 1.5 * h
            or min(a[2], b[2]) - max(a[0], b[0]) < .55 * min(a[2] - a[0], b[2] - b[0])):
        return None
    between = _ink(image, (min(a[0], b[0]), a[3], max(a[2], b[2]), b[1]))
    if between is None:
        return None
    # A thin, continuous horizontal ruling can separate two rows just as white paper does.
    ink_rows = between.sum(axis=1)
    occupied = np.flatnonzero(ink_rows)
    if len(occupied) and (len(occupied) > max(1, .12 * h)
                          or occupied[-1] - occupied[0] + 1 != len(occupied)
                          or min(ink_rows[occupied]) < .9 * between.shape[1]):
        return None
    return _pieces(line, rows)


def _spans_join(line, paragraph, a, b, h):
    if line.paragraph != paragraph:
        return False
    x0, y0, x1, y1 = line.bbox
    dy = max(y0 - max(a[3], b[3]), min(a[1], b[1]) - y1)
    return (0 <= dy <= 1.25 * h and x0 <= a[2] - h and x1 >= b[0] + h
            and any(word.bbox[0] < a[2] and word.bbox[2] > b[0] for word in line.words))


def _join(image, first, second, neighbors):
    if first.paragraph != second.paragraph or not (_safe_words(first) and _safe_words(second)):
        return None
    left, right = sorted((first, second), key=lambda line: line.bbox[0])
    # A mixed-script run across the join can need a different logical order.
    if not (_HEBREW.fullmatch(right.words[-1].text) and _HEBREW.fullmatch(left.words[0].text)):
        return None
    a, b = left.bbox, right.bbox
    h = min(_height(a), _height(b))
    if not _same_baseline(a, b) or not 1 <= b[0] - a[2] <= .6 * h:
        return None
    if not any(_spans_join(line, first.paragraph, a, b, h) for line in neighbors):
        return None
    between = _ink(image, (a[2], max(a[1], b[1]), b[0], min(a[3], b[3])))
    if between is None or between.any():
        return None
    words = right.words + left.words
    return replace(right, text=" ".join(w.text for w in words), bbox=_box(words), words=words,
                   confidences=[w.confidence for w in words])


def repair_lines(gray, result):
    """Separate stacked word boxes or reunite adjacent fragments in the same printed row."""
    source = result.lines
    rows, split, joined = [], 0, 0
    i = 0
    while i < len(source):
        line = source[i]
        if parts := _split(gray, line):
            rows.extend(parts)
            split += 1
        elif i + 1 < len(source) and (whole := _join(gray, line, source[i + 1],
                                                      source[max(0, i - 1):i] + source[i + 2:i + 3])):
            rows.append(whole)
            joined += 1
            i += 1
        else:
            rows.append(line)
        i += 1
    return (OcrResult(rows, result.line_model_sha256) if split or joined else result), split, joined


def _word_change(gray, source, text):
    original = source.words
    tokens = list(re.finditer(r"\S+", text))
    seen = [word.text for word in original]
    got = [token[0] for token in tokens]
    if len(seen) < 2 or abs(len(seen) - len(got)) != 1 or "".join(seen) != "".join(got):
        return None
    # Align an otherwise identical line from both ends. At least one exact word anchors the disagreement.
    first = next(i for i, (a, b) in enumerate(zip(seen, got)) if a != b)
    tail = 0
    for a, b in zip(reversed(seen[first:]), reversed(got[first:])):
        if a != b:
            break
        tail += 1
    old, new = original[first:len(seen) - tail], tokens[first:len(got) - tail]
    if ({len(old), len(new)} != {1, 2} or not (first or tail)
            or any(not _HEBREW.fullmatch(w.text) or w.confidence < 85 or w.inserted or w.unconfirmed for w in old)
            or any(not _HEBREW.fullmatch(token[0]) for token in new)):
        return None
    if len(old) == 2:
        right, left = (word.bbox for word in old)
        if not _same_baseline(left, right) or not .2 * min(_height(left), _height(right)) <= right[0] - left[2]:
            return None
        between = _ink(gray, (left[2], max(left[1], right[1]), right[0], min(left[3], right[3])))
        if between is None or between.any():
            return None
    else:
        box = old[0].bbox
        ink = _ink(gray, box)
        if ink is None or _height(box) < 6:
            return None
        columns = np.flatnonzero(ink.any(axis=0))
        if len(columns) < .6 * ink.shape[1] or len(columns) < 2 or max(np.diff(columns)) - 1 >= .20 * _height(box):
            return None
    return new[0].start(), new[-1].end(), " ".join(w.text for w in old)


def repair_words(gray, blocks, sources, scale):
    """Restore a space, or join word fragments, only when both readers agree on the letters."""
    changed = Counter()
    for block in blocks:
        if not block.lines or (block.ocr or {}).get("engine") != "crnn":
            continue
        edits = Counter()
        for line in block.lines:
            source = sources.get(id(line))
            if source is None or line._inserted or not (edit := _word_change(gray, source, line.text)):
                continue
            start, end, replacement = edit
            before = line.text[start:end]
            line.text = line.text[:start] + replacement + line.text[end:]
            line._align_words()
            if line.number_boxes is not None:
                line.number_boxes = number_locations(line.text, source.words, lambda box: [v / scale for v in box])
            edits[before, replacement] += 1
            changed["split_words" if " " in replacement else "joined_words"] += 1
        if edits:
            block.text = "\n".join(line.text for line in block.lines)
            block.repairs.extend(repairs.record(repairs.OCR_SCAN_WORD_BOUNDARIES, edits))
    return changed
