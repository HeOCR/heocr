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


def _colon_gap(gray, right, left, *, mark=None):
    """Locate two aligned dots between words and check the proposed spacing."""
    h = min(_height(right), _height(left))
    top, bottom = max(left[1], right[1]), min(left[3], right[3])
    if h < 10 or bottom - top < .65 * h or not .25 * h <= right[0] - left[2] <= 1.5 * h:
        return False
    y = min(left[1], right[1])
    ink = _ink(gray, (left[2], y, right[0], max(left[3], right[3])))
    if ink is None:
        return False
    rows = np.flatnonzero(np.diff(np.r_[False, ink.any(axis=1), False]))
    if len(rows) != 4:
        return False
    a, b, c, d = rows
    # Ascenders and descenders can shift the word boxes. Both dots must
    # sit in the strip common to the two words.
    if y + a < top or y + d > bottom or not .08 * h <= c - b <= .45 * h:
        return False
    dots = []
    for band in (ink[a:b], ink[c:d]):
        cols = np.flatnonzero(band.any(axis=0))
        width = cols[-1] - cols[0] + 1
        if not (2 <= width <= .3 * h and 2 <= len(band) <= .3 * h
                and len(cols) == width and band.sum() >= .45 * width * len(band)):
            return False
        dots.append((cols[0], cols[-1]))
    (x, r), (u, v) = dots
    gap = ink.shape[1] - 1 - max(r, v)
    if max(x, u) > min(r, v):
        return False
    if mark is None:
        return 0 < gap < min(x, u)

    # A separately boxed colon needs word-sized gaps on both sides. Check
    # all four edges against the actual ink, allowing for OCR box rounding.
    small, large = sorted((gap, min(x, u)))
    bounds = (ceil(left[2]) + min(x, u), ceil(y) + a, floor(right[0]) - gap, ceil(y) + d)
    return (small >= .25 * h and large <= 1.75 * small
            and all(abs(actual - reported) <= .1 * h for actual, reported in zip(bounds, mark, strict=True)))


def _label_separator(gray, source, tokens, seen, got):
    """A bold run-in heading ends with the same word that starts the body."""
    if len(got) != len(seen) or ":" in got or source.text.count(":") != 1:
        return None
    for i in range(1, min(4, len(got) - 1)):
        label = got[i]
        if (not label.endswith(":") or label[:-1] != got[i + 1] or len(label) < 5
                or not _HEBREW.fullmatch(label[:-1]) or not _HEBREW.fullmatch(got[i - 1])
                or got[i - 1:i + 2] != seen[i - 1:i + 2]):
            continue
        prev, head, body = source.words[i - 1:i + 2]
        if any(w.confidence < 85 or w.inserted or w.unconfirmed for w in (prev, head, body)):
            return None
        h = min(_height(head.bbox), _height(body.bbox))
        before, after = prev.bbox[0] - head.bbox[2], head.bbox[0] - body.bbox[2]
        if not (h >= 18 and _same_baseline(head.bbox, body.bbox)
                and .3 * h <= min(before, after) <= max(before, after) <= h):
            return None
        ink, plain = _ink(gray, head.bbox), _ink(gray, body.bbox)
        space = _ink(gray, (body.bbox[2], max(body.bbox[1], head.bbox[1]),
                            head.bbox[0], min(body.bbox[3], head.bbox[3])))
        if ink is None or plain is None or space is None or space.any() or not plain.any():
            return None
        spans = np.flatnonzero(np.diff(np.r_[False, ink.any(axis=0), False])).reshape(-1, 2)
        if len(spans) < 4:
            return None
        (a, b), (start, _) = spans[:2]
        gap = start - b
        # Compare spacing and weight on the same letters. Ordinary kerning
        # must be much tighter than the blank strip before the colon.
        if (gap < max(.25 * h, .5 * before, 2 * max(spans[2:, 0] - spans[1:-1, 1]))
                or abs(ink.shape[1] - start - plain.shape[1]) > .12 * plain.shape[1]
                or ink[:, start:].mean() < 1.2 * plain.mean()):
            return None
        dots = ink[:, a:b]
        edges = np.flatnonzero(np.diff(np.r_[False, dots.any(axis=1), False]))
        if len(edges) != 4:
            return None
        top, mid, low, end = edges
        if not (.15 * h <= b - a <= .45 * h and .08 * h <= low - mid <= .4 * h
                and top < h / 2 < end):
            return None
        for dot in (dots[top:mid], dots[low:end]):
            if not (.65 * (b - a) <= len(dot) <= 1.35 * (b - a) and dot.mean() >= .5):
                return None
        return tokens[i].start(), tokens[i].end(), label[:-1] + " :"
    return None


def _join_colon(gray, source, tokens, seen, got):
    """Require the same colon in both readings and intact Hebrew words on both sides."""
    if len(got) != len(seen) + 1 or got.count(":") != 1:
        return None
    i = got.index(":") - 1
    if not 0 < i < len(seen) - 1 or not all(_HEBREW.fullmatch(got[j]) for j in (i - 1, i, i + 2)):
        return None
    joined = got[:i] + [got[i] + ":"] + got[i + 2:]
    # Allow a final period only in the line reading. Leave it untouched.
    if joined != seen and not (joined[:-1] == seen[:-1] and joined[-1] == seen[-1] + "."):
        return None
    prev, word, following = source.words[i - 1:i + 2]
    if any(w.confidence < 85 or w.inserted or w.unconfirmed for w in (prev, word, following)):
        return None
    if prev.bbox[0] <= word.bbox[2] or not _colon_gap(gray, word.bbox, following.bbox):
        return None
    if _label_separator(gray, source, tokens, seen, joined):
        return None
    return tokens[i].start(), tokens[i + 1].end(), seen[i]


def _split_colon(gray, source, tokens, seen, got):
    """An isolated Hebrew label and numeric value with a separately read colon."""
    if (len(seen) != 3 or seen[1] != ":" or not _HEBREW.fullmatch(seen[0])
            or not re.fullmatch(r"[0-9]+(?:[-/][0-9]+)*", seen[2])
            or got != [seen[0] + ":", seen[2]]):
        return None
    label, mark, value = source.words
    if (any(w.confidence < 85 or w.inserted or w.unconfirmed for w in source.words)
            or not _colon_gap(gray, label.bbox, value.bbox, mark=mark.bbox)):
        return None
    return tokens[0].start(), tokens[0].end(), seen[0] + " :"


_DURATION = {"שניות", "דקות", "שעות", "ימים", "שבועות", "חודשים", "שנים"}


def _duration_prefix(gray, source, tokens, seen, got):
    """Group a Hebrew prefix with its hyphenated count in repeated durations."""
    if len(got) != len(seen) + 1 or got.count("-") != 1:
        return None
    i = got.index("-") - 1
    if (i < 3 or i + 3 >= len(got) or got[i] != "ל" or got[i + 3] not in _DURATION
            or not re.fullmatch("[1-9][0-9]{0,2}", got[i + 2])
            or not _HEBREW.fullmatch(got[i - 1]) or seen != got[:i + 1] + got[i + 2:]):
        return None
    # Require an independent unsigned count of the same unit on this line.
    if not any(unit.text == got[i + 3] and re.fullmatch("[1-9][0-9]{0,2}", count.text)
               and all(w.confidence >= 80 and not w.inserted and not w.unconfirmed for w in (count, unit))
               for count, unit in zip(source.words[:i - 1], source.words[1:i])):
        return None
    prefix, number, unit = source.words[i:i + 3]
    if any(w.confidence < 80 or w.inserted or w.unconfirmed for w in (prefix, number, unit)):
        return None
    h = _height(number.bbox)
    gap = prefix.bbox[0] - number.bbox[2]
    if (not _same_baseline(prefix.bbox, number.bbox) or not 16 <= h <= 100
            or not 0 < gap <= .6 * h or unit.bbox[2] >= number.bbox[0]):
        return None
    # In RTL the short horizontal stroke must be inside the number box,
    # to the right of the digits. Reject long dashes and raised maqaf.
    ink = _ink(gray, number.bbox)
    if ink is None:
        return None
    spans = np.flatnonzero(np.diff(np.r_[False, ink.any(axis=0), False])).reshape(-1, 2)
    if len(spans) != len(number.text) + 1:
        return None
    start, end = spans[-1]
    mark = ink[:, start:end]
    rows = np.flatnonzero(mark.any(axis=1))
    if not (.2 * h <= end - start <= .45 * h and .35 * h <= rows[0] < rows[-1] <= .75 * h
            and rows[-1] - rows[0] + 1 <= .2 * h and mark[rows[0]:rows[-1] + 1].mean() >= .7
            and 0 < start - spans[-2, 1] <= .6 * h):
        return None
    return tokens[i].start(), tokens[i + 2].end(), "ל-" + number.text


def _word_change(gray, source, line):
    text = line.text
    original = source.words
    tokens = list(re.finditer(r"\S+", text))
    seen = [word.text for word in original]
    got = [token[0] for token in tokens]
    # Only spaces change. Corroborated scan digits keep their values and page
    # coordinates. Skip output with explicit token or number offsets.
    if ("ל - " in text and line.direction == "rtl" and not line.words and not line.number_boxes
            and (edit := _duration_prefix(gray, source, tokens, seen, got))):
        return edit
    if (":" in text and line.direction == "rtl" and not line.number_boxes
            and (not line.words or line._word_source is not None)):
        if " : " in text and (edit := _join_colon(gray, source, tokens, seen, got)):
            return edit
        if edit := _label_separator(gray, source, tokens, seen, got):
            return edit
        if edit := _split_colon(gray, source, tokens, seen, got):
            return edit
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
            if source is None or line._inserted or not (edit := _word_change(gray, source, line)):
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
