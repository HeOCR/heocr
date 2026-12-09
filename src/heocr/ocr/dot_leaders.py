"""Transcribe visible leaders between two located words on a Hebrew scan."""

from collections import Counter
from itertools import pairwise
from math import ceil, floor
import re
from statistics import median

from heocr import repairs
from heocr.contract import time_up
from heocr.ocr.leaders import MIN_DOTS, printed_rows

_DOT_FORMS = ".·•․…"
_DOT_GAP = re.compile(r"[ \t.·•․…]+")
_TOKEN = re.compile(r"\S+")
_PAGE_NUMBER = re.compile(r"[0-9]{1,6}")
_QUOTES = str.maketrans({"׳": "'", "״": '"'})


def _word_key(text):
    return text.translate(_QUOTES)


def _span(text, right, left):
    """Find a unique logical gap bounded by the located words."""
    tokens = [match for match in _TOKEN.finditer(text) if any(c.isalnum() for c in match[0])]
    right = _word_key(right.rstrip(_DOT_FORMS))
    left = _word_key(left)
    spans = []
    for first, second in pairwise(tokens):
        head = first[0].rstrip(_DOT_FORMS)
        if _word_key(head) == right and _word_key(second[0]) == left:
            start, end = first.start() + len(head), second.start()
            if _DOT_GAP.fullmatch(text[start:end]):
                spans.append((start, end))
    return spans[0] if len(spans) == 1 else None


def _anchors(row, words, page_numbers_only):
    first, last = row[0][0], row[-1][2]
    baseline = median(dot[3] for dot in row)
    pitch = median(b[0] - a[0] for a, b in pairwise(row))
    if any(abs(b[0] - a[0] - pitch) > max(1.5, pitch * .18) for a, b in pairwise(row)):
        return None  # a missing or merged dot leaves an uneven step; never infer a count for it
    pairs = []
    for left, right in pairwise(words):
        if not any("א" <= char <= "ת" for char in right.text):
            continue
        if page_numbers_only and not _PAGE_NUMBER.fullmatch(left.text):
            continue
        if any(word.unconfirmed or word.inserted for word in (left, right)):
            continue
        # The covered corner of a right-hand anchor may already have a dot
        # attached by OCR. A wider overlap could hide a real word or number.
        overlap = 2 * pitch if right.text[-1:] in _DOT_FORMS else 0
        if not (0 <= first - left.bbox[2] <= 2.5 * pitch and -overlap <= right.bbox[0] - last <= 2.5 * pitch):
            continue
        if not all(word.bbox[1] + (word.bbox[3] - word.bbox[1]) / 2 <= baseline <= word.bbox[3] + pitch / 4
                   for word in (left, right)):
            continue
        pairs.append((right.text, left.text))
    return pairs[0] if len(pairs) == 1 else None


def propose(gray, dpi, source, text, *, page_numbers_only=False):
    """Return non-overlapping edits and observed dot counts, or leave the line alone."""
    words = sorted((word for word in source.words if any(c.isalnum() for c in word.text)), key=lambda word: word.bbox[0])
    # A qualifying dot row must span many times the height of one mark.
    if not any(right.bbox[0] - left.bbox[2] >= 2 * MIN_DOTS for left, right in pairwise(words)):
        return []
    x0, y0, x1, y1 = source.bbox
    x0, y0 = max(0, floor(x0)), max(0, floor(y0))
    x1, y1 = min(gray.width, ceil(x1)), min(gray.height, ceil(y1) + 2)
    if not (x0 < x1 and y0 < y1 and y1 - y0 <= dpi / 2):
        return []
    proposed = {}
    ambiguous = set()
    for marks in printed_rows(gray.crop((x0, y0, x1, y1)), dpi):
        row = [(lx + x0, ty + y0, rx + x0, by + y0) for lx, ty, rx, by, _ in marks]
        anchors = _anchors(row, words, page_numbers_only)
        if anchors and (span := _span(text, *anchors)):
            if span in proposed:
                ambiguous.add(span)
            proposed[span] = len(row)
    return [(start, end, count) for (start, end), count in sorted(proposed.items(), reverse=True)
            if (start, end) not in ambiguous]


def apply(doc, blocks, sources, gray, dpi, *, below_title=None):
    """Keep word readings and their geometry, adding one period per observed dot."""
    counts, chars = [], 0
    for block in blocks:
        if time_up(doc):
            break
        if block.kind != "text" or block.source != "ocr":
            continue
        changes = Counter()
        for line in block.lines or ():
            source = sources.get(id(line))
            if not source or (below_title is not None and source.bbox[1] < below_title):
                continue
            original = line.text
            for start, end, count in propose(gray, dpi, source, line.text, page_numbers_only=below_title is not None):
                before = line.text[start:end]
                after = " " + "." * count + " "
                if before == after:
                    continue
                line.text = line.text[:start] + after + line.text[end:]
                shift = len(after) - len(before)
                for item in line.number_boxes or ():
                    if item["start"] >= end:
                        item["start"] += shift
                        item["end"] += shift
                changes[before, after] += 1
                counts.append(count)
                chars += count - sum(not c.isspace() for c in before)
            if line.text != original:
                line._align_words()
        if changes:
            block.text = "\n".join(line.text for line in block.lines)
            block.repairs.extend(repairs.record(repairs.OCR_PRINTED_DOT_LEADERS, changes))
    return counts, chars
