"""Corroborate a local numeric alternative with OCR of the same line crop."""

from collections import Counter
from dataclasses import dataclass
import re

from heocr import repairs
from heocr.contract import time_up
from heocr.ocr.tesseract import OcrUnavailable

MAX_CROPS = 8
_LOW_FIGURE_CONFIDENCE = .90
_NUMBER = re.compile(r"(?<!\w)[+−-]?[0-9]+(?:[.,:/][0-9]+)*(?:%|₪)?(?!\w)")
_HEBREW = re.compile(r"[א-ת]{2,}")
_DASHES = "-–—"
_JOINERS = set("+−-–—.%₪/")


def _anchors(text):
    return "".join(c for c in _NUMBER.sub("◇", text) if c.isalnum() or c == "◇")


@dataclass(frozen=True)
class Pair:
    start: int
    end: int
    separator: str
    marked: str | None


def _pair(text, left, right):
    start, end = left.start(), right.end()
    between = text[left.end():right.start()]
    if len(between) == 1 and between in _DASHES:
        pair = Pair(start, end, between, None)
    elif between == ")" and start > 0 and text[start - 1] == "(":
        pair = Pair(start - 1, end, "", left[0])
    elif between == "(" and text[end:end + 1] == ")":
        pair = Pair(start, end + 1, "", right[0])
    else:
        return None
    edges = text[max(0, pair.start - 1):pair.start] + text[pair.end:pair.end + 1]
    return None if any(c.isalnum() or c in _JOINERS for c in edges) else pair


@dataclass(frozen=True)
class Candidate:
    start: int
    end: int
    replacement: str
    anchors: str
    numbers: tuple[str, ...]
    slots: tuple[int, ...]
    # A pair's crop must still look like a range or parenthetical pair.
    pair_kind: str | None = None


def nominate(primary, reading):
    """Find one low-confidence digit change or a compact unsigned transposition."""
    text = reading.text
    anchors = _anchors(primary)
    if not _HEBREW.search(primary) or anchors != _anchors(text):
        return None
    first = list(_NUMBER.finditer(primary))
    second = list(_NUMBER.finditer(text))
    if len(first) != len(second):
        return None
    changed = tuple(i for i, (a, b) in enumerate(zip(first, second, strict=True)) if a[0] != b[0])
    numbers = tuple(number[0] for number in first)
    if len(changed) == 1:
        index, = changed
        a, b = first[index][0], second[index][0]
        if len(a) != len(b):
            return None
        changes = [(x, y) for x, y in zip(a, b, strict=True) if x != y]
        if len(changes) != 1 or not all(c.isdecimal() for c in changes[0]):
            return None
        value = b.lstrip("+−-").rstrip("%₪")
        evidence = [confidence for figure, confidence in reading.figures if figure == value]
        if len(evidence) != 1 or evidence[0] > _LOW_FIGURE_CONFIDENCE:
            return None
        return Candidate(second[index].start(), second[index].end(), a, anchors, numbers, changed)
    if len(changed) != 2 or changed[1] != changed[0] + 1:
        return None
    left, right = changed
    a, b, c, d = first[left], first[right], second[left], second[right]
    if not (a[0] == d[0] and b[0] == c[0] and a[0].isdecimal() and b[0].isdecimal()):
        return None
    source, target = _pair(primary, a, b), _pair(text, c, d)
    if source is None or target is None or source.marked != target.marked:
        return None
    if target.marked is None:
        kind, replacement = "range", a[0] + target.separator + b[0]
    else:
        kind, replacement = "parenthesis", primary[source.start:source.end]
    return Candidate(target.start, target.end, replacement, anchors, numbers, changed, kind)


def _confirm(candidate, result):
    if len(result.lines) != 1:
        return False
    line = result.lines[0]
    matches = list(_NUMBER.finditer(line.text))
    if (_anchors(line.text) != candidate.anchors
            or tuple(m[0] for m in matches) != candidate.numbers):
        return False
    seen = [(m[0], word.confidence) for word in line.words
            for m in _NUMBER.finditer(word.text) if not (word.inserted or word.unconfirmed)]
    if tuple(value for value, _ in seen) != candidate.numbers:
        return False
    if any(seen[i][1] < (50 if candidate.pair_kind else 60) for i in candidate.slots):
        return False
    if candidate.pair_kind:
        pair = _pair(line.text, *(matches[i] for i in candidate.slots))
        return pair is not None and (pair.marked is None) == (candidate.pair_kind == "range")
    return True


class Review:
    def __init__(self, doc, engine, page):
        self.doc, self.engine, self.page = doc, engine, page
        self.jobs = []

    def consider(self, block, line, reading, image, box):
        if len(self.jobs) >= MAX_CROPS or time_up(self.doc) or line._inserted or line.number_boxes or line._scan_digits:
            return
        if candidate := nominate(line.text, reading):
            self.jobs.append((block, line, reading.text, image.crop(box), candidate))

    def apply(self, dpi):
        if not self.jobs or time_up(self.doc):
            return 0
        self.doc._ocr_engines["numeric_alternatives_review", self.page] = True
        try:
            results = self.engine.recognize_line_batch([crop for _, _, _, crop, _ in self.jobs], dpi)
        except OcrUnavailable:
            return 0
        if len(results) != len(self.jobs):
            return 0
        touched, changed = {}, 0
        for (block, line, original, _, candidate), result in zip(self.jobs, results, strict=True):
            if line.text != original or not _confirm(candidate, result):
                continue
            a, b = candidate.start, candidate.end
            line.text = original[:a] + candidate.replacement + original[b:]
            line._align_words()
            changed += 1
            counts = touched.setdefault(id(block), (block, Counter()))[1]
            counts[original[a:b], candidate.replacement] += 1
        for block, counts in touched.values():
            block.text = "\n".join(line.text for line in block.lines)
            block.repairs.extend(repairs.record(repairs.OCR_NUMERIC_ALTERNATIVES, counts))
        return changed
