"""Restore one visually supported punctuation mark at a word boundary."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import math
import re
import unicodedata

from heocr import repairs
from heocr.contract import time_up
from heocr.ocr.bidi import display_with_order
from heocr.ocr.tesseract import OcrUnavailable

MARKS = ".,:;"
MAX_CROPS = 6
MAX_WORD_HEIGHT = 128  # bound the ink search when a layout box covers more than one line
_WORD = re.compile(r"\S+")
_ALPHA = re.compile(r"(?:[A-Za-z]{2,}|[א-ת]{2,})\Z")


def _components(pixels):
    remaining = set(pixels)
    while remaining:
        start = remaining.pop()
        group, stack = [start], [start]
        while stack:
            x, y = stack.pop()
            for point in ((x - 1, y), (x + 1, y), (x, y - 1), (x, y + 1)):
                if point in remaining:
                    remaining.remove(point)
                    group.append(point)
                    stack.append(point)
        yield group


def _geometry(component):
    xs, ys = zip(*component)
    return min(ys), max(ys), (min(xs) + max(xs)) / 2, max(xs) - min(xs) + 1, max(ys) - min(ys) + 1


def _shape(gray, owner, other):
    """Require isolated ink close to the owner and a recognizably shaped stop."""
    left, right = sorted((owner, other))
    x0, x1 = left[2], right[0]
    height = owner[3] - owner[1]
    depth = max(2, height // 3)
    y0, y1 = min(owner[1], other[1]), min(gray.height, owner[3] + depth)
    if not (6 <= height <= MAX_WORD_HEIGHT and 3 <= x1 - x0 <= height and 0 <= y0 < y1 <= gray.height):
        return None
    if min(owner[3], other[3]) - max(owner[1], other[1]) < height / 2:
        return None
    gap = gray.crop((x0, y0, x1, y1))
    dark, paper = gap.getextrema()
    if paper - dark < 85 or paper < 165:
        return None
    cutoff = (dark + paper) / 2
    ink = {(i % gap.width, i // gap.width) for i, v in enumerate(gap.tobytes()) if v < cutoff}
    if any(x in (0, gap.width - 1) or y in (0, gap.height - 1) for x, y in ink):
        return None
    distance = [x if left == owner else gap.width - 1 - x for x, _ in ink]
    if not distance or max(distance) > depth or max(distance) >= gap.width / 2:
        return None  # ink in the middle could belong to either word
    shapes = sorted(_geometry(group) for group in _components(ink))
    if len(shapes) not in (1, 2) or any(not 2 <= shape[3] <= depth for shape in shapes):
        return None
    top, bottom, center, width, tall = shapes[-1]
    baseline = owner[3] - 1 - y0
    if not baseline - depth <= top <= baseline:
        return None
    dot = 0.66 <= tall / width <= 1.33 and abs(bottom - baseline) <= max(1, height // 10)
    tail = 1.5 <= tall / width <= 2.7 and 1 < bottom - baseline <= depth
    if not (dot or tail):
        return None
    if len(shapes) == 1:
        return "." if dot else ","
    _, upper_bottom, upper_center, upper_width, upper_tall = shapes[0]
    if (0.66 <= upper_tall / upper_width <= 1.33 and 2 <= top - upper_bottom <= depth + 2
            and abs(center - upper_center) <= width / 2):
        return ":" if dot else ";"
    return None


def _stem(token):
    if token[-1:] in MARKS:
        token = token[:-1]
    return token if _ALPHA.fullmatch(token) else None


def _pair(words, owner, neighbor):
    hits = [(a, b) for a, b in zip(words, words[1:]) if _stem(a.text) == owner and b.text == neighbor]
    return hits[0] if len(hits) == 1 else None


def _visual_gap(text, first, stop, second, mark, left_to_right, rtl):
    """The proposed mark must display between its two adjacent logical anchors."""
    revised = text[:stop] + mark + text[first.end():]
    _, order = display_with_order(revised, rtl=rtl)
    positions = {source: position for position, source in enumerate(order)}
    delta = 1 + stop - first.end()
    owner = [positions[i] for i in range(first.start(), stop)]
    neighbor = [positions[i] for i in range(second.start() + delta, second.end() + delta)]
    at = positions[stop]
    if any(max(span) - min(span) + 1 != len(span) for span in (owner, neighbor)):
        return False
    if left_to_right:
        return max(owner) + 1 == at < min(neighbor) and all(revised[i].isspace() for i in order[at + 1:min(neighbor)])
    return max(neighbor) < at == min(owner) - 1 and all(revised[i].isspace() for i in order[max(neighbor) + 1:at])


def _box(word, origin):
    return tuple((math.floor if i < 2 else math.ceil)(v - origin[i % 2]) for i, v in enumerate(word.bbox))


@dataclass(frozen=True)
class Candidate:
    start: int
    stop: int
    before: str
    mark: str
    owner: str
    neighbor: str
    boxes: tuple


def nominate(crop, origin, text, source, rtl):
    """Use page-layout boxes as witnesses. Any second eligible gap makes the line ambiguous."""
    if any(unicodedata.category(c) == "Cf" or unicodedata.combining(c) for c in text):
        return None
    gray = crop.convert("L")
    tokens = list(_WORD.finditer(text))
    pairs = Counter((_stem(a[0]), b[0]) for a, b in zip(tokens, tokens[1:]))
    nominated = None
    for first, second in zip(tokens, tokens[1:]):
        owner, neighbor = _stem(first[0]), second[0]
        if owner is None or not any(ch.isalnum() for ch in neighbor) or pairs[owner, neighbor] != 1:
            continue
        anchors = _pair(source, owner, neighbor)
        if anchors is None or any(w.inserted or w.unconfirmed for w in anchors):
            continue
        a, b = (_box(word, origin) for word in anchors)
        if any(not (0 <= box[0] < box[2] <= gray.width and 0 <= box[1] < box[3] <= gray.height) for box in (a, b)):
            continue
        # The gap may not hide a third layout word, even if the kept transcription omitted it.
        left, right = sorted((a, b))
        top, bottom = min(a[1], b[1]), max(a[3], b[3])
        if any(word is not anchors[0] and word is not anchors[1]
               and left[2] < bounds[2] and bounds[0] < right[0] and top < bounds[3] and bounds[1] < bottom
               for word in source for bounds in (_box(word, origin),)):
            continue
        mark = _shape(gray, a, b)
        stop = first.start() + len(owner)
        previous = text[stop:first.end()]
        if (mark is None or mark == previous or not _visual_gap(text, first, stop, second, mark, a < b, rtl)):
            continue
        if nominated is not None:
            return None
        nominated = Candidate(stop, first.end(), previous, mark, owner, neighbor, (a, b))
    return nominated


def _overlap(a, b):
    shared = math.prod(max(0, min(a[i + 2], b[i + 2]) - max(a[i], b[i])) for i in (0, 1))
    return 2 * shared >= (a[2] - a[0]) * (a[3] - a[1])


def _confirm(candidate, result):
    if len(result.lines) != 1:
        return False
    line = result.lines[0]
    if line.text.split() != [word.text for word in line.words]:
        return False
    anchors = _pair(line.words, candidate.owner, candidate.neighbor)
    return bool(anchors and anchors[0].text == candidate.owner + candidate.mark
                and all(word.confidence >= 85 and not (word.unconfirmed or word.inserted)
                        and _overlap(source, word.bbox) for source, word in zip(candidate.boxes, anchors)))


def _number_boxes(line, candidate):
    delta = 1 - len(candidate.before)
    boxes = []
    for box in line.number_boxes or ():
        start, end = box["start"], box["end"]
        if line.text[start:end] != box["text"] or start < candidate.stop and end > candidate.start:
            return None
        boxes.append({**box, "start": start + delta, "end": end + delta} if start >= candidate.stop else box)
    return boxes


class Review:
    """Queue at most six corroboration crops and apply a single local repair per line."""

    def __init__(self, doc, engine, sources, page):
        self.doc, self.engine, self.sources, self.page = doc, engine, sources, page
        self.jobs = []

    def consider(self, block, line, image, box):
        if (len(self.jobs) == MAX_CROPS or time_up(self.doc) or line._inserted or block.repairs
                or "ocr_sign_unsure" in block.flags or "number_readers_differ" in block.flags
                or not (source := self.sources.get(id(line)))):
            return
        crop = image.crop(box)
        candidate = nominate(crop, box[:2], line.text, source.words, self.doc._rtl)
        if candidate is not None and _number_boxes(line, candidate) is not None:
            self.jobs.append((block, line, crop, candidate))

    def apply(self, dpi):
        if not self.jobs or time_up(self.doc):
            return 0
        # A retry on this page keeps the one-batch bound, even if the first OCR reading was rejected.
        self.doc._ocr_engines["boundary_punctuation_review", self.page] = True
        try:
            results = self.engine.recognize_line_batch([crop for _, _, crop, _ in self.jobs], dpi)
        except OcrUnavailable:
            return 0
        if len(results) != len(self.jobs):
            return 0
        touched, delta = {}, 0
        for (block, line, _, candidate), result in zip(self.jobs, results, strict=True):
            if not _confirm(candidate, result):
                continue
            if line.number_boxes:
                line.number_boxes = _number_boxes(line, candidate)
            line.text = line.text[:candidate.start] + candidate.mark + line.text[candidate.stop:]
            line._align_words()
            delta += 1 - len(candidate.before)
            counts = touched.setdefault(id(block), (block, Counter()))[1]
            counts[candidate.before, candidate.mark] += 1
        for block, counts in touched.values():
            block.text = "\n".join(line.text for line in block.lines)
            block.repairs.extend(repairs.record(repairs.OCR_BOUNDARY_PUNCTUATION, counts))
        return delta
