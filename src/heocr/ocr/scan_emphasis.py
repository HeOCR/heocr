"""Optional display hints for short Hebrew labels in scanned print.

A colon limits where to look. Only ink can supply a style. This never
identifies a speaker, changes a reading or promotes a block to a heading.
"""

import re
from dataclasses import dataclass
from difflib import SequenceMatcher
from statistics import median

import numpy as np

from heocr.handwriting_geometry import _find_boxes, _label8


@dataclass(frozen=True)
class _Word:
    index: int
    start: int
    end: int
    letters: int
    confidence: int
    stroke: float
    height: int
    density: float
    underlined: bool


def _measure(gray, box):
    """Estimate stroke width from horizontal and vertical ink runs."""
    x, y, right, bottom = map(round, box)
    h, w = bottom - y, right - x
    if (not 12 <= h <= 145 or not .67 * h <= w <= 25 * h or min(x, y) < 1
            or right >= gray.shape[1] or bottom + h // 2 >= gray.shape[0]):
        return None
    crop = gray[y:bottom + h // 2, x:right]
    white, black = int(crop.max()), int(crop.min())
    if white - black < 100:
        return None
    ink = crop < (white + black) / 2
    # A single thin, detached component nearly the full width of the word.
    # Remove it before estimating the weight of the letters above it.
    labels, count = _label8(ink)
    if not 0 < count < 150:
        return None
    rules = [t for t, b, l, r in _find_boxes(labels, count)
             if r - l >= .90 * w and .69 * h <= t <= 1.34 * h and b - t <= .23 * h
             and b < len(ink) and r - l > 6 * (b - t)]
    cut = rules[0] if len(rules) == 1 else h
    tile = ink[:min(cut, h)]
    rows = np.flatnonzero(tile.sum(1) >= max(2, .035 * w))
    if len(rows) < .47 * h:
        return None
    underlined = bool(len(rules) == 1 and 0 < cut - rows[-1] <= .42 * h
                      and tile[:, w // 8:w - w // 8].sum() > .06 * w * h)
    tile = tile[rows[0]:rows[-1] + 1]
    area = int(tile.sum())
    density = area / tile.size
    if not .075 < density < .73:
        return None
    horizontal = int((tile[:, 1:] & ~tile[:, :-1]).sum() + tile[:, 0].sum())
    vertical = int((tile[1:] & ~tile[:-1]).sum() + tile[0].sum())
    return round(2 * area / (horizontal + vertical), 4), len(tile), round(density, 4), underlined


def _words(gray, text, source):
    # Repairs and a line reader can change the words. Use only unchanged tokens.
    words = [w for w in source.words if not w.inserted]
    tokens = list(re.finditer(r"\S+", text))
    if max(len(words), len(tokens)) > 512:
        return
    matching = SequenceMatcher(None, [w.text for w in words], [t[0] for t in tokens], autojunk=False)
    for left, right, count in matching.get_matching_blocks():
        for i in range(count):
            word, token = words[left + i], tokens[right + i]
            letters = len(re.findall("[א-ת]", word.text))
            if letters and (measure := _measure(gray, word.bbox)):
                yield _Word(right + i, *token.span(), letters, round(word.confidence), *measure)


def _bold(text, words, height, stroke, density):
    """Only a complete short prefix, heavier than the page and any party attribution."""
    prefix = text.split("(")[0]
    length = len(prefix.split())
    if (not text.endswith(":") or not 2 <= len(text.split()) <= 10 or not 2 <= length <= 4
            or len(prefix) > 41 or any(c.isdigit() for c in prefix)):
        return []
    name = [w for w in words if w.start < len(prefix)]
    if len(name) != length or any(w.index != i or w.confidence < 45 or w.underlined for i, w in enumerate(name)):
        return []
    full = [w for w in name if w.letters >= 2]
    if len(full) < 2 or sum(w.letters for w in full) < 5:
        return []
    raw = [round(w.stroke / stroke, 3) for w in full]
    if min(raw) < 1.025 or median(raw) < 1.115:
        return []
    if (median(round(_scaled(w, height) / stroke, 3) for w in full) < 1.11
            or median(round(w.density / density, 3) for w in full) < 1.10):
        return []
    rest = [round(w.stroke / stroke, 3) for w in words if w.start >= len(prefix) and w.letters >= 2]
    if rest and median(raw) < 1.09 * median(rest):
        return []
    return [(w.start, w.end, "bold") for w in name]


def _scaled(word, height):
    # Larger type also has heavier strokes. Discount that increase.
    return word.stroke / max(.83, min(1.5, word.height / height)) ** .68


def mark(gray, blocks, sources):
    """Attach transient spans while the OCR boxes still refer to the upright image."""
    lines = [(line, sources[id(line)]) for block in blocks if block.kind == "text" and block.source == "ocr"
             for line in block.lines or () if id(line) in sources]
    if not any(1 <= line.text.find(":") <= 40 or line.text.endswith(":") for line, _ in lines):
        return
    pixels = np.asarray(gray)
    body, candidates = [], []
    for line, source in lines:
        words = list(_words(pixels, line.text, source))
        body.extend(w for w in words if w.letters >= 3 and not w.underlined and w.confidence >= 25)
        if ":" in line.text:
            candidates.append((line, words))
    if len(body) < 20:
        return
    height = median(w.height for w in body)
    stroke = median(_scaled(w, height) for w in body)
    density = median(w.density for w in body)
    for line, words in candidates:
        colon = line.text.find(":")
        spans = [(w.start, w.end, "underline") for w in words
                 if 1 <= colon <= 40 and w.start < colon and w.index <= 4
                 and w.underlined and w.confidence >= 25 and w.letters >= 2]
        if not spans:
            spans = _bold(line.text, words, height, stroke, density)
        if spans:
            line._scan_emphasis = (line.text, tuple(spans))
