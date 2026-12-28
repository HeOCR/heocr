"""Separate OCR line boxes where several visual rows establish the same gap."""

from collections import Counter
from dataclasses import dataclass
from itertools import pairwise
from math import ceil, floor
import re
from statistics import median

import numpy as np

from heocr.ocr.beside import _pieces
from heocr.ocr.regions import INK_LEVEL
from heocr.pdf.ocrhorizontal import _rule_runs
from heocr.pdf.ocrtables import image_rulings

_ITEM = re.compile(r"[^\w]*(\d{1,3}|[^\W\d_])[^\w]*")
LISTED = 0.5  # of the lines start with an item's number, at least: the lines are a numbered list


@dataclass(frozen=True)
class Gap:
    line: int
    cut: int
    left: int
    right: int
    y: float
    ruled: bool


def _clear(ink, box, left, right, ignored):
    y0, y1 = max(0, floor(box[1])), min(ink.shape[0], ceil(box[3]))
    ys = [y for y in range(y0, y1) if y not in ignored]
    return bool(ys) and not ink[ys, left:right].any()


def _gaps(image, lines, scale):
    ink = np.asarray(image.convert("L")) < INK_LEVEL
    horizontal, _ = image_rulings(image, scale)
    rules = sorted((r.pos * scale, r.start * scale, r.end * scale) for r in horizontal)
    # A sustained set of rulings has its own table reader and fallback.
    # Leave its lines intact even when the first table detector abstains.
    bands = [(run[0].pos * scale, run[-1].pos * scale,
              median(r.start for r in run) * scale, median(r.end for r in run) * scale)
             for run in _rule_runs(horizontal)]
    heights = [w.bbox[3] - w.bbox[1] for line in lines for w in line.words if w.bbox[3] > w.bbox[1]]
    if not heights:
        return [], 0
    height = median(heights)
    gaps = []
    for index, line in enumerate(lines):
        if (not line.words or line.text != " ".join(word.text for word in line.words)
                or line.number_readings or line.latin_runs_reread or line.marks_turned or line.marks_unsure
                or any(word.inserted or word.unconfirmed for word in line.words)):
            continue
        words = sorted(line.words, key=lambda word: word.bbox[0])
        box = line.bbox
        y = (box[1] + box[3]) / 2
        reach = words[0].bbox[2]
        for cut, word in enumerate(words[1:], 1):
            left, right = max(0, ceil(reach)), min(image.width, floor(word.bbox[0]))
            reach = max(reach, word.bbox[2])
            if right - left < height:
                continue
            x = (left + right) / 2
            if any(top <= y <= bottom and start <= x <= end for top, bottom, start, end in bands):
                continue
            alongside = [r for r in rules if r[1] < x - height and r[2] > x + height]
            ruled = any(top[0] < y < bottom[0] and bottom[0] - top[0] < 14 * height
                        and max(abs(top[1] - bottom[1]), abs(top[2] - bottom[2])) <= 1.5 * height
                        for top, bottom in pairwise(alongside))
            if not ruled and right - left < max(1.8 * height, .022 * image.width):
                continue
            trim = max(1, round(height * .2))
            ignored = {row for y, _, _ in alongside for row in range(round(y) - 2, round(y) + 3)} if ruled else ()
            if left + trim < right - trim and _clear(ink, box, left + trim, right - trim, ignored):
                gaps.append(Gap(index, cut, left + trim, right - trim, y, ruled))
    return gaps, height


def _starts_with_item(line) -> bool:
    """Whether the number or letter of a list's item stands at the line's right end."""
    return bool(line.words) and _ITEM.fullmatch(max(line.words, key=lambda word: word.bbox[0]).text) is not None


def split_boxes(image, lines, scale, *, protected=(), whole_items=False):
    """Keep the source words and split before the normal layout and crop readers. ``whole_items``: where the lines are a
    numbered list, a line that is an item's number and its text stays whole; read alone, a number of one digit is easily taken
    for a letter. The few numbers of a law's sections are no list: side headings stand beside them."""
    if len(lines) < 4:
        return lines, 0
    gaps, height = _gaps(image, lines, scale)
    if whole_items and sum(_starts_with_item(line) for line in lines) >= LISTED * len(lines):
        several = Counter(gap.line for gap in gaps)
        gaps = [gap for gap in gaps if gap.ruled or several[gap.line] > 1 or gap.cut != len(lines[gap.line].words) - 1
                or not _starts_with_item(lines[gap.line])]
    gaps = [gap for gap in gaps if id(lines[gap.line]) not in protected]
    cuts = {}
    for gap in gaps:
        outer = gap.left >= .65 * image.width
        reach = (24 if outer else 12) * height
        support = sorted(other.y for other in gaps if other.ruled == gap.ruled
                         and abs(other.y - gap.y) <= reach
                         and min(other.right, gap.right) - max(other.left, gap.left) >= .4 * height)
        rows = []
        for y in support:
            if not rows or y - rows[-1] >= .65 * height:
                rows.append(y)
        if len(rows) >= (3 if gap.ruled or outer else 4):
            cuts.setdefault(gap.line, []).append(gap.cut)
    # One isolated cut can be a spanning heading. Several recurrent cuts
    # per row mark a table candidate for the usual layout path.
    if len(cuts) < 3 or sum(len(row_cuts) > 1 for row_cuts in cuts.values()) >= 3:
        return lines, 0
    out = []
    for index, line in enumerate(lines):
        if index not in cuts:
            out.append(line)
            continue
        words = sorted(line.words, key=lambda word: word.bbox[0])
        groups = [words[left:right] for left, right in pairwise([0, *cuts[index], len(words)])]
        out.extend(_pieces(line, groups[::-1]))
    return out, len(cuts)
