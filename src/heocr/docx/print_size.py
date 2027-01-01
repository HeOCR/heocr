"""Estimate editable body styles from the geometry of OCR lines, in points."""

from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass
from statistics import median
from unicodedata import category


A4_HEIGHT_TWIPS = 16838


@dataclass(frozen=True)
class Measure:
    # Word stores a font size in half-points and a minimum line height in twips.
    size: int
    leading: int


@dataclass
class Layout:
    styles: dict[str, Measure]
    pages: dict[int, str]
    margins: tuple[int, int, int, int]  # top, right, bottom, left in twips
    wraps: dict[int, set[tuple[str, str]]]


def _sample(line, width, height):
    text = line.text.strip()
    if not line.bbox or len(text) < 18 or sum(c.isalpha() for c in text) < len(text) / 2:
        return None
    x, y, right, bottom = line.bbox
    if not (0 <= x < right <= width + 1 and 0 <= y < bottom <= height + 1
            and 3 <= bottom - y <= 32 and right - x >= width / 4):
        return None
    # A point under a letter takes no horizontal space. The vertical box can
    # include it, and can even overlap the neighbouring line.
    count = sum(category(c)[0] not in "MC" for c in text)
    return (right - x) / count


def _measure(heights, advances, pitches):
    if len(heights) < 8 or len(pitches) < 4:
        return None
    pitch = median(pitches)
    if sum(abs(v - pitch) <= .2 * pitch for v in pitches) * 3 < 2 * len(pitches):
        return None
    # Ordinary running text averages about half an em per character.
    # Require support from both the line height and the distance to the next
    # line. A wide word gap alone must not enlarge the type.
    size = min(2 * median(advances), 1.2 * median(heights), pitch / 1.15)
    half_points = min(32, max(16, round(2 * size)))
    return Measure(half_points, min(32, max(16, round(2 * pitch))) * 10)


def _edge(values):
    # A short last line and a lone mark in the margin give poor page edges.
    return sorted(values)[len(values) // 20]


def _continued(first, second):
    # Only a pair of long runs of letters inside one block. Keep tabbed
    # forms, numbers, labels, verse and the ends of sentences separate.
    a, b = first.text.rstrip(), second.text.lstrip()
    return (a and b and (a[-1].isalpha() or a[-1] == ",") and b[0].isalpha()
            and all(len(t.split()) >= 5 and sum(c.isalpha() for c in t) >= 24
                    and "\t" not in t and "  " not in t and not any(c.isdigit() for c in t)
                    for t in (a, b)))


def _fit(style, height, lines, has_table):
    ratio = A4_HEIGHT_TWIPS / (20 * height)
    if ratio < 1:
        return Measure(max(16, round(style.size * ratio)),
                       10 * max(16, round(style.leading / 10 * ratio)))
    # Some image-only PDFs describe a sheet much smaller than the paper
    # used for editing. Enlarge only when the recorded lines fit on A4
    # at ordinary body size with an inch at each end. A table needs its
    # own space, which the line count cannot predict.
    if ratio >= 1.5 and style.size < 24 and not has_table:
        leading = max(style.leading, 300)  # at least 15 pt for the usual 12 pt body
        if lines * leading <= A4_HEIGHT_TWIPS - 2 * 1440:
            return Measure(24, leading)
    return style


def measure(doc) -> Layout | None:
    """Choose one style unless ample, consistent measurements show a size change."""
    if not doc.pages or any(page.route != "ocr" for page in doc.pages):
        return None
    blocks = defaultdict(list)
    line_counts = defaultdict(int)
    tables = set()
    for block in doc.blocks:
        line_counts[block.page] += max(1, len(block.lines or ()))
        if block.kind == "table":
            tables.add(block.page)
        if block.kind == "text" and block.role == "body" and block.source == "ocr":
            blocks[block.page].append(block)

    pages = {}
    wraps = defaultdict(set)
    edges = []
    usable = []
    for page in doc.pages:
        w, h = page.width, page.height
        if not (180 <= w < h) or {"ocr_page_turned", "hw_page_turned"} & set(page.flags):
            continue
        # A few fragments between stamps cannot establish the body style.
        if "ocr_short_for_ink" in page.flags and (page.coverage.get("ink_outside_ocr_share") or 0) >= .5:
            continue
        usable.append(page.index)
        boxes, advances, pitches = [], [], []
        for block in blocks[page.index]:
            previous = None
            for line in block.lines or ():
                advance = _sample(line, w, h)
                if advance is None:
                    previous = None
                    continue
                x, y, right, bottom = line.bbox
                boxes.append(line.bbox)
                advances.append(advance)
                if previous:
                    a, b, c, d = previous.bbox
                    # Centre distance within one column, never across a gutter.
                    pitch = (y + bottom - b - d) / 2
                    if 7 <= pitch <= 32 and min(right, c) - max(x, a) >= w / 5:
                        pitches.append(pitch)
                        if (doc._join_paragraphs and not block.label and "ocr_rows" not in block.flags
                                and max(abs(x - a), abs(right - c)) <= pitch and _continued(previous, line)):
                            wraps[page.index].add((previous.text, line.text))
                previous = line
        style = _measure([b - y for _, y, _, b in boxes], advances, pitches)
        if style:
            pages[page.index] = style, len(pitches)
            edges.append((_edge([y for _, y, _, _ in boxes]), _edge([w - r for _, _, r, _ in boxes]),
                          _edge([h - b for _, _, _, b in boxes]), _edge([x for x, _, _, _ in boxes])))
    if not pages:
        return None

    # Pick an observed style close to the document median. Averaging two
    # very different pages would produce a size printed on neither of them.
    middle = median(s.size for s, _ in pages.values())
    normal, _ = min(pages.values(), key=lambda pair: (abs(pair[0].size - middle), -pair[1]))
    styles = {"ScanBody": normal}
    names = dict.fromkeys(usable, "ScanBody")
    for index, (style, pairs) in pages.items():
        if pairs >= 8 and abs(style.size - normal.size) >= 5 and abs(style.leading - normal.leading) >= 30:
            name = f"ScanBody{style.size}L{style.leading}"
            styles[name] = style
            names[index] = name
    # Scale the chosen style, including an inherited one on a sparse page.
    # Ordinary A4 scans rounded to whole points keep the same half-points.
    for page in doc.pages:
        if page.index not in names:
            continue
        style = styles[names[page.index]]
        fit = _fit(style, page.height, line_counts[page.index], page.index in tables)
        if fit != style:
            name = f"ScanBody{fit.size}L{fit.leading}"
            styles[name] = fit
            names[page.index] = name
    styles = {name: styles[name] for name in dict.fromkeys(names.values())}

    # The output sheet is A4. Keep its printable area at least as wide as
    # before, including for tables. Never put body text in the header area.
    margins = tuple(min(1440, max(720, round(2 * median(side)) * 10)) for side in zip(*edges))
    return Layout(styles, names, margins, wraps)


def _separate(first: str, second: str) -> bool:
    """Positive signs of separate entries among lines retained by paragraph reflow."""
    a, b = first.strip(), second.strip()
    if not a or not b or "\t" in first or "\t" in second:
        return False
    # A folio set between dashes, or a short heading introducing the entries below.
    if re.fullmatch(r"[-–—]\s*\d+\s*[-–—]", a) or re.fullmatch(r"[א-ת]+(?: [א-ת]+){0,2}:", a):
        return True
    # Successive contents entries with page numbers, or a new labelled note.
    if (all(re.fullmatch(r"[א-ת][^\d]{1,60} \d{1,3}", line) for line in (a, b))
            and all(any(mark in line for mark in ".–—-") for line in (a, b))
            and int(a.split()[-1]) < int(b.split()[-1])):
        return True
    if a.endswith(":") and re.match(r"\([א-ת]{1,3}\)\s", b):
        return True
    # Short, independently punctuated lines of dialogue or a sign-off.
    if re.fullmatch(r"[א-ת]\. [א-ת]{2,12}\.", a) and b[0].isdigit():
        return True
    return (len(a.split()) <= 4 and len(b.split()) <= 4
            and a.endswith(("!", "?")) and b.endswith(("!", "?", ".")))


def paragraphs(text, wraps):
    """Reflow measured continuations. A missing measurement leaves the line break intact."""
    lines = text.split("\n")
    pending = [lines[0]]
    for first, second in zip(lines, lines[1:]):
        if (first, second) in wraps:
            pending.append(" ")
        elif _separate(first, second):
            yield "".join(pending)
            pending = []
        else:
            pending.append("\n")
        pending.append(second)
    yield "".join(pending)
