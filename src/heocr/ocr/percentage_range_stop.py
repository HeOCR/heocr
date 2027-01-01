"""Restore a sentence stop placed before a standalone percentage range."""

from collections import Counter
import re

from heocr import repairs
from heocr.ocr.boundary_punctuation import MAX_WORD_HEIGHT

_RANGE = re.compile(r"\.[1-9][0-9]%[-–][1-9][0-9]%")


def _closing_dot(gray, row):
    """Look for a separated baseline dot at the physical end of the RTL line."""
    if len(row.words) != 1 or row.words[0].inserted or row.words[0].unconfirmed:
        return False
    x, y, right, bottom = map(round, row.bbox)
    h = bottom - y
    if not (16 <= h <= MAX_WORD_HEIGHT and 3 * h <= right - x <= 10 * h
            and 0 <= x < right <= gray.width and 0 <= y < bottom <= gray.height):
        return False
    tile = gray.crop((x, y, x + h, bottom))
    dark, paper = tile.getextrema()
    if paper - dark < 100:
        return False
    mask = tile.point(lambda v: 255 if v < (dark + paper) / 2 else 0)
    bands = re.finditer(b"\x01+", bytes(mask.getprojection()[0]))
    dot, digit = next(bands, None), next(bands, None)
    if not digit or dot.start() > .08 * h or not .1 * h <= digit.start() - dot.end() <= .4 * h:
        return False
    _, top, width, end = mask.crop((dot.start(), 0, dot.end(), h)).getbbox()
    return (.08 * h <= width <= .23 * h and .65 * width <= end - top <= 1.4 * width
            and top >= .7 * h and end >= .9 * h)


def _range_context(previous, line):
    # A dot before a number may be decimal punctuation. Require a range
    # introduction or a punctuated peer at the same right margin.
    if not previous or previous.direction != "rtl":
        return False
    introduction = re.search(r"[א-ת]\s+(?:[בל]?טווח(?: של)?|[בל]?שיעור של|בין)$", previous.text)
    # A caption such as "participation percentage" can introduce the
    # numbers without an explicit "between". Require a bare Hebrew label.
    label = re.fullmatch(r"אחוזי? ה[א-ת]{2,}(?: [א-ת]+)*", previous.text)
    peer = re.fullmatch(r"בין [1-9][0-9]%[-–][1-9][0-9]%\.", previous.text)
    if not (introduction or label or peer):
        return False
    _, y, right, bottom = line.bbox
    h = bottom - y
    return 0 < y - previous.bbox[3] <= 2.5 * h and abs(right - previous.bbox[2]) <= h


def review(gray, blocks, sources):
    """Move only the stop. Keep both readings of disputed numbers intact."""
    previous = None
    changed = 0
    for block in blocks:
        if (block.kind != "text" or (block.ocr or {}).get("engine") != "crnn" or not block.lines
                or block.text != "\n".join(line.text for line in block.lines)):
            previous = None
            continue
        edits = Counter()
        for line in block.lines:
            before, previous = previous, line
            if (line.direction != "rtl" or line._inserted or line._scan_verified or line.words or line.number_boxes
                    or not _RANGE.fullmatch(line.text) or not _range_context(before, line)):
                continue
            row = sources.get(id(line))
            if row and _closing_dot(gray, row):
                old = line.text
                line.text = old[1:] + "."
                edits[old, line.text] += 1
                changed += 1
        if edits:
            block.text = "\n".join(line.text for line in block.lines)
            block.repairs.extend(repairs.record(repairs.OCR_PERCENTAGE_RANGE_STOP, edits))
    return changed
