"""Locate one unread marker between two aligned, numbered Hebrew items."""

from dataclasses import dataclass
from itertools import pairwise
import re

from PIL import Image, ImageOps

from heocr.contract import Block, Line, time_up
from heocr.ocr.tesseract import OcrLine, OcrUnavailable, OcrWord

_MARKER = re.compile(r"(?:\([1-9][0-9]?\)|[1-9][0-9]?\.)")
_SYMBOLS = {"₪", "•", ".", "()"}


@dataclass(frozen=True)
class Row:
    block: Block
    line: Line
    source: OcrLine
    anchor: OcrWord
    marker: OcrWord | None


def _beside(box, anchor):
    x, y, _, bottom = box
    h = bottom - y
    return (12 <= h <= 120 and .2 * h <= x - anchor[2] <= 5 * h
            and min(bottom, anchor[3]) - max(y, anchor[1]) >= .5 * h)


def _rows(blocks, sources):
    # The marker can be its own line immediately before its item.
    detached = None
    for block in blocks:
        if block.kind != "text":
            detached = None
            continue
        for line in block.lines or ():
            previous, detached = detached, None
            source = sources.get(id(line))
            if not source or not source.words or line.direction != "rtl" or line._inserted:
                continue
            first = source.words[0]
            if first.inserted or first.unconfirmed:
                continue
            if len(source.words) == 1 and _MARKER.fullmatch(first.text) and line.text == first.text:
                detached = first
                continue
            marked = first.text in _SYMBOLS or _MARKER.fullmatch(first.text)
            index = 1 if marked else 0
            if len(source.words) <= index:
                continue
            anchor = source.words[index]
            tokens = line.text.split()
            if (not re.match("[א-ת]{2}", anchor.text) or anchor.inserted or anchor.unconfirmed
                    or len(tokens) <= index or (marked and tokens[0] != first.text)
                    or tokens[index].rstrip(".,:;") != anchor.text.rstrip(".,:;")):
                continue
            marker = first if marked else previous
            if marker and not _beside(marker.bbox, anchor.bbox):
                continue
            yield Row(block, line, source, anchor, marker)


def _gap(rows, upper, lower, sources):
    a, b = rows[upper], rows[lower]
    first, last = a.marker, b.marker
    low, high = first.text, last.text
    x, y, right, bottom = first.bbox
    h = bottom - y
    edge = a.anchor.bbox[2]
    if (low[-1] != high[-1] or int(high.strip("().")) != int(low.strip("().")) + 2
            or min(first.confidence, last.confidence) < 65 or not 1.8 * h <= last.bbox[1] - y <= 16 * h
            or abs(last.bbox[2] - right) > .45 * h or abs(last.bbox[0] - x) > .45 * h
            or abs(b.anchor.bbox[2] - edge) > .5 * h):
        return
    options = [r for r in rows[upper + 1:lower] if abs(r.anchor.bbox[2] - edge) <= .5 * h
               and r.anchor.bbox[1] >= bottom and r.anchor.bbox[3] <= last.bbox[1]]
    if len(options) != 1:
        return
    row, = options
    if row.marker:
        box = row.marker.bbox
        if abs(box[2] - right) > .45 * h or abs(box[0] - x) > .45 * h:
            return
    else:
        # A detached number anywhere else in the record already owns this ink.
        mid = (row.anchor.bbox[1] + row.anchor.bbox[3]) / 2
        box = (x, mid - .75 * h, right, mid + .75 * h)
        if any(s.bbox[0] < right and s.bbox[2] > x and s.bbox[1] < box[3] and s.bbox[3] > box[1]
               for s in sources.values()):
            return
    return row, box, low


def candidates(blocks, sources, image, busy, limit):
    rows = list(_rows(blocks, sources))
    known = [i for i, r in enumerate(rows) if r.marker and _MARKER.fullmatch(r.marker.text)]
    for i, j in pairwise(known):
        if j == i + 1 or not (gap := _gap(rows, i, j, sources)):
            continue
        row, (x, y, right, bottom), low = gap
        if id(row.line) in busy or (row.line.words and row.line._word_source is None):
            continue
        h = bottom - y
        if not 12 <= h <= 180 or not .25 * h < right - x <= 3 * h:
            continue
        pad = round(.1 * h)
        if not (pad <= x and pad <= y and right + pad <= image.width and bottom + pad <= image.height):
            continue
        tile = image.crop((x - pad, y - pad, right + pad, bottom + pad)).convert("L")
        dark, paper = tile.getextrema()
        if paper - dark < 90:
            continue
        tile = tile.resize((tile.width * 2, tile.height * 2), Image.Resampling.LANCZOS)
        yield row, low, (x, right), ImageOps.expand(tile, border=tile.height // 3, fill=255)
        limit -= 1
        if not limit:
            return


def confirm(doc, numbers, jobs, dpi):
    """Both readers must see the full marker, punctuation included, on the isolated crop."""
    crops = [crop for _, _, _, crop in jobs]
    try:
        results = numbers.recognize_line_batch(crops, dpi)
        if len(results) != len(jobs) or time_up(doc):
            return
        readings = doc._crnn.read_many(crops)
    except (OcrUnavailable, ValueError):
        return
    if len(readings) != len(jobs) or time_up(doc):
        return
    for (row, low, margin, crop), result, reading in zip(jobs, results, readings, strict=True):
        if not reading or len(result.lines) != 1 or len(result.lines[0].words) != 1:
            continue
        word, = result.lines[0].words
        if (_MARKER.fullmatch(reading.text) and reading.text[-1] == low[-1]
                and int(reading.text.strip("().")) == int(low.strip("().")) + 1
                and word.text == result.lines[0].text == reading.text and word.confidence >= 80
                and not (word.inserted or word.unconfirmed)):
            yield row, reading.text, margin, crop
