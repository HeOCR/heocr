"""Read whole lines of a scan that Tesseract's layout skipped, where the text detector sees them.

On pointed print above all, Tesseract's layout can pass over a line in the middle of a paragraph. The detector that reads photographs
piece by piece (``heocr.ocr.pieces``) finds such lines on a scan as well. A long piece that no line already read runs through is read
by itself and put between its neighbours. No line already read is changed."""

from __future__ import annotations

from dataclasses import replace
import re
from statistics import mean, median

from heocr.ocr import pieces
from heocr.ocr.tesseract import OcrResult, OcrUnavailable

LEAST_LINES = 8  # lines read on the page: with fewer there is no column to put a line into
LEAST_WIDTH = 0.15  # of the page's width: a shorter piece is a page number, a stamp or a mark in the margin
COVERED = 0.5  # of a piece's length runs through lines already read, at most, for it to be a skipped line
INSIDE = 0.15  # of a line's height at its top and bottom does not count: boxes of pointed lines reach into their neighbours'
LIKE_LINES = (0.5, 2.0)  # a piece is this high against the lines read, by the detector's own heights
LEVEL = 0.05  # radians: the pieces of a scan's lines lean this much, at most
SAME_COLUMN = 0.5  # of the narrower of two lines is over the other, in one column
MAX_FOUND = 40  # skipped lines on a page
MIN_LETTERS = 6
MIN_CONFIDENCE = 77  # Tesseract's mean for the line, or ...
READER_SURE = 0.80  # ... the line reader's
_HEBREW = re.compile(r"[\u05d0-\u05ea]")


def _runs_through(box, line) -> bool:
    """Whether the middle of ``box`` lies in ``line``'s height."""
    middle, edge = (box[1] + box[3]) / 2, INSIDE * (line[3] - line[1])
    return line[1] + edge <= middle <= line[3] - edge


def covered(box, lines) -> float:
    """The share of a box's width that lines already read run through."""
    total, end = 0.0, box[0]
    for left, right in sorted((max(box[0], b[0]), min(box[2], b[2])) for b in lines if _runs_through(box, b)):
        left = max(left, end)
        total += max(0.0, right - left)
        end = max(end, right)
    return total / max(1.0, box[2] - box[0])


def skipped(found, lines, width) -> list:
    """The detector's pieces that are whole lines no box of ``lines`` runs through."""
    long = [p for p in found if p.width >= LEAST_WIDTH * width and abs(p.angle) <= LEVEL]
    boxed = [(p, covered(p.bbox(), lines)) for p in long]
    read = [p.height for p, share in boxed if share > COVERED]
    if len(read) < LEAST_LINES:
        return []
    height = median(read)
    out = [p for p, share in boxed if share <= COVERED and LIKE_LINES[0] * height <= p.height <= LIKE_LINES[1] * height]
    return out if len(out) <= min(MAX_FOUND, len(read)) else []


def slot(box, lines) -> int | None:
    """The index in ``lines`` a skipped line belongs at: after the line above it in its column, or before the one below it."""
    middle = (box[1] + box[3]) / 2
    above, below = [], []
    for i, line in enumerate(lines):
        b = line.bbox
        over = min(box[2], b[2]) - max(box[0], b[0])
        if over < SAME_COLUMN * min(box[2] - box[0], b[2] - b[0]):
            continue
        at = (b[1] + b[3]) / 2
        (above if at < middle else below).append((abs(at - middle), i))
    if above and (not below or min(above)[0] <= 1.5 * min(below)[0]):
        return min(above)[1] + 1
    return min(below)[1] if below else None


def recover_found_lines(engine, find, image, result, dpi, stop=lambda: False, line_reader=None):
    """``result`` with the skipped lines ``find(image)`` shows, each read by itself; ``result`` itself when there are none.

    A line stands when Tesseract is sure of it, or ``line_reader`` is, which reads every line of the page afterwards."""
    native = result.lines
    if engine.psm != 3 or len(native) < LEAST_LINES or stop():
        return result
    found = find(image)
    missing = skipped(found, [line.bbox for line in native], image.width)
    if not missing or stop():
        return result
    try:
        read = pieces.read(engine, image, missing, dpi, around=found)
    except OcrUnavailable:
        return result
    unsure = {i for line, i in read if not line.confidences or mean(line.confidences) < MIN_CONFIDENCE}
    vouched = set()
    if unsure and line_reader is not None:
        gray, order = image.convert("L"), sorted(unsure)
        try:
            readings = line_reader.read_many([gray.crop([round(v) for v in missing[i].bbox()]) for i in order])
        except Exception:  # a reader failure leaves Tesseract's own measure
            readings = []
        vouched = {i for i, r in zip(order, readings) if r is not None and r.confidence is not None
                   and r.confidence >= READER_SURE and len(_HEBREW.findall(r.text)) >= MIN_LETTERS}
    insertions = {}
    for line, i in read:
        if len(_HEBREW.findall(line.text)) < MIN_LETTERS or i in unsure and i not in vouched:
            continue
        at = slot(line.bbox, native)
        if at is None:
            continue
        near = native[at - 1] if at and _follows(line, native[at - 1]) else native[min(at, len(native) - 1)]
        insertions.setdefault(at, []).append(replace(line, paragraph=near.paragraph))
    if not insertions:
        return result
    lines = []
    for i in range(len(native) + 1):
        lines += sorted(insertions.get(i, ()), key=lambda extra: extra.bbox[1])
        lines += native[i:i + 1]
    return OcrResult(lines, result.line_model_sha256)


def _follows(line, before) -> bool:
    """Whether ``before`` is the line right above ``line`` in its column."""
    over = min(line.bbox[2], before.bbox[2]) - max(line.bbox[0], before.bbox[0])
    return (over >= SAME_COLUMN * min(line.bbox[2] - line.bbox[0], before.bbox[2] - before.bbox[0])
            and before.bbox[1] < line.bbox[1] and line.bbox[1] - before.bbox[3] < line.bbox[3] - line.bbox[1])
