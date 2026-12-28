"""Read whole lines of a scan that Tesseract's layout skipped, where the text detector sees them.

On pointed print above all, Tesseract's layout can pass over a line in the middle of a paragraph. The detector that reads photographs
piece by piece (``heocr.ocr.pieces``) finds such lines on a scan as well. A piece that no line already read runs through is read by
itself and put between its neighbours: a long one anywhere, a short one only as the last line of a paragraph, which starts where the
lines above it start. A line already read changes in two cases: it is a part of a skipped line, or it is the same line and was read
less surely. The new reading then stands in its place."""

from __future__ import annotations

from collections import Counter
from dataclasses import replace
from difflib import SequenceMatcher
import re
from statistics import mean, median

from heocr.ocr import pieces
from heocr.ocr.tesseract import OcrResult, OcrUnavailable
from heocr.pdf.ocrpixel import is_flat

LEAST_LINES = 8  # lines read on the page: with fewer there is no column to put a line into
LEAST_WIDTH = 0.15  # of the page's width: a shorter piece may be a page number, a stamp or a mark in the margin
SHORT_WIDTH = 1.5  # of its height, at least, for a shorter piece to be the last line of a paragraph
SAME_START = 1.5  # of its height, at most, between where it starts and where the lines above it do
CLOSE_ABOVE = 2.2  # of its height, at most, between its middle and the middle of the line above it
COVERED = 0.5  # of a piece's length runs through lines already read, at most, for it to be a skipped line
INSIDE = 0.15  # of a line's height at its top and bottom does not count: boxes of pointed lines reach into their neighbours'
LIKE_LINES = (0.5, 2.0)  # a piece is this high against the lines read, by the detector's own heights
LEVEL = 0.05  # radians: the pieces of a scan's lines lean this much, at most
WIDER = 1.5  # times as wide as a skipped line and its other neighbour: a heading or a note across columns
SAME_COLUMN = 0.5  # of the narrower of two lines is over the other, in one column
MAX_FOUND = 40  # skipped lines on a page
MIN_LETTERS = 6
SHORT_LETTERS = 2  # for the last line of a paragraph
PART = 0.1  # of a skipped line's length, from which a line already read may be a part of it
SAME_PART = 0.75  # of that line's letters stand in the skipped line's reading in the same order
FEW_LETTERS = 2  # more in a skipped line than in the line already read there: a reading's slip, not a lost word
SAME_ROW = 0.4  # of the lower of two boxes is level with the other: they may be one line, by two engines' measures
SURER = 5  # higher, at least, in Tesseract's mean, for a second reading of a line to take the place of the first
NO_NUMBER = 30  # Tesseract's confidence in a number, below which it is a slip: a second reading without it can take the first one's place
MIN_CONFIDENCE = 77  # Tesseract's mean for the line, or ...
READER_SURE = 0.80  # ... the line reader's
ROW_GAP = 1.5  # of the higher box's height, at most, between two pieces of one line
_HEBREW = re.compile(r"[\u05d0-\u05ea]")
_NUMBER = re.compile(r"\d+|[A-Za-z]+")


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


def _ends_paragraph(box, lines) -> bool:
    """Whether a short ``box`` starts, on the right, where the line close above it starts, and that line is the longer one."""
    height, middle = box[3] - box[1], (box[1] + box[3]) / 2
    above = [b for b in lines if min(box[2], b[2]) > max(box[0], b[0]) and 0 < middle - (b[1] + b[3]) / 2 <= CLOSE_ABOVE * height]
    if not above:
        return False
    nearest = max(above, key=lambda b: b[1] + b[3])
    return abs(nearest[2] - box[2]) <= SAME_START * height and nearest[2] - nearest[0] > box[2] - box[0]


def skipped(found, lines, width) -> list:
    """The detector's pieces that are whole lines no box of ``lines`` runs through, the short last lines of paragraphs among them."""
    level = [p for p in found if abs(p.angle) <= LEVEL]
    boxed = [(p, covered(p.bbox(), lines)) for p in level if p.width >= LEAST_WIDTH * width]
    read = [p.height for p, share in boxed if share > COVERED]
    if len(read) < LEAST_LINES:
        return []
    height = median(read)

    def like(p):
        return LIKE_LINES[0] * height <= p.height <= LIKE_LINES[1] * height

    out = [p for p, share in boxed if share <= COVERED and like(p)]
    around = [*lines, *(p.bbox() for p in out)]
    out += [p for p in level if SHORT_WIDTH * p.height <= p.width < LEAST_WIDTH * width and like(p)
            and not covered(p.bbox(), lines) and _ends_paragraph(p.bbox(), around)]
    return out if len(out) <= min(MAX_FOUND, len(read)) else []


def _same_place(a, b) -> bool:
    """Whether two boxes can be of one line. Tesseract's box can end above the tails of the letters and the detector's below
    them, so that neither's middle lies in the other."""
    return (min(a[3], b[3]) - max(a[1], b[1]) >= SAME_ROW * min(a[3] - a[1], b[3] - b[1])
            and min(a[2], b[2]) - max(a[0], b[0]) >= SAME_COLUMN * min(a[2] - a[0], b[2] - b[0]))


def _read_already(line, native) -> int | None:
    """The index of the line of ``native`` that is ``line`` itself, or holds it: what it says in the same place has nearly all the
    letters of ``line``, though one of the two readings may have a few of them wrong."""
    letters = "".join(_HEBREW.findall(line.text))
    for i, old in enumerate(native):
        if not _same_place(line.bbox, old.bbox):
            continue
        there = [w.text for w in old.words if line.bbox[0] <= (w.bbox[0] + w.bbox[2]) / 2 <= line.bbox[2]] if old.words else [old.text]
        if _shared("".join(_HEBREW.findall(" ".join(there))), letters) >= SAME_PART * len(letters):
            return i
    return None


def _surer(line, old) -> bool:
    """Whether Tesseract, which read both, is surer of ``line`` than of ``old``, the same line, and ``line`` has no fewer words. A box
    that reaches into the next line, say, spoils the first reading."""
    return (bool(line.confidences and old.confidences) and mean(line.confidences) >= mean(old.confidences) + SURER
            and len(_HEBREW.findall(line.text)) >= len(_HEBREW.findall(old.text)) - FEW_LETTERS)


def _lacks_number(line, old) -> bool:
    """Whether ``old`` has a number or a foreign word that ``line`` has not, and that is no slip."""
    there = " ".join(w.text for w in old.words if w.confidence >= NO_NUMBER) if old.words else old.text
    return bool(Counter(_NUMBER.findall(there)) - Counter(_NUMBER.findall(line.text)))


def _shared(a, b) -> int:
    """How many letters of ``a`` stand in ``b`` in the same order."""
    return sum(m.size for m in SequenceMatcher(None, a, b, autojunk=False).get_matching_blocks())


def _parts(line, native) -> list | None:
    """The indices of the lines already read that are parts of ``line``; None when one runs through it and is something else, or
    has a number or a foreign word that ``line`` has not."""
    letters, out = "".join(_HEBREW.findall(line.text)), []
    others = Counter(_NUMBER.findall(line.text))
    for i, old in enumerate(native):
        large = covered(line.bbox, [old.bbox]) >= PART
        if not large and covered(old.bbox, [line.bbox]) <= COVERED:
            continue
        part = "".join(_HEBREW.findall(old.text))
        same = _shared(part, letters)
        numbers = Counter(_NUMBER.findall(old.text))
        if (part or numbers and not large) and len(part) < len(letters) and same >= SAME_PART * len(part) and numbers <= others:
            out.append(i)
        elif large:
            return None
    return out


def slot(box, lines) -> tuple[int, bool] | None:
    """Where in ``lines`` a skipped line belongs: the index, and whether it is that of the line below it in its column, which it
    goes before, and not one past the line above it."""
    middle, width = (box[1] + box[3]) / 2, box[2] - box[0]
    above, below = [], []
    for i, line in enumerate(lines):
        b = line.bbox
        over = min(box[2], b[2]) - max(box[0], b[0])
        if over < SAME_COLUMN * min(width, b[2] - b[0]):
            continue
        at = (b[1] + b[3]) / 2
        (above if at < middle else below).append((abs(at - middle), i))
    if not above or not below:
        return (min(above)[1] + 1, False) if above else (min(below)[1], True) if below else None
    (up, before), (down, after) = min(above), min(below)
    if after != before + 1:
        # Other lines are read between the two: a heading over two columns, or a note under them, says nothing of the column.
        upper, lower = (lines[i].bbox[2] - lines[i].bbox[0] for i in (before, after))
        if upper > WIDER * max(width, lower):
            return after, True
        if lower > WIDER * max(width, upper):
            return before + 1, False
    return (before + 1, False) if up <= 1.5 * down else (after, True)


def _in_order(extras) -> list:
    """Skipped lines that stand at one index: first those that end a column, then those that begin the next, each from the top
    down, and the pieces of one line from the right."""
    out = []
    for begins in (False, True):
        rows = []
        for line in sorted((line for first, line in extras if first == begins), key=lambda line: line.bbox[1] + line.bbox[3]):
            if rows and _runs_through(line.bbox, rows[-1][0].bbox):
                rows[-1].append(line)
            else:
                rows.append([line])
        out += [line for row in rows for line in sorted(row, key=lambda line: -line.bbox[2])]
    return out


def recover_found_lines(engine, find, image, result, dpi, stop=lambda: False, line_reader=None, unread=None):
    """``result`` with the skipped lines ``find(image)`` shows, each read by itself; ``result`` itself when there are none.

    A line stands when Tesseract is sure of it, or ``line_reader`` is, which reads every line of the page afterwards. The lines
    already read that are only parts of it make way for it. ``unread``, a list, gets the box of every other skipped line that reads
    as Hebrew but not surely, or has no place among the lines read, so that it is not lost without a word."""
    lost = [] if unread is None else unread
    native = result.lines
    if engine.psm != 3 or len(native) < LEAST_LINES or stop():
        return result
    found = find(image)
    missing = skipped(found, [line.bbox for line in native], image.width)
    if missing:
        gray, typical = image.convert("L"), median(line.bbox[3] - line.bbox[1] for line in native)
        missing = [p for p in missing if not is_flat(gray, p.bbox(), typical)]
    if not missing or stop():
        return result
    try:
        read = pieces.read(engine, image, missing, dpi, around=found)
    except OcrUnavailable:
        lost += [p.bbox() for p in missing]
        return result
    least = [MIN_LETTERS if p.width >= LEAST_WIDTH * image.width else SHORT_LETTERS for p in missing]
    unsure = {i for line, i in read if not line.confidences or mean(line.confidences) < MIN_CONFIDENCE}
    vouched = set()
    if unsure and line_reader is not None:
        order = sorted(unsure)
        try:
            readings = line_reader.read_many([gray.crop([round(v) for v in missing[i].bbox()]) for i in order])
        except Exception:  # a reader failure leaves Tesseract's own measure
            readings = []
        vouched = {i for i, r in zip(order, readings) if r is not None and r.confidence is not None
                   and r.confidence >= READER_SURE and len(_HEBREW.findall(r.text)) >= least[i]}
    insertions, gone = {}, set()
    for line, i in read:
        if len(_HEBREW.findall(line.text)) < least[i]:
            continue
        if i in unsure and i not in vouched:
            lost.append(missing[i].bbox())
            continue
        parts = _parts(line, native)
        twin = _read_already(line, native)
        if twin is not None:
            old = native[twin]
            fuller = len(_HEBREW.findall(line.text)) - len(_HEBREW.findall(old.text)) > FEW_LETTERS
            if not (fuller and parts):  # the line read there makes way for one with more of its words, or for a surer reading of it
                if parts is None or set(parts) - {twin} or _lacks_number(line, old) or not (fuller or _surer(line, old)):
                    continue  # nothing is missing here: the engines only measure the line's height differently
                parts = [twin]
        place = None if parts is None else (parts[0], False) if parts else slot(line.bbox, native)
        if place is None:
            lost.append(missing[i].bbox())
            continue
        at, begins = place
        gone.update(parts)
        after = at and (_follows(line, native[at - 1])
                        or not (parts or begins) and (at == len(native) or not _over(line, native[at])))
        near = native[at - 1 if after and parts != [twin] else at]
        insertions.setdefault(at, []).append((begins, replace(line, paragraph=near.paragraph)))
    if not insertions:
        return result
    lines = []
    for i in range(len(native) + 1):
        lines += _in_order(insertions.get(i, ()))
        lines += [] if i in gone else native[i:i + 1]
    return OcrResult(lines, result.line_model_sha256)


def _over(line, below) -> bool:
    """Whether ``below`` stands under ``line`` in its column."""
    over = min(line.bbox[2], below.bbox[2]) - max(line.bbox[0], below.bbox[0])
    return over >= SAME_COLUMN * min(line.bbox[2] - line.bbox[0], below.bbox[2] - below.bbox[0]) and below.bbox[1] > line.bbox[1]


def _follows(line, before) -> bool:
    """Whether ``before`` is the line right above ``line`` in its column."""
    return _over(before, line) and line.bbox[1] - before.bbox[3] < line.bbox[3] - line.bbox[1]


def _beside(a, b) -> bool:
    """Whether two boxes stand in one row, side by side or on each other, not more than ``ROW_GAP`` apart."""
    low, high = min(a[3] - a[1], b[3] - b[1]), max(a[3] - a[1], b[3] - b[1])
    return min(a[3], b[3]) - max(a[1], b[1]) >= .5 * low and max(a[0], b[0]) - min(a[2], b[2]) <= ROW_GAP * high


def _rows_of(boxes, lines=()) -> list[list]:
    """Boxes in groups of one row each. A line of ``lines`` that was read between two boxes keeps them apart."""
    groups = []
    for box in sorted(boxes, key=tuple):
        for group in groups:
            last = max(group, key=lambda b: b[2])
            if _beside(last, box) and not any(_runs_through(last, b) and last[2] <= (b[0] + b[2]) / 2 <= box[0] for b in lines):
                group.append(box)
                break
        else:
            groups.append([box])
    return groups


def joined(boxes, lines=()) -> list[list[float]]:
    """The boxes of unread text with those of one line put together, unless a line of ``lines`` was read between them."""
    return [[f(b[i] for b in group) for i, f in enumerate((min, min, max, max))] for group in _rows_of(boxes, lines)]


def without_fragments(before, result, unread) -> tuple[OcrResult, list]:
    """``result`` without the found lines that are only the smaller part of a line, and their boxes: a few words out of the middle
    of a line tell the reader less than that the line is missing. ``unread`` has the boxes of what was not read of the page. A
    found line that took the place of a part read before it stays."""
    known, kept = {id(line) for line in before.lines}, {id(line) for line in result.lines}
    gone = [line.bbox for line in before.lines if id(line) not in kept]
    new = [line for line in result.lines if id(line) not in known and not any(covered(b, [line.bbox]) or _same_place(b, line.bbox) for b in gone)]
    drop = set()
    for group in _rows_of([line.bbox for line in new] + list(unread)):
        read = [line for line in new if any(line.bbox is box for box in group)]
        width = sum(line.bbox[2] - line.bbox[0] for line in read)
        if sum(box[2] - box[0] for box in group) > 2 * width:
            drop.update(map(id, read))
    if not drop:
        return result, []
    return (OcrResult([line for line in result.lines if id(line) not in drop], result.line_model_sha256),
            [line.bbox for line in new if id(line) in drop])
