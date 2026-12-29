"""The numbers of a damaged hidden OCR layer that a new reading of the page lacks, each read again alone on its own place.

Most of them were never printed: such a layer has "555510" where the page says "SESSION". The place itself tells them from
the numbers that the new reading lost.
"""

from __future__ import annotations

import copy
import re
import time
from collections import Counter
from dataclasses import dataclass

from heocr.ocr.lone import HEIGHT, LINE_PSM, SMALLER, WORD_PSM, _bound, _ink, _runs, cut, cut_box, read_crops
from heocr.ocr.tesseract import OcrUnavailable

NUMBER = re.compile(r"\d(?:[\d,.]*\d)?")
FREE = 0.2  # letter heights of white between a number and a letter beside it: with less it is a piece of a word
VOTES = 2  # of the readings of its place give the number ...
SURE = 60.0  # ... one of them at least this surely, and none this surely another number
MOST = 400  # more missing numbers than this on a page are not read again, ...
SECONDS = 20.0  # ... nor do the readings of a page's numbers go on for longer than this


@dataclass
class LayerNumber:
    text: str
    box: list[float]
    limits: tuple[float | None, float | None]  # where the characters beside it end and begin
    bracketed: bool = False  # a bracket touches it, so no white tells where it ends


def plain(text: str) -> str:
    return re.sub(r"\D", "", text)


def numbers_in(text: str) -> Counter:
    return Counter(plain(number) for number in NUMBER.findall(text))


def missing(lines, read: str) -> list[LayerNumber]:
    """The numbers that ``lines`` have more often than ``read``: every place of each where it stands free of letters."""
    layer = Counter()
    for line in lines:
        layer.update(numbers_in(line.text))
    lost, found = layer - numbers_in(read), []
    if not lost:
        return []
    for line in lines:
        atoms = sorted((atom for atom in line.atoms if not atom.is_space), key=lambda atom: atom.x0)
        # a place for each character: a glyph of more than one keeps the match's ends right
        text, places = "", []
        for place, atom in enumerate(atoms):
            if places and atom.x0 - atoms[place - 1].x1 > FREE * atom.height:
                text, places = text + " ", places + [place]
            text, places = text + atom.text, places + [place] * len(atom.text)
        for match in NUMBER.finditer(text):
            # a line of the layer can hold its characters from right to left, figures too: "42" on the page's place of 24
            number = next((way for way in (match[0], match[0][::-1]) if lost.get(plain(way))), None)
            if number is None:
                continue
            first, last = places[match.start()], places[match.end() - 1]
            beside = text[max(0, match.start() - 1):match.start()] + text[match.end():match.end() + 1]
            if any(ch.isalpha() for ch in beside):
                continue
            chars = atoms[first:last + 1]
            found.append(LayerNumber(number, [chars[0].x0, min(a.y0 for a in chars), max(a.x1 for a in chars), max(a.y1 for a in chars)],
                                     (atoms[first - 1].x1 if first else None, atoms[last + 1].x0 if last + 1 < len(atoms) else None),
                                     any(ch in "()[]" for ch in beside)))
    return found


class _Until:
    """``engine`` for ``read_crops``, with each run cut off at ``end`` on the monotonic clock, which stands still while a computer sleeps."""

    def __init__(self, engine, end: float):
        self.engine, self.end = engine, end

    def recognize_batch(self, images, dpi: int, *, psm: int):
        left = self.end - time.monotonic()
        if left <= 0:
            raise OcrUnavailable("no time left to read the layer's numbers again")
        engine = copy.copy(self.engine)
        engine.timeout = min(left, engine.timeout)
        return engine.recognize_batch(images, dpi, psm=psm)


def _equals_sign(image) -> bool:
    """Two short horizontal strokes between digits can look like a single digit to every reader."""
    ink = _ink(image, _bound(image)[0])
    bounds = ink.getbbox()
    if bounds is None:
        return False
    height = bounds[3] - bounds[1]
    groups = _runs(ink.getprojection()[0], 0)
    for left, right in groups[1:-1]:
        width = right - left
        if width < height / 4:
            continue
        part = ink.crop((left, 0, right, ink.height))
        rows = _runs(part.getprojection()[1], 0)
        if len(rows) != 2 or rows[-1][1] - rows[0][0] > 0.7 * height:
            continue
        if all(end - start <= 0.65 * width and sum(part.crop((0, start, width, end)).getprojection()[0]) >= width * 0.7
               for start, end in rows):
            return True
    return False


def _vote(text: str) -> str:
    """Keep a symbol outside a number distinct from one separating two numbers."""
    values = NUMBER.findall(text)
    if not values or any(ch.isalpha() for ch in text):
        return ""
    return plain(values[0]) if len(values) == 1 else "multiple"


def confirmed(numbers: list[LayerNumber], gray, scale: float, engine, other=None, *, remaining=None) -> list[LayerNumber] | None:
    """Those whose own place on the page gives the same digits: in ``VOTES`` of the readings, by ``engine`` in two sizes and by ``other``.
    None when that is not known: there are more than ``MOST``, a reading failed, or ``SECONDS`` were over."""
    if len(numbers) > MOST:
        return None
    end = time.monotonic() + (SECONDS if remaining is None else min(SECONDS, remaining))
    placed = []
    for number in numbers:
        if time.monotonic() >= end:
            return None
        box, limits = [value * scale for value in number.box], [None if limit is None else limit * scale for limit in number.limits]
        if box[0] < 0 or box[1] < 0 or box[2] > gray.width or box[3] > gray.height or box[2] <= box[0] or box[3] <= box[1]:
            continue
        image = cut_box(gray, box) if number.bracketed else cut(gray, box, limits)
        if image is not None and not _equals_sign(image):
            placed.append((number, image))
    images = [image for _, image in placed]
    try:
        readings = [read_crops(_Until(engine, end), images, HEIGHT, WORD_PSM), read_crops(_Until(engine, end), images, SMALLER, LINE_PSM)]
        if other is not None:
            readings.append(read_crops(_Until(other, end), images, HEIGHT, WORD_PSM))
    except (OcrUnavailable, OSError, ValueError):
        return None
    out = []
    for (number, _), *each in zip(placed, *readings, strict=True):
        figures = [(digits, confidence) for text, confidence in each if (digits := _vote(text))]
        same = [confidence for digits, confidence in figures if digits == plain(number.text)]
        if len(same) >= VOTES and max(same) >= SURE and not any(digits != plain(number.text) and confidence >= SURE for digits, confidence in figures):
            out.append(number)
    return out


def lost(numbers: list[LayerNumber], read: str, lines=()) -> list[LayerNumber]:
    """Those of ``numbers``, all ``confirmed``, that ``read`` lacks: a number printed twice must be in it twice. Of two places of
    one number, that without any of ``lines``, the boxes of what was read, comes first."""
    left, out = Counter(plain(number.text) for number in numbers) - numbers_in(read), []

    def is_read(number) -> bool:
        x, y = (number.box[0] + number.box[2]) / 2, (number.box[1] + number.box[3]) / 2
        return any(box[0] <= x <= box[2] and box[1] <= y <= box[3] for box in lines)

    for number in sorted(numbers, key=is_read):
        if left[plain(number.text)] > 0:
            left[plain(number.text)] -= 1
            out.append(number)
    return out
