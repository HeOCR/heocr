"""The numbers of a list that hang in a column of their own beside its items, read one by one.

Where the numbers stand far enough from the text, a page's recognizer takes the whole column for one line of upright text and
reads it as a few letters and signs. So a narrow, tall line beside other lines is looked at again: each of its rows is read alone.

A wrong number is worse than none. The numbers count only when every row holds one, stands beside a line of text and is read the
same way more than once, and when they go up by one from row to row. Otherwise nothing changes."""

from __future__ import annotations

import re

from heocr.ocr.tesseract import OcrLine, OcrWord

TALL = 2.2  # the column's height to its width, at least
ROWS = 3  # that many numbers; two are enough when every reading is sure
SURE = 80.0
DIGITS = 2
DIGIT_PIXELS = (12, 160)
APART = 6.0  # from the numbers to the text, in heights of a digit, at most
DOT = 0.35  # a full stop is lower than this, in the same heights
SAME = 0.25  # digits differ in height by less
HEIGHTS = (30, 44, 60)  # pixels: each number is read at these
VOTES = 2  # of those readings agree
_LETTER = re.compile(r"[\u05d0-\u05eaA-Za-z]")
_HEBREW = re.compile(r"[\u05d0-\u05ea]")


def _narrow(line: OcrLine) -> bool:
    x0, y0, x1, y1 = line.bbox
    return y1 - y0 >= TALL * max(1.0, x1 - x0) and y1 - y0 >= ROWS * DIGIT_PIXELS[0]


def _rows(gray, line: OcrLine):
    """The column's rows from top to bottom: (box of the digits, how many, whether a full stop follows); [] when one is something else."""
    import numpy as np

    from heocr.ocr.pieces import _components

    pad = max(4, round(0.25 * (line.bbox[2] - line.bbox[0])))
    x0, y0 = max(0, int(line.bbox[0]) - pad), max(0, int(line.bbox[1]) - pad)
    x1, y1 = min(gray.width, int(line.bbox[2]) + pad), min(gray.height, int(line.bbox[3]) + pad)
    if x1 - x0 < 8 or y1 - y0 < 8:
        return [], 0
    pixels = np.asarray(gray.crop((x0, y0, x1, y1)))
    paper, dark = np.percentile(pixels, 90), np.percentile(pixels, 1)
    if paper - dark < 50:
        return [], 0
    parts = [(int(first.min()), int(rows.min()), int(last.max()) + 1, int(rows.max()) + 1)
             for rows, first, last in _components(pixels < (paper + dark) / 2)]
    parts = [part for part in parts if part[3] - part[1] >= 3 or part[2] - part[0] >= 3]
    if not parts:
        return [], 0
    size = max(part[3] - part[1] for part in parts)
    digits = sorted((part for part in parts if part[3] - part[1] > (1 - SAME) * size), key=lambda part: part[1])
    if not DIGIT_PIXELS[0] <= size <= DIGIT_PIXELS[1]:
        return [], 0
    rows: list[list[tuple]] = []
    for part in digits:
        if rows and part[1] < rows[-1][0][3] - size / 2:
            rows[-1].append(part)
        else:
            rows.append([part])
    dots = [0] * len(rows)
    for part in parts:
        if part in digits:
            continue
        low = part[3] - part[1] < DOT * size and part[2] - part[0] < DOT * size
        k = next((k for k, row in enumerate(rows) if low and abs(part[3] - row[0][3]) < DOT * size), None)
        if k is None:
            return [], 0
        dots[k] += 1
    if any(len(row) > DIGITS or dot > 1 for row, dot in zip(rows, dots, strict=True)):
        return [], 0
    return [((x0 + min(p[0] for p in row), y0 + min(p[1] for p in row), x0 + max(p[2] for p in row), y0 + max(p[3] for p in row)), len(row), bool(dot))
            for row, dot in zip(rows, dots, strict=True)], int(paper)


def _crop(gray, box, height: int, paper: int):
    from PIL import Image

    tight = gray.crop(box)
    pad = round(0.8 * height)
    tight = tight.resize((max(1, round(tight.width * height / tight.height)), height), Image.Resampling.BICUBIC)
    out = Image.new("L", (tight.width + 2 * pad, height + 2 * pad), paper)
    out.paste(tight, (pad, pad))
    return out


def _number(readings, digits: int) -> tuple[str, bool]:
    """The number most readings give, and whether all of them are sure of it."""
    plain = [(text.strip(" .,'\u200e\u200f"), confidence) for text, confidence in readings]
    votes = [text for text, _ in plain if text.isascii() and text.isdigit() and len(text) == digits and text[0] != "0"]
    best = max(votes, key=votes.count, default="")
    if votes.count(best) < VOTES:
        return "", False
    return best, all(text == best and confidence >= SURE for text, confidence in plain)


def _beside(box, lines) -> tuple[OcrLine | None, str]:
    """The line of text a number stands next to, and on which side of the text the number is."""
    middle, size = (box[1] + box[3]) / 2, box[3] - box[1]
    found = []
    for line in lines:
        if line.bbox[1] < middle < line.bbox[3] and line.bbox[3] - line.bbox[1] < 3 * size and _LETTER.search(line.text):
            for gap, side in ((box[0] - line.bbox[2], "right"), (line.bbox[0] - box[2], "left")):
                if 0 <= gap <= APART * size:
                    found.append((gap, side, line))
            if line.bbox[0] < box[0] and box[2] < line.bbox[2] and all(word.bbox[2] <= box[0] + 1 or word.bbox[0] >= box[2] - 1 for word in line.words):
                found.append((0, "inside", line))  # after a word that opens the list, as in "The sides: 1. ..."
    gap, side, line = min(found, key=lambda each: each[0], default=(0, "", None))
    return line, side


def _put(line: OcrLine, box, text: str, side: str) -> None:
    """The number as a word of its own, before what it stands before."""
    at = 0
    if side == "inside":
        rtl = sum(bool(_HEBREW.search(word.text)) for word in line.words) * 2 >= len(line.words)
        at = sum(word.bbox[0] >= box[2] - 1 if rtl else word.bbox[2] <= box[0] + 1 for word in line.words)
    sure = max([word.confidence for word in line.words], default=SURE)
    line.words = [*line.words[:at], OcrWord(text, [float(v) for v in box], sure, inserted=True), *line.words[at:]]
    line.text = " ".join(word.text for word in line.words)
    line.confidences = [word.confidence for word in line.words]
    line.bbox = [min(line.bbox[0], box[0]), min(line.bbox[1], box[1]), max(line.bbox[2], box[2]), max(line.bbox[3], box[3])]


def read(gray, lines, numbers, stop=lambda: False) -> int:
    """Put the numbers of hanging columns before the lines they belong to. Changes ``lines``; returns how many numbers were read."""
    from heocr.ocr.lone import read_crops

    count = 0
    for column in [line for line in lines if _narrow(line)]:
        if stop():
            break
        rows, paper = _rows(gray, column)
        if len(rows) < 2:
            continue
        rest = [line for line in lines if line is not column and not _narrow(line)]
        places = [_beside(box, rest) for box, _, _ in rows]
        sides = {at for _, at in places} - {"inside"}
        if any(line is None for line, _ in places) or len(sides) != 1 or len({id(line) for line, _ in places}) < len(places):
            continue
        hebrew = sum(bool(_HEBREW.search(line.text)) for line, _ in places)
        if hebrew * 2 < len(places) if sides == {"right"} else hebrew * 2 >= len(places):
            continue  # numbers stand where their items begin
        readings = read_crops(numbers, [_crop(gray, box, height, paper) for box, _, _ in rows for height in HEIGHTS], psm=7)
        each = [_number(readings[k * len(HEIGHTS):(k + 1) * len(HEIGHTS)], digits) for k, (_, digits, _) in enumerate(rows)]
        if any(not text for text, _ in each) or any(int(b[0]) != int(a[0]) + 1 for a, b in zip(each, each[1:], strict=False)):
            continue
        if len(rows) < ROWS and not all(sure for _, sure in each):
            continue
        for (box, _, dot), (text, _), (line, side) in zip(rows, each, places, strict=True):
            if side == "inside" or not re.match(rf"{text}(?!\d)", line.text.lstrip("\u200e\u200f")):  # or it is read there already
                _put(line, box, text + "." * dot, side)
        lines.remove(column)
        count += len(rows)
    return count


__all__ = ["read"]
