"""Preserve the comma boundaries of a visibly right-to-left numeric list."""

from __future__ import annotations

from collections import Counter
import math
import re

import numpy as np

from heocr import repairs
from heocr.contract import time_up

_WORD = re.compile(r",?([0-9]+),?")
_LIST = re.compile(r"[0-9, \t]+")
_DIGITS = re.compile(r"[0-9]+")
_VALUE = re.compile(r"(?<![0-9])[0-9]{1,3}(?:,[0-9]{3})+(?!,?[0-9])|[0-9]+")  # an amount, "12,345", is one
_LETTER = re.compile(r"[A-Za-z\u00c0-\u024f\u05d0-\u05ea]")


def _placed(word):
    return tuple((math.floor if i < 2 else math.ceil)(v) for i, v in enumerate(word.bbox))


def _comma(gray, box, digits, next_gap):
    """True for a low isolated mark on the left, False for just the digits."""
    pixels = np.asarray(gray.crop(box))
    dark, light = int(pixels.min()), int(pixels.max())
    if light - dark < 80:
        return None
    ink = pixels < (dark + light) / 2
    edges = np.flatnonzero(np.diff(np.r_[False, ink.any(axis=0), False]))
    spans = list(zip(edges[::2], edges[1::2], strict=True))
    if len(spans) not in (digits, digits + 1):
        return None
    runs = []
    for left, right in spans:
        rows = np.flatnonzero(ink[:, left:right].any(axis=1))
        runs.append((rows[0], rows[-1], right - left))
    body = runs[-digits:]
    top, bottom = min(run[0] for run in body), max(run[1] for run in body)
    height = bottom - top + 1
    if height < 8 or any(3 * (end - start + 1) < 2 * height for start, end, _ in body):
        return None
    if len(runs) == digits:
        return False
    start, end, width = runs[0]
    own_gap = spans[1][0] - spans[0][1]
    if next_gap is not None and next_gap <= max(own_gap, height / 3):
        return None  # a close join could be a grouping separator within an amount
    if (end > bottom and start >= top + height / 2 and 2 <= end - start + 1 <= height / 2
            and 1 <= width <= height / 2 and own_gap <= height / 2):
        return True
    return None


def restore(text, words, image):
    """Use the existing digit readings and check every printed separator."""
    count = text.count(",")
    if len(words) < 3 or not _LIST.fullmatch(text) or count not in (len(words) - 1, len(words)):
        return text
    if sum(word.text.count(",") for word in words) != count:
        return text
    placed = []
    for word in words:
        match = _WORD.fullmatch(word.text)
        if not match or word.unconfirmed or word.inserted:
            return text
        box = _placed(word)
        if not (0 <= box[0] < box[2] <= image.width and 0 <= box[1] < box[3] <= image.height):
            return text
        placed.append((box, match[1]))
    placed.sort(reverse=True)
    if any(left[2] >= right[0] or min(left[3], right[3]) <= max(left[1], right[1])
           for (right, _), (left, _) in zip(placed, placed[1:])):
        return text
    digits = [token for _, token in placed]
    if Counter(digits) != Counter(_DIGITS.findall(text)):
        return text
    gray = image if image.mode == "L" else image.convert("L")
    gaps = [right[0] - left[2] for (right, _), (left, _) in zip(placed, placed[1:])]
    separators = [_comma(gray, box, len(token), gap) for (box, token), gap in zip(placed, [*gaps, None], strict=True)]
    if any(mark is not True for mark in separators[:-1]) or separators[-1] is None or sum(separators) != count:
        return text
    fixed = " ".join(token + ("," if comma else "") for token, comma in zip(digits, separators, strict=True))
    return text if " ".join(text.split()) == fixed else fixed


def apply(doc, blocks, sources, image):
    """Repair OCR prose lines before their boxes leave the working frame."""
    for block in blocks:
        if time_up(doc):
            return
        if block.kind != "text" or block.source != "ocr" or (block.ocr or {}).get("engine") != "crnn":
            continue
        changes = Counter()
        for line in block.lines or ():
            source = sources.get(id(line))
            if not source or line._inserted or line.number_boxes:
                continue
            fixed = restore(line.text, source.words, image)
            if fixed != line.text:
                changes[line.text, fixed] += 1
                line.text = fixed
                line._align_words()
        if changes:
            block.text = "\n".join(line.text for line in block.lines)
            block.repairs.extend(repairs.record(repairs.OCR_RTL_NUMBER_COMMAS, changes))


def _latin(letter) -> bool:
    return letter < "\u05d0"


def _right_to_left(blocks) -> set[int]:
    """The lines (by id) whose numbers can run from right to left, by the letters around them: the last letter before the line
    isn't Latin. For a line without letters the next one isn't either, and one of the two is there: nothing else shows its way."""
    pages: dict[int, list] = {}
    for block in blocks:
        if block.kind != "table":
            pages.setdefault(block.page, []).extend((id(line), _LETTER.findall(line.text)) for line in block.lines or ())
    found = set()
    for lines in pages.values():
        after, following = "", []
        for _, letters in reversed(lines):
            following.append(after)
            after = letters[0] if letters else after
        before = ""
        for (line, letters), after in zip(lines, reversed(following)):
            beside = before if letters else before + after
            if (letters or beside) and not any(map(_latin, beside)):
                found.add(line)
            before = letters[-1] if letters else before
    return found


def _rises(before, numbers, after) -> bool:
    """Whether the numbers, lowest first, stand between those of the text before and after them. "122,121" may be an amount or
    two numbers: after them it counts as one, before them as the higher of the two."""
    before, after = _VALUE.findall(before)[-1:], _VALUE.findall(after)[:1]
    return (not before or max(map(int, before[0].split(","))) <= int(numbers[0])) and (not after or int(after[0].replace(",", "")) >= int(numbers[-1]))


def falling_apart(text):
    """The line of a list with the joined numbers apart that can be no single number. The numbers of a Hebrew list run from
    right to left, so "11, 12" that lost its space comes out falling, "12,11". One printed that tight, "11,12", comes out
    rising, and stays. So does "812,811", which can be an amount; five groups or more are none. A list beside Latin words runs
    from left to right, where "87,6" falls for another reason: a line with a Latin letter stays. A line of numbers alone also
    stays if a number then stands before a lower one: a list that falls, or a misread number, leaves its way open."""
    from heocr.ocr.crnn import _JOINED_NUMBERS, may_join_numbers

    if not may_join_numbers(text) or any(map(_latin, _LETTER.findall(text))):
        return text
    comma = " ," if len(re.findall(r"\d\s+,\d", text)) > len(re.findall(r"\d,\s+\d", text)) else ", "
    alone, fixed, end = not _LETTER.search(text), "", 0
    for match in _JOINED_NUMBERS.finditer(text):
        fixed, end = fixed + text[end : match.start()], match.end()
        numbers = match[0].split(",")
        amount = len(numbers) <= 4 and len(numbers[0]) <= 3 and all(len(number) == 3 for number in numbers[1:])
        falling = all(int(a) > int(b) for a, b in zip(numbers, numbers[1:]))
        if amount or not falling:
            fixed += match[0]
            continue
        numbers.reverse()
        if alone and not _rises(fixed, numbers, text[end:]):
            return text
        fixed += comma.join(numbers)
    return fixed + text[end:]


def apply_falling(blocks):
    """``falling_apart`` on the lines that a line model read, each change on record. For the finished blocks: a page can be read
    in more than one way, and only one reading stays."""
    right_to_left = _right_to_left(blocks)
    for block in blocks:
        if block.kind == "table" or block.source != "ocr" or (block.ocr or {}).get("engine") != "crnn":
            continue
        changes = Counter()
        for line in block.lines or ():
            as_read = line._inserted or line.number_boxes or id(line) not in right_to_left
            fixed = line.text if as_read else falling_apart(line.text)
            if fixed != line.text and line.text in block.text:
                changes[line.text, fixed] += 1
                block.text = block.text.replace(line.text, fixed, 1)
                line.text = fixed
                line._align_words()
        if changes:
            block.repairs.extend(repairs.record(repairs.OCR_FALLING_LIST_NUMBERS, changes))
