"""Put the words of a Hebrew line back in reading order when Tesseract read the line left to right.

Tesseract gives a paragraph one direction by counting its words, and a tie goes left to right
(tesseract-ocr/tesseract#4680). A short line that is its own paragraph (a heading, a table cell, a line read alone) with as
many English words as Hebrew ones therefore comes out English first. The word boxes tell the order: the line is read right to
left, and each run of Latin words, with the numbers and marks between them, left to right.

The rule follows ``tessorder`` of ocrmypdf-hebrew (RivoksLab, Apache License 2.0, commit 955ebbe1), with narrower conditions.
A line is changed only when all of these hold:

- the page is Hebrew: at least ``PAGE_HEBREW`` of its letters (for a crop read alone, the page's answer when there is one);
- it has a Latin word and a word of two or more Hebrew letters: a line of Hebrew, numbers and marks is never touched;
- it lies flat: on a page on its side the words run down the page and say nothing about their order here;
- Tesseract read it left to right. In a line it read right to left, the order is already right, citations included;
- it is not an English sentence that quotes a Hebrew word;
- it is not a formula in which OCR saw a few Hebrew letters: a maths sign, and no Hebrew word of more than three letters.

A number at the edge of a Latin run stays on the Hebrew side. "Windows 11" and "50 USD" look the same on the page, so no rule on
boxes can have both; this one keeps the amounts and item numbers of forms apart from the Latin text beside them.
"""

from __future__ import annotations

import re

PAGE_HEBREW = 0.25  # of the letters
PAGE_LINES = 5  # a page read of at least this many lines decides for the crops read after it
ENGLISH_LINE = 3  # times more Latin than Hebrew letters, with a Latin word at both ends: an English line

_HEBREW = re.compile("[א-ת]")
_LATIN = re.compile("[A-Za-z]")
_MATHS = re.compile(r"[=<>|≡±×]|(?<![A-Za-z+])\+")  # not the pluses of "C++"
FORMULA_WORD = 3  # Hebrew letters: a line with a maths sign and no longer Hebrew word is a formula


def _kind(text: str) -> str:
    return "H" if _HEBREW.search(text) else "L" if _LATIN.search(text) else "N"


def is_hebrew(lines) -> bool:
    """Whether at least ``PAGE_HEBREW`` of the Hebrew and Latin letters are Hebrew."""
    text = "".join(line.text for line in lines)
    hebrew, latin = len(_HEBREW.findall(text)), len(_LATIN.findall(text))
    return hebrew > 0 and hebrew >= PAGE_HEBREW * (hebrew + latin)


def reading_order(words) -> list[int] | None:
    """Indices of ``words`` (in Tesseract's order) in reading order, or None when the line is left as it is."""
    kinds = [_kind(word.text) for word in words]
    if "L" not in kinds or not any(len(_HEBREW.findall(word.text)) > 1 for word in words):
        return None
    if any(_MATHS.search(word.text) for word in words) and all(len(_HEBREW.findall(word.text)) <= FORMULA_WORD for word in words):
        return None
    if max(w.bbox[2] for w in words) - min(w.bbox[0] for w in words) <= max(w.bbox[3] for w in words) - min(w.bbox[1] for w in words):
        return None
    visual = sorted(range(len(words)), key=lambda i: (words[i].bbox[0] + words[i].bbox[2], i), reverse=True)  # right to left
    first = visual.index(0)
    if first == 0 or not any(kinds[i] == "H" for i in visual[:first + 1]):
        return None  # Tesseract starts at the right, or with a Latin run that does
    if kinds[visual[0]] == kinds[visual[-1]] == "L":
        text = "".join(word.text for word in words)
        if len(_LATIN.findall(text)) >= ENGLISH_LINE * len(_HEBREW.findall(text)):
            return None
    out, start = [], 0
    while start < len(visual):
        if kinds[visual[start]] != "L":
            out.append(visual[start])
            start += 1
            continue
        stop = last = start
        while stop < len(visual) and kinds[visual[stop]] != "H":
            if kinds[visual[stop]] == "L":
                last = stop
            stop += 1
        out += visual[start:last + 1][::-1]
        start = last + 1
    return None if out == list(range(len(words))) else out


def restore(lines) -> int:
    """Reorder the words of each line that needs it, in place. Return how many lines changed."""
    changed = 0
    for line in lines:
        words = line.words
        if len(words) < 2 or len(line.confidences) != len(words) or line.text != " ".join(word.text for word in words):
            continue
        order = reading_order(words)
        if order is not None:
            words[:] = [words[i] for i in order]
            line.confidences[:] = [line.confidences[i] for i in order]
            line.text = " ".join(word.text for word in words)
            line.word_order_restored = True
            changed += 1
    return changed
