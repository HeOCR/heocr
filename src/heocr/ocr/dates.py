"""Put a date that Tesseract cut in two back together.

Tesseract can see a space after the mark of a printed "22/01/2026" and give two words, "22/01/" and "2026". In a Hebrew line the
words go from right to left, so the year comes first, and the mark at the end of the other word jumps to its front: "2026 /22/01".
Each word reads well, so nothing else shows that the date is wrong.

Neighbouring words are joined only when all of these hold; a telephone number, a range or two figures side by side stay as they are:

- they are digits and date marks, and nothing else;
- a mark hangs loose at an end of one of them, as it does where a date was cut;
- they stand next to each other on the page, closer than words do;
- read from left to right they make one full date: day, month, the same mark twice and the year, of four digits, or of two after
  slashes (with points or dashes it could as well be a section number beside a figure, or a telephone number).
"""

from __future__ import annotations

import re
from itertools import product

NEAR = 0.35  # of the words' height: a cut date's parts are at most this far apart
MOST = 4  # words a date can fall into, at most: day, month, year and a loose mark

_PART = re.compile(r"[\d./-]+")
_DATE = re.compile(r"(?:0?[1-9]|[12]\d|3[01])(?:([./-])(?:0?[1-9]|1[0-2])\1(?:1[89]|20)\d\d|/(?:0?[1-9]|1[0-2])/\d\d)")


def _ways(text: str) -> list[str]:
    """The word as it is, and with the mark at one end moved to the other: a right-to-left line shows it on the wrong side."""
    out = [text]
    if len(text) > 1 and text[0] in "./-":
        out.append(text[1:] + text[0])
    if len(text) > 1 and text[-1] in "./-":
        out.append(text[-1] + text[:-1])
    return out


def _date(words) -> str | None:
    """The one date that neighbouring words make, or None."""
    if not any(word.text[0] in "./-" or word.text[-1] in "./-" for word in words):
        return None
    ordered = sorted(words, key=lambda word: word.bbox[0])
    height = sorted(word.bbox[3] - word.bbox[1] for word in words)[len(words) // 2]
    if any(b.bbox[0] - a.bbox[2] > NEAR * height or b.bbox[0] < (a.bbox[0] + a.bbox[2]) / 2 for a, b in zip(ordered, ordered[1:])):
        return None
    found = {text for way in product(*(_ways(word.text) for word in ordered)) if _DATE.fullmatch(text := "".join(way))}
    return found.pop() if len(found) == 1 else None


def join(lines) -> int:
    """Join the parts of cut dates, in place. Return how many dates were joined."""
    from heocr.ocr.tesseract import OcrWord

    joined = 0
    for line in lines:
        words = line.words
        if len(words) < 2 or len(line.confidences) != len(words) or line.text != " ".join(word.text for word in words):
            continue
        start = 0
        while start < len(words) - 1:
            for count in range(min(MOST, len(words) - start), 1, -1):
                parts = words[start:start + count]
                date = _date(parts) if all(_PART.fullmatch(word.text) for word in parts) else None
                if date is None:
                    continue
                x0, y0, x1, y1 = zip(*(word.bbox for word in parts))
                sure = min(line.confidences[start:start + count])
                words[start:start + count] = [OcrWord(date, [min(x0), min(y0), max(x1), max(y1)], min(word.confidence for word in parts))]
                line.confidences[start:start + count] = [sure]
                joined += 1
                break
            start += 1
        line.text = " ".join(word.text for word in words)
    return joined
