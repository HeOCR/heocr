"""Raised footnote numbers on a scan, read by themselves.

A page's recognizer reads the small raised number after a word as a question mark, an asterisk or a quotation mark, or passes
over it. Cut out alone, the same number is read well. So small ink that stands above the letters beside it is looked for in
each line, read alone, and put where it is printed: joined to the word it follows ("בחוק9,"), as the text of a PDF has it, or
as a word of its own where it opens a note.

A number that is not on the page is worse than one left out. Ink counts only when it stands clearly above its neighbours'
feet and heads, when its readings agree on as many digits as it has parts, and when the word beside it, read again with the
mark painted over, has the letters it had before. Those letters are never changed."""

from __future__ import annotations

import re
from dataclasses import dataclass

from heocr.ocr.tesseract import RENDER_DPI, OcrLine, OcrWord

# In heights of the letters beside the mark, unless said otherwise.
ABOVE = 0.1  # its head is this much higher than theirs, at least ...
RAISED = (0.25, 1.0)  # ... and its foot this much
HIGH = (0.48, 0.95)  # its own height: an apostrophe is lower, a digit of the line higher ...
LOW = 0.55  # ... and below this it may be quotation marks, read as 11 or 59, so its readings must be sure
APART = 0.5  # between the digits of one number, at most
LEVEL = 0.3  # and their heads and feet are this near each other
FREE = 0.15  # white on one side of it, at least
REACH = 5.0  # how far the letters it is measured against may stand
BESIDE = 5  # that many of them
JOINED = 0.45  # it belongs to the word before it when it is this near
AWAY = 3.5  # and to no word when it is further than this from all
DIGITS = 3
LETTER_PIXELS = (12, 160)
HEIGHTS = (30, 44, 60)  # pixels: the mark is read at each
VOTES = 2  # of those readings agree ...
LIKELY = 50.0  # ... the surest of them this sure
SURE = 80.0  # and every one of them, where the ink may be something else
EDGE = 1.5  # looked at beyond that, so that no number is cut
_LETTER = re.compile(r"[\u05d0-\u05eaA-Za-z]")
_HEBREW = re.compile(r"[\u05d0-\u05ea]")
_END = re.compile(r"[.,:;!?)\]\"'\u05f3\u05f4\u200e\u200f\u201c\u201d\u2019]+\Z")

# What a page's recognizer makes of a mark after a stop: strokes and small signs, with a yod or two. ("ההלכה.יי'")
_MISREAD = re.compile(r"(.*?[.,:;!?)][\"\u05f4\u201d]?)[\u05d5\u05d9'\"*?!^\u00b0\u05f3\u05f4\u2018-\u201d\d]{1,5}[\u200e\u200f]*\Z", re.DOTALL)
_TAIL = re.compile(r"[\u05d5\u05d9]{0,2}['\"*?^\u00b0\u05f3\u05f4]+[\u200e\u200f]*\Z")
_POINTS = re.compile(r"[\u0591-\u05bd\u05bf\u05c1\u05c2\u05c7]")
_STOP = re.compile(r"[.,:;)][\u200e\u200f]*\Z")


@dataclass
class Mark:
    box: tuple[int, int, int, int]  # pixels of the page
    digits: int
    size: float  # height of the letters beside it
    left: float  # white beside it, in those heights
    right: float
    paper: int
    text: str = ""


def _letters(text: str) -> str:
    return "".join(_LETTER.findall(text))


def _numbers(text: str) -> str:
    return "".join(ch for ch in text if ch.isdecimal())


def find(gray, line: OcrLine) -> list[Mark]:
    """The ink of ``line`` that stands like a raised number."""
    import numpy as np

    from heocr.ocr.pieces import _components

    known = [word for word in line.words if len(_LETTER.findall(word.text)) >= 2]
    if not known:
        return []
    top, foot = (float(np.median([word.bbox[k] for word in known])) for k in (1, 3))
    high = foot - top
    if not LETTER_PIXELS[0] <= high <= LETTER_PIXELS[1]:
        return []
    x0 = max(0, int(min(word.bbox[0] for word in line.words) - (AWAY + EDGE) * high))
    x1 = min(gray.width, int(max(word.bbox[2] for word in line.words) + (AWAY + EDGE) * high))
    y0, y1 = max(0, int(top - 0.6 * high)), min(gray.height, int(foot + 0.35 * high))
    if x1 - x0 < 8 or y1 - y0 < 8:
        return []
    pixels = np.asarray(gray.crop((x0, y0, x1, y1)))
    paper, dark = np.percentile(pixels, 90), np.percentile(pixels, 2)
    if paper - dark < 50:
        return []
    parts = [(int(first.min()), int(rows.min()), int(last.max()) + 1, int(rows.max()) + 1)
             for rows, first, last in _components(pixels < (paper + dark) / 2)]
    parts = [part for part in parts if part[3] - part[1] >= 3]
    signs = [part for part in parts if 0.4 * high < part[3] - part[1] < 1.25 * high]
    if len(signs) < 4:
        return []
    size = float(np.median([part[3] - part[1] for part in signs]))
    groups: list[list[tuple]] = []
    for part in sorted(part for part in parts if 0.3 * size <= part[3] - part[1] <= size and 0.06 * size <= part[2] - part[0] <= 0.75 * size):
        last = groups[-1][-1] if groups else None
        if last and part[0] - last[2] < APART * size and abs(part[1] - last[1]) < LEVEL * size and abs(part[3] - last[3]) < LEVEL * size:
            groups[-1].append(part)
        else:
            groups.append([part])
    out = []
    for group in groups:
        a, b, c, d = min(p[0] for p in group), min(p[1] for p in group), max(p[2] for p in group), max(p[3] for p in group)
        if len(group) > DIGITS or b == 0 and y0 > 0:
            continue
        away = lambda part: max(a - part[2], part[0] - c)
        near = sorted((part for part in signs if part not in group and away(part) >= 0), key=away)[:BESIDE]
        near = [part for part in near if away(part) < REACH * size]
        if len(near) < 2:
            continue
        head, base = (float(np.median([part[k] for part in near])) for k in (1, 3))
        letter = base - head
        if (letter < 8 or head - b < ABOVE * letter or not RAISED[0] * letter <= base - d <= RAISED[1] * letter
                or not HIGH[0] * letter <= d - b <= HIGH[1] * letter):
            continue
        if a < APART * size and x0 > 0 or c > x1 - x0 - APART * size and x1 < gray.width:
            continue  # its other digits may lie further out
        rest = [part for part in parts if part not in group and part[3] > head + 0.1 * letter and part[1] < base + 0.1 * letter]
        lean = 0.15 * (c - a)  # the dot of a slanted question mark does not stand straight under it
        if any(part[1] >= d - 1 and a - lean <= (part[0] + part[2]) / 2 <= c + lean for part in rest):
            continue
        if any(part[0] < c - 1 and part[2] > a + 1 for part in rest):
            continue
        if any(away(part) < APART * size and part[3] - part[1] > 0.4 * letter and base - part[3] > 0.2 * letter and part[3] > b
               for part in parts if part not in group):
            continue  # a part of a longer number
        left = min((a - part[2] for part in rest if part[2] <= a + 1), default=99 * letter) / letter
        right = min((part[0] - c for part in rest if part[0] >= c - 1), default=99 * letter) / letter
        if max(left, right) <= FREE or min(left, right) > AWAY:
            continue
        out.append(Mark((x0 + a, y0 + b, x0 + c, y0 + d), len(group), letter, left, right, int(paper)))
    return out


def _crop(gray, mark: Mark, height: int):
    from PIL import Image

    tight = gray.crop(mark.box)
    factor, pad = height / tight.height, round(0.8 * height)
    tight = tight.resize((max(1, round(tight.width * factor)), height), Image.Resampling.BICUBIC)
    out = Image.new("L", (tight.width + 2 * pad, height + 2 * pad), mark.paper)
    out.paste(tight, (pad, pad))
    return out


def _agreed(mark: Mark, readings) -> str:
    """The number most readings of a mark give, "" when they do not agree on one with its number of digits."""
    votes: dict[str, list[float]] = {}
    for text, confidence in readings:
        plain = text.strip(" .,'\u2019:*\u200e\u200f")
        if plain.isascii() and plain.isdigit():
            votes.setdefault(plain, []).append(confidence)
    if not votes:
        return ""
    text, sure = max(votes.items(), key=lambda vote: (len(vote[1]), max(vote[1])))
    if len(sure) < VOTES or max(sure) < LIKELY or text[0] == "0":
        return ""
    if len(text) != mark.digits and not (len(text) < mark.digits and len(sure) == len(readings) and min(sure) >= SURE):
        return ""  # a digit in two pieces is let through only when every reading is sure
    if (text == "1" or mark.box[3] - mark.box[1] < LOW * mark.size) and min(sure) < SURE:
        return ""
    return text


def _without(gray, box, mark: Mark):
    """The word at ``box`` with the mark painted over."""
    from PIL import Image

    pad = round(0.25 * mark.size)
    x0, y0, x1, y1 = (round(v) for v in box)
    x0, y0, x1, y1 = max(0, x0), max(0, y0), min(gray.width, x1), min(gray.height, y1)
    if x1 - x0 < 4 or y1 - y0 < 4:
        return None
    out = Image.new("L", (x1 - x0 + 2 * pad, y1 - y0 + 2 * pad), mark.paper)
    out.paste(gray.crop((x0, y0, x1, y1)), (pad, pad))
    a, b, c, d = mark.box
    out.paste(mark.paper, (max(0, a - x0 + pad - 2), max(0, b - y0 + pad - 2), max(0, c - x0 + pad + 2), max(0, d - y0 + pad + 2)))
    return out


def _over(word: OcrWord, mark: Mark) -> bool:
    return min(word.bbox[2], mark.box[2]) - max(word.bbox[0], mark.box[0]) > 0.3 * (mark.box[2] - mark.box[0])


def _wider(word: OcrWord, mark: Mark) -> bool:
    """Whether the word has room for a sign beside the mark: a year with the mark after it is not the mark alone."""
    return max(mark.box[0] - word.bbox[0], word.bbox[2] - mark.box[2]) > 0.6 * mark.size


def _place(line: OcrLine, mark: Mark):
    """The word the mark follows or opens, and on which side of it the mark stands: ("left" or "right")."""
    middle = (mark.box[0] + mark.box[2]) / 2
    holds = [word for word in line.words if _over(word, mark) and (_LETTER.search(word.text) or _wider(word, mark))]
    if len(holds) == 1:
        return holds[0], "left" if (holds[0].bbox[0] + holds[0].bbox[2]) / 2 > middle else "right"
    words = [word for word in line.words if _LETTER.search(word.text) or not _over(word, mark)]
    if not words:
        return None, ""
    before = [word for word in words if (word.bbox[0] + word.bbox[2]) / 2 > middle]
    after = [word for word in words if (word.bbox[0] + word.bbox[2]) / 2 <= middle]
    right = min(before, key=lambda word: word.bbox[0], default=None)
    left = max(after, key=lambda word: word.bbox[2], default=None)
    if right is not None and (left is None or mark.right <= mark.left):
        return right, "left"
    return left, "right"


def _joined(word: OcrWord, text: str, number: str, tail: bool) -> str:
    """``text`` with the number at its end, before the sign that is printed after it (``tail``)."""
    end = _END.search(text)
    if tail and end:
        signs = end.group().rstrip("\u200e\u200f")
        cut = end.start() + len(signs) - 1
        return text[:cut] + number + text[cut:]
    return text + number


def _reread(word: OcrWord, text: str, at_end: bool) -> str | None:
    """The word as it is without the mark, never with other letters; None when it is not known. ``text`` is its new reading with the
    mark painted over. ``at_end``: the mark stands after the word."""
    if not _POINTS.search(word.text):
        text = _POINTS.sub("", text)
    was, now = _numbers(word.text), _numbers(text)
    if not _LETTER.search(word.text):  # a number of the line, or signs, with the mark read into it
        plain = re.fullmatch(r"[\d.,:/()\[\]\"'\u05f4%\u2013\u05be-]+", text.strip())
        if not plain or not now or len(was) - len(now) > DIGITS or not (was.startswith(now) or was.endswith(now)):
            return None
        return re.sub(r"\A([.,:;]+)(.+)\Z", r"\2\1", text.strip()) if at_end else text.strip()  # its stop is printed on the left
    letters, left = _letters(word.text), _letters(text)
    if len(left) < len(letters) and letters.startswith(left) and _LETTER.match(re.sub(r"[.,:;)\u200e\u200f]+\Z", "", word.text)[-1:]):
        if not _TAIL.search(word.text) and not _MISREAD.match(word.text):
            return None  # the ink was a letter
    if (_letters(text) == _letters(word.text) and len(text.split()) == 1 and len(was) - len(now) <= DIGITS
            and (was.startswith(now) or was.endswith(now))):
        return text.strip()
    if not at_end:
        return None
    if text and (rest := _TAIL.search(word.text)) and word.text[:rest.start()] == text.strip():
        return text.strip()
    if misread := _MISREAD.match(word.text):
        return misread.group(1)
    stop = _STOP.search(word.text)
    return word.text if stop and word.text[:stop.start()][-1:] not in ("*", "?", "!", "^") else None


def read(gray, lines, numbers, engine, stop=lambda: False) -> int:
    """Put the raised numbers of ``lines`` in their words. Changes the lines; returns how many numbers were read."""
    from heocr.ocr.lone import read_crops

    found: list[tuple[OcrLine, Mark]] = []
    for line in lines:
        if stop():
            return 0
        found += [(line, mark) for mark in find(gray, line)]
    seen, single = set(), []
    for line, mark in found:  # two lines' boxes can hold the same ink
        key = tuple(round(v / 6) for v in mark.box)
        if key not in seen:
            seen.add(key)
            single.append((line, mark))
    if not single:
        return 0
    crops = [_crop(gray, mark, height) for _, mark in single for height in HEIGHTS]
    readings = read_crops(numbers, crops, psm=7)
    marks = []
    for k, (line, mark) in enumerate(single):
        mark.text = _agreed(mark, readings[k * len(HEIGHTS):(k + 1) * len(HEIGHTS)])
        if mark.text:
            marks.append((line, mark, *_place(line, mark)))
    marks = [(line, mark, word, side) for line, mark, word, side in marks if word is not None]
    words = [(k, image) for k, (_, mark, word, _) in enumerate(marks) if (image := _without(gray, word.bbox, mark)) is not None]
    again = dict(zip((k for k, _ in words), read_crops(engine, [image for _, image in words], psm=7), strict=True)) if words else {}
    return sum(_put(line, mark, word, side, again.get(k, ("", 0.0))[0]) for k, (line, mark, word, side) in enumerate(marks))


def _put(line: OcrLine, mark: Mark, word: OcrWord, side: str, text: str) -> bool:
    if not any(word is other for other in line.words):
        return False  # another mark of the line changed it
    hebrew = bool(_HEBREW.search(word.text)) or not _LETTER.search(word.text)
    follows = side == ("left" if hebrew else "right")
    gap, beyond = (mark.right, mark.left) if side == "left" else (mark.left, mark.right)
    alone = [other for other in line.words if other is not word and _over(other, mark)]
    if len(alone) > 1 or any(_LETTER.search(other.text) for other in alone):
        return False
    if _over(word, mark) and not hebrew and "?" in word.text:
        return False  # the question mark itself, in a slanted letter
    if min(mark.box[0] - word.bbox[0], word.bbox[2] - mark.box[2]) > 0.6 * mark.size:
        return False  # in the middle of a word: a formula
    if alone and _numbers(alone[0].text) == mark.text:
        return False  # read already
    if alone and re.fullmatch(r"\d+", alone[0].text) and len(alone[0].text) > len(mark.text) and (
            alone[0].text.startswith(mark.text) or alone[0].text.endswith(mark.text)):
        return False  # the page read more of its digits
    own = None if alone and not _over(word, mark) else _reread(word, text, follows)
    if own is None:
        if _over(word, mark):
            return False  # the mark may be one of the signs read in the word, and which is not known
        own = word.text
    if follows and gap <= JOINED and _LETTER.search(own) and not own.rstrip("\u200e\u200f")[-1:].isdecimal():
        tail = beyond <= FREE + 0.1 and bool(_END.search(own))
        new = _joined(word, own, mark.text, tail)
        if new == word.text or not alone and _numbers(own) != _numbers(word.text) and _numbers(word.text).endswith(mark.text):
            return False
        word.text, word.inserted = new, True
        line.words = [other for other in line.words if not any(other is gone for gone in alone)]
    else:
        if not alone and _LETTER.search(word.text) and _numbers(word.text) != _numbers(own) and mark.text in (_numbers(word.text)[:len(mark.text)], _numbers(word.text)[-len(mark.text):]):
            return False  # read already, inside the word
        word.text = own
        new = OcrWord(mark.text, [float(v) for v in mark.box], max(LIKELY, word.confidence), inserted=True)
        if alone:
            line.words = [new if other is alone[0] else other for other in line.words]
        else:
            rtl = sum(len(_HEBREW.findall(other.text)) for other in line.words) * 2 >= sum(len(_letters(other.text)) for other in line.words)
            at = next(k for k, other in enumerate(line.words) if other is word) + (side == ("left" if rtl else "right"))
            line.words = [*line.words[:at], new, *line.words[at:]]
    line.text = " ".join(other.text for other in line.words)
    line.confidences = [other.confidence for other in line.words]
    return True


__all__ = ["Mark", "RENDER_DPI", "find", "read"]
