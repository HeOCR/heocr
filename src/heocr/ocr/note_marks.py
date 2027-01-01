"""Raised footnote numbers on a scan, read by themselves.

A page's recognizer reads the small raised number after a word as a question mark, an asterisk or a quotation mark, or passes
over it. Cut out alone, the same number is read well. So small ink that stands above the letters beside it is looked for in
each line, read alone, and put where it is printed: joined to the word it follows ("בחוק9,"), as the text of a PDF has it, or
as a word of its own where it opens a note.

A number that is not on the page is worse than one left out. Ink counts only when it stands clearly above its neighbours'
feet and heads, when its readings agree on as many digits as it has parts, and when the word beside it, read again with the
mark painted over, has the letters it had before. Another line must support the reading as a note number."""

from __future__ import annotations

import re
from bisect import bisect_left
from collections import defaultdict
from copy import deepcopy
from dataclasses import dataclass
from difflib import SequenceMatcher
from math import ceil
from statistics import median
from typing import NamedTuple
from unicodedata import combining

from heocr.ocr.tesseract import RENDER_DPI, OcrLine, OcrWord

# In heights of the letters beside the mark, unless said otherwise.
ABOVE = 0.1  # its head is this much higher than theirs, at least ...
RAISED = (0.25, 1.0)  # ... and its foot this much
LIFTED = (1.0, 1.3)  # some presses set it wholly above the letters
OVER = (0.6, 1.1)  # how far above the letters is looked, for the first and for the second
HIGH = (0.48, 0.95)  # its own height: an apostrophe is lower, a digit of the line higher ...
LOW = 0.55  # ... and below this it may be quotation marks, read as 11 or 59, so its readings must be sure
APART = 0.5  # between the digits of one number, at most
LEVEL = 0.3  # and their heads and feet are this near each other
FREE = 0.15  # white on one side of it, at least
REACH = 5.0  # how far the letters it is measured against may stand
BESIDE = 5  # that many of them
JOINED = 0.45  # it belongs to the word before it when it is this near
AWAY = 3.5  # and to no word when it is further than this from all
WORD_GAP = 1.5  # distance to text of its own line, excluding stray punctuation in the gutter
DIGITS = 3
SLIP = 3  # a letter this near the number is the same in both readings of a line
LETTER_PIXELS = (12, 160)
HEIGHTS = (30, 44, 60)  # pixels: the mark is read at each
VOTES = 2  # of those readings agree ...
LIKELY = 50.0  # ... the surest of them this sure
THIN = 0.46  # width to height: of all digits only a 1 is thinner than this
SURE = 80.0  # and every one of them, where the ink may be something else or a reading differs
EDGE = 1.5  # looked at beyond that, so that no number is cut
INK = (0.5, 0.22)  # how dark, from paper to the line's blackest: the thin strokes of a small digit are grey, and it falls in pieces at the first
CLOSE = 0.9  # a bracket after the number is this near
BOWED = 0.04  # ... and its middle stands out this much of its height: the letters vav and nun are straight
TIGHT = 0.3  # a number with a bracket stands apart from the word before it, or this near and joined to it
CERTAIN = 78.0  # the surest reading of a number that has a bracket: a yod before a bracket is read as a 5, less surely
_STROKES = ("i", "I", "l", "|", "]", "}", "!")  # what a 1 with a bracket beside it is read as
_LETTER = re.compile(r"[\u05d0-\u05eaA-Za-z]")
_HEBREW = re.compile(r"[\u05d0-\u05ea]")
_END = re.compile(r"[.,:;!?)\]\"'\u05f3\u05f4\u200e\u200f\u201c\u201d\u2019]+\Z")

# What a page's recognizer makes of a mark after a stop: strokes and small signs, with a yod or two. ("ההלכה.יי'")
_MISREAD = re.compile(r"(.*?[.,:;!?)][\"\u05f4\u201d]?)[\u05d5\u05d9'\"*?!^\u00b0\u05f3\u05f4\u2018-\u201d\d]{1,5}[\u200e\u200f]*\Z", re.DOTALL)
_TAIL = re.compile(r"[\u05d5\u05d9]{0,2}['\"*?^\u00b0\u05f3\u05f4]+[\u200e\u200f]*\Z")
_POINTS = re.compile(r"[\u0591-\u05bd\u05bf\u05c1\u05c2\u05c7]")
# ... of one with the stop after it, where the two are a word of their own: ('".')
_ALONE = re.compile(r"[\u05d5\u05d9'\"*?!^\u00b0\u05f3\u05f4\u2018-\u201d\d]{1,4}([.,:;])[\u200e\u200f]*")

# ... and of one with its closing bracket: the bracket, with signs or a yod in the number's place. ("*)", "י')", "'')." )
_OWN = re.compile(r"[\u05d5\u05d9'\"*?!^\u00b0\u05f3\u05f4\u2018-\u201d\d)]*\Z")
_SIGNS = re.compile(r"['\"*?!^\u00b0\u05f3\u05f4\u2018-\u201d]+\Z")
_CLOSED = re.compile(r"(.*?)\)?([.,:;]*)[\u200e\u200f]*\Z", re.DOTALL)
# A number as it was put in; what another reading made of it, before its bracket; and a closing quotation mark.
_PUT = re.compile(r"(\D*)\d+(\)?)(.*)", re.DOTALL)
_MADE = re.compile(r"(?:\A[\u05d5\u05d9]{0,2})?['\"*?!^\u00b0\u05f3\u05f4\u2018-\u201d\d]*\Z")
_SEEN = re.compile(r"\A[\u05d5\u05d9]{0,2}['\"*?!^\u00b0\u05f3\u05f4\u2018-\u201d]+|(?<= )['\"*^\u00b0\u05f3\u05f4]+(?= |\Z)")
_SEEN_CLOSED = re.compile(r"\A[\u05d5\u05d9]{0,2}['\"*^\u00b0\u05f3\u05f4\u2018-\u201d]+|(?<= )['\"*^\u00b0\u05f3\u05f4]+(?= |\Z)")  # "?" is one
_QUOTE = re.compile(r"[\"\u05f4\u201c\u201d]")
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
    bracket: tuple[int, int, int, int] | None = None  # the closing bracket printed after it, as high as the letters
    quoted: bool = False  # quotation marks stand between the word and it
    soft: bool = False  # found at the softer bound
    put: tuple[OcrWord, int, int] | None = None  # the word it was put in, and where in its text
    sure: bool = False  # every reading gave this number, and surely
    opening: bool = False  # at the margin in the original image
    rejoined: bool = False
    beside_four: bool = False


def _letters(text: str) -> str:
    return "".join(_LETTER.findall(text))


def _hebrew(line: OcrLine) -> bool:
    """Whether the line runs from right to left: at least half of its letters are Hebrew."""
    return sum(len(_HEBREW.findall(word.text)) for word in line.words) * 2 >= sum(len(_letters(word.text)) for word in line.words)


def _numbers(text: str) -> str:
    return "".join(ch for ch in text if ch.isdecimal())


def _bracket(rows, first, last) -> bool:
    """Whether the ink is a closing bracket of a line that runs from right to left: thin, with its middle to the left of both ends."""
    high, wide = int(rows.max()) - int(rows.min()) + 1, int(last.max()) - int(first.min()) + 1
    if wide > 0.5 * high:
        return False
    middle, third = (first + last) / 2, (rows - rows.min()) * 3 // high
    ends = [middle[third == k] for k in (0, 1, 2)]
    return all(len(part) for part in ends) and min(ends[0].mean(), ends[2].mean()) - ends[1].mean() > BOWED * high


def _ink_parts(mask):
    """Boxes of 8-connected ink in first-pixel order. Keep the runs for checking a possible bracket later."""
    import numpy as np

    # An exclusive right end touches a left end at the same column on the next row, diagonally.
    padded = np.zeros((len(mask), mask.shape[1] + 2), bool)
    padded[:, 1:-1] = mask
    edges = np.flatnonzero(padded[:, 1:] != padded[:, :-1])
    stride = mask.shape[1] + 1
    start, end = edges[::2], edges[1::2]
    runs = np.arange(len(start))
    # All neighbours above run i form a contiguous interval [lo[i], hi[i]).
    lo = np.searchsorted(end, start - stride)
    hi = np.searchsorted(start, end - stride, side="right")
    parent = np.where(lo < hi, lo, runs)
    # Where a stroke joins two or more runs above, those runs must also have the same root.
    joins = hi - lo - 1
    many = joins > 0
    counts = joins[many]
    # Concatenate range(lo[i], hi[i] - 1) for each junction, offsetting the common arange below.
    links = np.repeat(lo[many] + counts - counts.cumsum(), counts)
    links += np.arange(len(links))
    while True:
        while not np.array_equal(parent, shorter := parent[parent]):
            parent = shorter
        a, b = parent[links], parent[links + 1]
        if np.array_equal(a, b):
            break
        np.minimum.at(parent, np.maximum(a, b), np.minimum(a, b))

    roots = np.flatnonzero(parent == runs)
    rows, first = np.divmod(start, stride)
    last = first + (end - start) - 1
    left, bottom, right = first.copy(), rows.copy(), last.copy()
    np.minimum.at(left, parent, first)
    np.maximum.at(bottom, parent, rows)
    np.maximum.at(right, parent, last)
    boxes = list(zip(left[roots].tolist(), rows[roots].tolist(), (right[roots] + 1).tolist(), (bottom[roots] + 1).tolist()))

    def bowed(box):
        for i, part in enumerate(boxes):
            if part == box:
                take = parent == roots[i]
                if _bracket(rows[take], first[take], last[take]):
                    return True
        return False

    return boxes, bowed


def _levels(image):
    """The same interpolated percentiles as for the pixels, from a single grayscale histogram."""
    import numpy as np

    counts = np.cumsum(image.histogram())

    def level(q):
        at = (image.width * image.height - 1) * q
        lo, hi = counts.searchsorted([int(at), int(at) + 1], side="right")
        fraction = at - int(at)
        return lo + (hi - lo) * fraction if fraction < 0.5 else hi - (hi - lo) * (1 - fraction)

    return level(0.9), level(0.02)


def find(gray, line: OcrLine, raised=RAISED, over=OVER[0], ink=INK[0]) -> list[Mark]:
    """The ink of ``line`` that stands like a raised number."""
    strip = _strip(gray, line, over)
    return _find(gray, strip, raised, ink) if strip else []


def _strip(gray, line, over):
    known = [word for word in line.words if len(_LETTER.findall(word.text)) >= 2]
    if not known:
        return None
    top, foot = (float(median(word.bbox[k] for word in known)) for k in (1, 3))
    high = foot - top
    if not LETTER_PIXELS[0] <= high <= LETTER_PIXELS[1]:
        return None
    x0 = max(0, int(min(word.bbox[0] for word in line.words) - (AWAY + EDGE) * high))
    x1 = min(gray.width, int(max(word.bbox[2] for word in line.words) + (AWAY + EDGE) * high))
    y0, y1 = max(0, int(top - over * high)), min(gray.height, int(foot + 0.35 * high))
    if x1 - x0 < 8 or y1 - y0 < 8:
        return None
    window = gray.crop((x0, y0, x1, y1))
    paper, dark = _levels(window)
    if paper - dark < 50:
        return None
    return window, x0, y0, top, high, paper, dark


def _four_beside(parts, right, top, foot, size):
    """Four separate full-height glyphs on one baseline immediately right of smaller raised ink."""
    neighbors = sorted(part for part in parts if part[0] >= right)[:4]
    if len(neighbors) != 4:
        return False
    baseline = neighbors[0][3]
    for a, b, c, d in neighbors:
        height = d - b
        if not (0 < a - right <= 0.55 * size and 0.75 * size <= height <= 1.4 * size
                and 0.15 * height <= c - a <= 0.95 * height and abs(d - baseline) <= 0.15 * size
                and top < b and foot - top <= 0.76 * height and d - foot >= 0.24 * height):
            return False
        right = c
    return True


def _find(gray, strip, raised, ink):
    import numpy as np

    window, x0, y0, top, high, paper, dark = strip
    x1 = x0 + window.width
    parts, bowed = _ink_parts(np.asarray(window) < ceil(paper - ink * (paper - dark)))
    specks = [part for part in parts if part[3] - part[1] >= 2 and part[2] - part[0] >= 2]  # the dot of a small question mark is no more
    parts = [part for part in parts if part[3] - part[1] >= 3]
    signs = [part for part in parts if 0.4 * high < part[3] - part[1] < 1.25 * high and (part[1] + part[3]) / 2 > top - y0]  # not the line above
    if len(signs) < 4:
        return []
    size = float(median(part[3] - part[1] for part in signs))
    groups: list[list[tuple]] = []
    for part in sorted(part for part in parts if 0.3 * size <= part[3] - part[1] <= size and 0.06 * size <= part[2] - part[0] <= 0.75 * size):
        last = groups[-1][-1] if groups else None
        if last and part[0] - last[2] < APART * size and abs(part[1] - last[1]) < LEVEL * size and abs(part[3] - last[3]) < LEVEL * size:
            groups[-1].append(part)
        else:
            groups.append([part])
    # The local median foot cannot be below the lowest sign, nor the letter shorter than the shortest sign.
    bottom = max(part[3] for part in signs)
    shortest = max(8, min(part[3] - part[1] for part in signs))
    # Only the nearest signs on either side can enter the local baseline. Preserve ties in scan order.
    on_left = sorted((-part[2], i) for i, part in enumerate(signs))
    on_right = sorted((part[0], i) for i, part in enumerate(signs))
    out = []
    for group in groups:
        if len(group) > DIGITS:
            continue
        a, b, c, d = group[0]
        for _, upper, right, lower in group[1:]:
            b, c, d = min(b, upper), max(c, right), max(d, lower)
        if b == 0 and y0 > 0 or bottom - d < raised[0] * shortest or (bottom - d) * HIGH[1] < raised[0] * (d - b):
            continue
        away = lambda part: max(a - part[2], part[0] - c)
        li, ri = bisect_left(on_left, (-a,)), bisect_left(on_right, (c,))
        beside = [(x + a, i) for x, i in on_left[li:li + BESIDE]] + [(x - c, i) for x, i in on_right[ri:ri + BESIDE]]
        near = [signs[i] for distance, i in sorted(beside)[:BESIDE] if distance < REACH * size]
        if len(near) < 2:
            continue
        head, base = (float(median(part[k] for part in near)) for k in (1, 3))
        letter = base - head
        if (letter < 8 or head - b < ABOVE * letter or not raised[0] * letter <= base - d <= raised[1] * letter
                or not HIGH[0] * letter <= d - b <= HIGH[1] * letter):
            continue
        if a < APART * size and x0 > 0 or c > x1 - x0 - APART * size and x1 < gray.width:
            continue  # its other digits may lie further out
        rest = [part for part in parts if part not in group and part[3] > head + 0.1 * letter and part[1] < base + 0.1 * letter]
        lean = 0.15 * (c - a)  # the dot of a slanted question mark does not stand straight under it
        if any(part[1] >= d - 1 and a - lean <= (part[0] + part[2]) / 2 <= c + lean for part in rest):
            continue
        if any(d <= part[1] < d + 0.35 * letter and part[3] <= base + 0.1 * letter and a <= (part[0] + part[2]) / 2 <= c for part in specks):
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
        after = max((part for part in rest if part[2] <= a + 1), key=lambda part: part[2], default=None)
        before = min((part for part in rest if part[0] >= c - 1), key=lambda part: part[0], default=None)
        bracket = None
        if after and left < CLOSE and after[1] < head + 0.25 * letter and after[3] > base - 0.15 * letter and bowed(after):
            bracket = (x0 + after[0], y0 + after[1], x0 + after[2], y0 + after[3])
        quoted = before is not None and right < JOINED and before[3] < base - 0.3 * letter
        mark = Mark((x0 + a, y0 + b, x0 + c, y0 + d), len(group), letter, left, right, int(paper), "", bracket, quoted)
        if not bracket and right <= 0.55 and len(group) <= 2:
            mark.beside_four = _four_beside(rest, c, b, d, letter)
        out.append(mark)
    return out


def _lifted(gray, line: OcrLine, lines, ink=INK[0]) -> list[Mark]:
    """The marks of ``line`` that stand wholly above its letters, without what belongs to the line above."""
    others = [other.bbox for other in lines if other is not line]
    out = []
    for mark in find(gray, line, LIFTED, OVER[1], ink):
        x, foot = (mark.box[0] + mark.box[2]) / 2, mark.box[3]
        if not any(box[0] - mark.size <= x <= box[2] + mark.size and box[1] < foot - 1 and mark.box[1] < box[3] - 1 for box in others):
            out.append(mark)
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
    if mark.bracket and mark.digits == 1 and mark.box[2] - mark.box[0] < THIN * (mark.box[3] - mark.box[1]) and any(text.strip() == "1" for text, _ in readings):
        readings = [("1" if text.strip() in _STROKES else text, confidence) for text, confidence in readings]
    for text, confidence in readings:
        plain = text.strip(" .,'\u2019:*\u200e\u200f")
        if plain.isascii() and plain.isdigit():
            votes.setdefault(plain, []).append(confidence)
    if not votes:
        return ""
    text, sure = max(votes.items(), key=lambda vote: (len(vote[1]), max(vote[1])))
    if len(sure) < VOTES or max(sure) < LIKELY or text[0] == "0":
        return ""
    if len(sure) < len(readings) and min(sure) < SURE and (not mark.bracket or text == "5" or len(votes) > 1):
        return ""  # a faint 8 is read as a 5 twice, and once as a letter; with a bracket after it any other number is one
    if len(text) != mark.digits and not (len(text) < mark.digits and len(sure) == len(readings) and min(sure) >= SURE):
        return ""  # a digit in two pieces is let through only when every reading is sure
    if mark.digits == 1 and text != "1" and mark.box[2] - mark.box[0] < THIN * (mark.box[3] - mark.box[1]):
        return ""
    if mark.bracket:
        return text if max(sure) >= CERTAIN and not (mark.quoted and mark.right < TIGHT) else ""  # so near, it is a digit too faint to see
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
    holds = [word for word in line.words if _over(word, mark) and (_LETTER.search(word.text) or _wider(word, mark) and _numbers(word.text))]
    if len(holds) == 1:
        return holds[0], "left" if (holds[0].bbox[0] + holds[0].bbox[2]) / 2 > middle else "right"
    words = [word for word in line.words if _LETTER.search(word.text) or not _over(word, mark)]
    if not words:
        return None, ""
    before = [word for word in words if (word.bbox[0] + word.bbox[2]) / 2 > middle]
    after = [word for word in words if (word.bbox[0] + word.bbox[2]) / 2 <= middle]
    right = min(before, key=lambda word: word.bbox[0], default=None)
    left = max(after, key=lambda word: word.bbox[2], default=None)
    if right is not None and (left is None or mark.right <= mark.left or right.bbox[0] - mark.box[2] <= mark.box[0] - left.bbox[2]):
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
    elif "".join(ch for ch in word.text if ch.isalpha() or combining(ch)) != "".join(ch for ch in text if ch.isalpha() or combining(ch)):
        return None  # keep the points on their original letters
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


def _overlap(one, two) -> bool:
    return min(one[2], two[2]) > max(one[0], two[0]) and min(one[3], two[3]) > max(one[1], two[1])


def _settled(marks: list[Mark]) -> Mark | None:
    """Of the same ink found at both bounds, the mark to go by: None where the two are read as different numbers."""
    read = sorted((mark for mark in marks if mark.text), key=lambda mark: len(mark.text))
    if not read:
        return None
    best = read[-1]
    return best if all(best.text.startswith(mark.text) or best.text.endswith(mark.text) for mark in read) else None


def _beside_number(word, mark):
    """The word before a bracketed number shares its ink and continues to the right."""
    return (_over(word, mark) or _overlap(word.bbox, mark.bracket)) and word.bbox[2] - mark.box[2] > 0.6 * mark.size


def _put_closed(line: OcrLine, mark: Mark, text: str) -> bool:
    """Put a number and its closing bracket in a line that runs from right to left: "10)" after the word before it, or as the line's
    first word. ``text`` is that word read again without the number. Letters are never changed."""
    ink = [word for word in line.words if _over(word, mark) or _overlap(word.bbox, mark.bracket)]
    beside = [word for word in ink if _beside_number(word, mark)]
    after = [word for word in ink if word not in beside and mark.bracket[0] - word.bbox[0] > 0.6 * mark.size]
    own = [word for word in ink if word not in beside and word not in after]
    if len(beside) > 1 or len(after) > 1 or any(not _OWN.match(_CLOSED.match(word.text).group(1)) for word in own):
        return False
    if not own and not beside:
        near = min(((word.bbox[0] - mark.box[2]) / mark.size for word in line.words if word.bbox[2] > mark.box[2] + mark.size), default=None)
        out = (mark.bracket[0] - max(word.bbox[2] for word in line.words)) / mark.size  # how far it stands before the line's first word
        if near is not None and near > min(mark.right, AWAY) + 0.5 or near is None and mark.right <= max(JOINED, out):
            return False  # the ink beside it is not of this line: a yod before a bracket in another column, or that column's own number
    number, stops = mark.text + ")", ""
    if own:
        stops = _CLOSED.match(own[-1].text).group(2)
    if after:
        rest = re.sub(r"\A[^\u05d0-\u05ea\w(\[]*\)", "", after[0].text)  # the bracket, read as part of the word after it
        if rest == after[0].text and _CLOSED.match(rest).group(1) != "" and _overlap(after[0].bbox, mark.box):
            return False
    if beside:
        word = beside[0]
        core, ends = _CLOSED.match(word.text).groups()
        signs = _SIGNS.search(core)
        plain = core[:signs.start()] if signs else core
        letters, left = _letters(plain), _letters(text)
        if not letters or _numbers(plain) and _numbers(plain) != _numbers(text):
            return False
        if plain[-1:] in "\u05d5\u05d9" and letters != left:
            if not left or letters[:-1] != left and letters[:-2] != left or not re.fullmatch(r"[\u05d5\u05d9]+", letters[len(left):]):
                return False
            plain = plain[:-(len(letters) - len(left))]
        if signs and mark.quoted:
            plain += signs.group()[0]
        tail, closed = number + (ends or stops), mark.right <= TIGHT
        if not own and not word.text.rstrip("\u200e\u200f.,:;").endswith(")"):
            tail = number + ends
        if plain + tail == word.text:
            return False
        word.text, word.inserted = plain + (tail if closed else ""), True
        if closed:
            mark.put = (word, len(plain), len(plain) + len(tail))
        new = None if closed else tail
    else:
        new = number + stops
    if new is not None:
        if own and own[0].text.strip("\u200e\u200f") == new:
            return False  # read already
        box = [min(mark.box[0], mark.bracket[0]), min(mark.box[1], mark.bracket[1]), max(mark.box[2], mark.bracket[2]), max(mark.box[3], mark.bracket[3])]
        fresh = OcrWord(new, [float(v) for v in box], max(LIKELY, *(word.confidence for word in own or line.words[:1])), inserted=True)
        mark.put = (fresh, 0, len(new))
        middle = (mark.box[0] + mark.box[2]) / 2
        kept = [word for word in line.words if not any(word is other for other in own)]
        at = next((k for k, word in enumerate(kept) if (word.bbox[0] + word.bbox[2]) / 2 < middle and word not in beside), len(kept))
        kept.insert(at, fresh)
        line.words = kept
    else:
        line.words = [word for word in line.words if not any(word is other for other in own)]
    if after:
        after[0].text = rest or after[0].text
    line.text = " ".join(other.text for other in line.words)
    line.confidences = [other.confidence for other in line.words]
    return True


def _belongs(line: OcrLine, mark: Mark, lines: list[OcrLine]) -> bool:
    """A line's box can run into the next column. Compare the words on the same row before claiming the ink."""
    left = mark.bracket[0] if mark.bracket else mark.box[0]
    right = mark.box[2]

    def distance(row: OcrLine) -> float:
        return min((max(0, left - w.bbox[2], w.bbox[0] - right) for w in row.words
                    if len(_letters(w.text)) >= 2 or len(_numbers(w.text)) > 1 and w.bbox[2] - w.bbox[0] > mark.size),
                   default=float("inf"))

    gap = distance(line)
    if gap > WORD_GAP * mark.size:
        return False
    for other in lines:
        if other is line:
            continue
        overlap = min(line.bbox[3], other.bbox[3]) - max(line.bbox[1], other.bbox[1])
        if overlap > 0.5 * mark.size and distance(other) <= gap:
            return False
    return True


def _opens(line: OcrLine, mark: Mark) -> bool:
    """A note starts at the margin, with no text before its number."""
    rtl = _hebrew(line)
    return not any((w.bbox[2] - mark.box[2] if rtl else mark.box[0] - w.bbox[0]) > 0.6 * mark.size
                   and (_LETTER.search(w.text) or _numbers(w.text)) for w in line.words)


def _conflicts(text: str, number: str) -> bool:
    """A partial note label can gain missing digits, but an existing digit must not change."""
    existing = _numbers(text)
    return bool(existing) and not (number.startswith(existing) or number.endswith(existing))


def _printed_openings(lines, height):
    for line in lines:
        if line.bbox[1] < height / 2 or not _LETTER.search(line.text):
            continue
        if match := re.match(r"^\s*[(\[]?([1-9]\d{0,2})[.)\]]\s+", line.text):
            yield line.bbox[1], match[1], line.bbox[3] - line.bbox[1]


def _can_match(lines, single, height):
    """Without a lower label or a second reference on a separate row, no reading can pass _supported."""
    openings = list(_printed_openings(lines, height))
    first, last = {}, {}
    for line, mark in single:
        if _opens(line, mark):
            openings.append((line.bbox[1], "", 0))
        else:
            bracket = bool(mark.bracket)
            first[bracket] = min(first.get(bracket, line.bbox[3]), line.bbox[3])
            last[bracket] = max(last.get(bracket, line.bbox[1]), line.bbox[1])
            if first[bracket] < last[bracket]:
                return True
    return any(foot < top for foot in first.values() for top, _, _ in openings)


def _supported(lines, marks, height):
    """Look for the note below its reference or a run of raised references, never a run of list labels."""
    openings, references = list(_printed_openings(lines, height)), []
    candidates = []
    for item in marks:
        line, mark, _, _ = item
        opening = mark.opening = _opens(line, mark)
        if opening:
            if any(_over(word, mark) and _conflicts(word.text, mark.text) for word in line.words):
                continue
            openings.append((line.bbox[1], mark.text, 0))
        else:
            references.append((line.bbox, mark))
        candidates.append((item, opening))
    for item, opening in candidates:
        line, mark, _, _ = item
        if opening:
            if any(box[3] < line.bbox[1] and other.text == mark.text for box, other in references):
                yield item
        elif any(line.bbox[3] < top and mark.text == number and (mark.bracket or size < line.bbox[3] - line.bbox[1])
                 for top, number, size in openings):
            yield item
        elif any(bool(other.bracket) == bool(mark.bracket) and (
                box[3] < line.bbox[1] and int(other.text) + 1 == int(mark.text) or
                line.bbox[3] < box[1] and int(mark.text) + 1 == int(other.text)) for box, other in references):
            yield item


def read(gray, lines, numbers, engine, stop=lambda: False) -> int:
    """Put the raised numbers of ``lines`` in their words. Changes the lines; returns how many numbers were read."""
    return len(_read(gray, lines, numbers, engine, stop))


def _read(gray, lines, numbers, engine, stop) -> list[tuple[OcrLine, Mark]]:
    from heocr.ocr.lone import read_crops
    from heocr.ocr.note_strokes import confirmed, rejoined

    found: list[tuple[OcrLine, Mark]] = []
    if len(lines) < 2:
        return []
    for line in lines:
        if stop():
            return []
        start = len(found)
        strip = _strip(gray, line, OVER[0])
        if strip:
            found.extend((line, mark) for mark in _find(gray, strip, RAISED, INK[0]))
        found.extend((line, mark) for mark in _lifted(gray, line, lines))
        # The softer bound finds more that is no number, so there the bracket has to be seen.
        if not strip or not _hebrew(line):
            continue
        for mark in _find(gray, strip, RAISED, INK[1]):
            if mark.bracket:
                mark.soft = True
                found.append((line, mark))

        def detect(window):
            return _find(gray, (window, *strip[1:]), RAISED, INK[1])

        known = [m.box for _, m in found[start:]]
        for mark in rejoined(line, strip[0], detect, known):
            mark.soft = mark.rejoined = True
            found.append((line, mark))
    seen, single = set(), []
    for line, mark in found:  # two lines' boxes can hold the same ink
        key = (*(round(v / 6) for v in mark.box), mark.soft)
        if key not in seen and _belongs(line, mark, lines):
            seen.add(key)
            single.append((line, mark))
    if not single or not _can_match(lines, single, gray.height):
        return []
    crops = [_crop(gray, mark, height) for _, mark in single for height in HEIGHTS]
    readings = read_crops(numbers, crops, psm=7, batch_size=len(crops))
    for k, (_, mark) in enumerate(single):
        own = readings[k * len(HEIGHTS):(k + 1) * len(HEIGHTS)]
        mark.text = _agreed(mark, own)
        if mark.rejoined and not confirmed(mark.text, own, SURE):
            mark.text = ""
        mark.sure = all(_numbers(text) == mark.text and confidence >= SURE for text, confidence in own)
    marks, done = [], set()
    for k, (line, mark) in enumerate(single):
        if k in done:
            continue
        same = [j for j in range(k, len(single)) if j not in done and _overlap(mark.box, single[j][1].box)]
        done.update(same)
        if (best := _settled([single[j][1] for j in same])) is not None:
            line = next(single[j][0] for j in same if single[j][1] is best)
            word, side = _place(line, best)
            if word is not None:
                marks.append((line, best, word, side))
    marks = list(_supported(lines, marks, gray.height))
    words = []
    for k, (line, mark, word, _) in enumerate(marks):
        # A detached bracketed label leaves the original words intact. Only an overlapping word can need a second reading.
        if mark.bracket and _hebrew(line) and not any(_beside_number(w, mark) for w in line.words):
            continue
        if (image := _without(gray, word.bbox, mark)) is not None:
            words.append((k, image))
    again = {}
    if words:
        readings = read_crops(engine, [image for _, image in words], psm=7, batch_size=len(words))
        again = dict(zip((k for k, _ in words), readings, strict=True))
    return [(line, mark) for k, (line, mark, word, side) in enumerate(marks)
            if (_put_closed(line, mark, again.get(k, ("", 0.0))[0]) if mark.bracket and _hebrew(line)
                else _put(line, mark, word, side, again.get(k, ("", 0.0))[0]))]


def _put(line: OcrLine, mark: Mark, word: OcrWord, side: str, text: str) -> bool:
    if not any(word is other for other in line.words):
        return False  # another mark of the line changed it
    hebrew = bool(_HEBREW.search(word.text)) or not _LETTER.search(word.text)
    follows = side == ("left" if hebrew else "right")
    gap, beyond = (mark.right, mark.left) if side == "left" else (mark.left, mark.right)
    apart = (word.bbox[0] - mark.box[2] if side == "left" else mark.box[0] - word.bbox[2]) / mark.size
    if apart > min(gap, AWAY) + 0.5:
        return False  # the ink beside it is not this word: another column's yod, say
    if not follows and beyond <= AWAY:
        return False  # no number opens a word within the line: quotation marks do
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
    if mark.text in ("66", "99") and any(_QUOTE.search(other.text) for other in (word, *alone)):
        return False  # the quotation mark itself
    own = None if alone and not _over(word, mark) else _reread(word, text, follows)
    if own is None:
        if _over(word, mark):
            return False  # the mark may be one of the signs read in the word, and which is not known
        own = word.text
    stop = _ALONE.fullmatch(alone[0].text) if alone and follows else None
    number = mark.text + (stop.group(1) if stop else "")  # the stop printed after it, read with it as one word
    if follows and gap <= JOINED and _LETTER.search(own) and not own.rstrip("\u200e\u200f")[-1:].isdecimal():
        tail = beyond <= FREE + 0.1 and bool(_END.search(own)) and not stop
        new = _joined(word, own, number, tail)
        if new == word.text or not alone and _numbers(own) != _numbers(word.text) and _numbers(word.text).endswith(mark.text):
            return False
        word.text, word.inserted = new, True
        at = new.rindex(mark.text)
        mark.put = (word, at, at + len(mark.text))
        line.words = [other for other in line.words if not any(other is gone for gone in alone)]
    else:
        if not alone and _LETTER.search(word.text) and _numbers(word.text) != _numbers(own) and mark.text in (_numbers(word.text)[:len(mark.text)], _numbers(word.text)[-len(mark.text):]):
            return False  # read already, inside the word
        word.text = own
        new = OcrWord(number, [float(v) for v in mark.box], max(LIKELY, word.confidence), inserted=True)
        mark.put = (new, 0, len(number))
        if alone:
            line.words = [new if other is alone[0] else other for other in line.words]
        else:
            at = next(k for k, other in enumerate(line.words) if other is word) + (side == ("left" if _hebrew(line) else "right"))
            line.words = [*line.words[:at], new, *line.words[at:]]
    line.text = " ".join(other.text for other in line.words)
    line.confidences = [other.confidence for other in line.words]
    return True


class Raised(NamedTuple):
    """A raised number of a line, for another reading of the same line."""

    before: str  # the letters and digits of the line before it ...
    after: str  # ... and after it
    text: str  # what stands from the last of those before it up to the next space: signs, the number, its bracket and stop
    box: tuple = ()  # its place on the page, in pixels
    sure: bool = True  # whether it may stand in place of another number that the other reading has there
    opening: bool = False
    beside_four: bool = False
    separate: tuple[str, ...] = ()  # adjacent digits in a word box entirely clear of the raised ink


def look(gray, lines, numbers, engine, stop=lambda: False) -> dict[int, list[Raised]]:
    """Find candidates on copies so that no number can influence the order or grouping of the original lines."""
    copies = [deepcopy(line) for line in lines]
    done = _read(gray, copies, numbers, engine, stop)
    out: dict[int, list[Raised]] = {}
    for k, line in enumerate(copies):
        own = [(*mark.put, mark) for of, mark in done if of is line]
        if not own:
            continue
        spans, at = [], 0
        for word in line.words:
            spans += [(at + start, at + end, mark) for put, start, end, mark in own if put is word]
            at += len(word.text) + 1
        text = " ".join(word.text for word in line.words)
        plain = [i for i, letter in enumerate(text) if letter.isalnum() and not any(a <= i < b for a, b, _ in spans)]
        for start, end, mark in spans:
            before, after = [i for i in plain if i < start], [i for i in plain if i >= end]
            last = text.find(" ", end)
            # An equal digit at either end of a nearby figure need not be the raised digit.
            # Only trust the original word boxes, before any proposed changes to the line.
            separate = tuple(w.text for w in lines[k].words if w.text.isdecimal()
                             and 0 <= max(mark.box[0] - w.bbox[2], w.bbox[0] - mark.box[2]) <= mark.size)
            out.setdefault(k, []).append(Raised("".join(text[i] for i in before), "".join(text[i] for i in after),
                                                text[before[-1] + 1 if before else 0:last if last >= 0 else len(text)], tuple(mark.box), mark.sure, mark.opening,
                                                mark.beside_four and _hebrew(line), separate))
    return out


def _beside(line: str, seen: str, pairs: dict[int, int], at: int, step: int) -> int | None:
    """The place in ``seen`` of the sign at ``at`` in ``line``, or of the nearest one beyond it (against ``step``) that both readings
    have, moved on by the signs between the two. A digit there is not taken for a letter: it may be of the number itself."""
    for k in range(SLIP):
        if (place := pairs.get(at - step * k)) is None:
            continue
        for j in range(k):
            sign = place + step
            if not 0 <= sign < len(seen):
                return None
            if seen[sign].isdecimal() != line[at - step * (k - 1 - j)].isdecimal():
                break
            place = sign
        return place
    return None


_YEAR = re.compile(r"(?:18|19|20|21)[0-9]{2}")


def _contains_note(run: str, number: str) -> bool:
    """A year alone may happen to end in the same digit as its note."""
    return (len(run) > len(number) and not _YEAR.fullmatch(run)
            and (run.startswith(number) or run.endswith(number)))


def carry(text: str, raised: Raised) -> str | None:
    """``text``, another reading of the line, with the number at its place, or None: it is there already, or its place is not sure."""
    units = [i for i, letter in enumerate(text) if letter.isalnum()]
    seen, line = "".join(text[i] for i in units), raised.before + raised.after
    pairs = {a + k: b + k for a, b, size in SequenceMatcher(None, line, seen, autojunk=False).get_matching_blocks() for k in range(size)}
    at = len(raised.before)
    before = _beside(line[:at], seen, {a: b for a, b in pairs.items() if a < at}, at - 1, 1) if at else -1
    after = _beside(line, seen, {a: b for a, b in pairs.items() if a >= at}, at, -1) if raised.after else len(units)
    if before is None or after is None or before >= after:
        return None
    start, end = units[before] + 1 if before >= 0 else 0, units[after] if after < len(units) else len(text)
    while start < end and combining(text[start]):
        start += 1  # the points of the letter before it
    between, number = text[start:end], _numbers(raised.text)
    if re.search(rf"(?<!\d){number}(?!\d)", between):
        return None  # read already
    if (figure := re.search(r"\d+\Z", raised.before)) and re.search(rf"(?<!\d){number}{figure.group()}\Z", text[:start]):
        text, start, end = text[:start - len(figure.group()) - len(number)] + figure.group() + text[start:], start - len(number), end - len(number)
    elif figure and (run := re.search(r"\d[\d.,:/\u2013-]*\Z", text[:start])):
        digits = _numbers(run.group())
        if len(digits) > len(number) and digits.startswith(number) and digits[len(number):] == figure.group():
            return None  # read already, before the figure it follows: "45.919/15" for "919/15.45"
    if not raised.opening:
        # Both readers can have swallowed the mark into the same figure.
        # Check only the adjacent runs, never a matching number elsewhere on the line.
        previous = re.search(r"(\d+)[.,:;%)]*\Z", text[:start])
        following = re.match(r"\d+", text[end:])
        if any(_contains_note(run, number) and run not in raised.separate
               for run in (previous[1] if previous else "", following[0] if following else "")):
            return None
    if not re.fullmatch(r"[\u05d5\u05d9]{0,2}[^\u05d0-\u05eaA-Za-z]*", between):
        return None  # letters that the other reading has here
    if raised.after and before >= 0 and " " not in between:
        return None  # one word there: a formula, or two words run together
    if re.search(r"\d", between) and not raised.sure:
        return None  # the two readings give different numbers
    if before < 0 and _conflicts(between, number):
        return None  # a matching reference elsewhere cannot settle a disputed note label
    head, bracket, stop = _PUT.fullmatch(raised.text).groups()
    closes = [i for i, sign in enumerate(between) if sign == ")"] if bracket else []
    closes = closes[min(head.count(")"), len(closes) - 1):] if closes else []
    if closes:  # the number's own bracket: what the other reading made of the number stands before it
        lead, rest = between[:closes[0]], between[closes[0] + 1:]
        made = _MADE.search(lead)
        lead, made = lead[:made.start()], made.group()
    elif made := re.search(r"\d+", between) or (_SEEN_CLOSED if bracket else _SEEN).search(between):
        lead, rest, made = between[:made.start()], between[made.end():], made.group()
    else:  # nothing: behind the word, or behind its stop where the number was seen there
        at = next((i for i, sign in enumerate(between) if sign not in head.strip() or sign == " "), len(between))
        lead, rest, made = between[:at], between[at:], ""
        if lead == "" and between[:1] in ("\u05d5", "\u05d9"):
            rest = between.lstrip("\u05d5\u05d9")
    if (quote := _QUOTE.search(head)) and not _QUOTE.search(lead) and _QUOTE.search(made):
        lead = quote.group() + lead
    if head.endswith(" ") and made in ("'", "\u05f3", "\u2019") and rest.startswith(" "):
        lead += made  # a single apostrophe on the word before a separate number
    lead = "" if before < 0 else lead.rstrip() + (" " if head.endswith(" ") else "")
    if (text[:start] + lead)[-1:].isdecimal():
        lead += " "  # never join the note number to a preceding year
    if stop and not re.search(r"[.,:;?!]", lead + rest):
        rest = stop + rest
    if raised.after and " " not in rest:
        rest += " "
    return text[:start] + lead + number + bracket + rest + text[end:]


def _only_number(old: str, new: str, mark: Raised) -> bool:
    """Undo just the proposed digit run and, for a new word, its separator. All other characters must match."""
    number = _numbers(mark.text)
    if not number or old == new:
        return False
    for match in re.finditer(rf"(?<!\d){number}(?!\d)", new):
        left, right = new[:match.start()], new[match.end():]
        if mark.opening or not mark.before:
            if any(c.isalnum() for c in left):
                continue
        elif re.fullmatch(r"\W*\d{1,3}\W*[^\W\d_]+\W*", left):
            continue  # a label already precedes the first word, and this would put another just after it
        elif left.endswith(" ") and not right.strip() and _LETTER.search(left) and not _HEBREW.search(left):
            # A separate number at the right edge of a Latin citation can be the label of a right-to-left note.
            continue
        if mark.beside_four and mark.sure and not mark.opening and len(number) <= 2:
            # In Hebrew prose the raised digits stand on the left. Undo just
            # that visual-order run and the one separator, keeping every sign.
            year = re.search(r"(?<!\d)(?<!\d[.,:/])(\d{4}) \Z", left)
            if (year and _YEAR.fullmatch(year[1]) and mark.before.endswith(year[1])
                    and not re.match(r"(?:[.,:/]\d|%)", right)
                    and left[:year.start()] + number + year[1] + right == old):
                return True
        if (left + right == old or left.endswith(" ") and left[:-1] + right == old
                or right.startswith(" ") and left + right[1:] == old):
            return True
        if old.startswith(left) and old.endswith(right):
            previous = old[len(left):len(old) - len(right)]
            if re.fullmatch(r"\d{1,3}", previous) and mark.sure and (not mark.opening or not _conflicts(previous, number)):
                return True
    return False


def _layout(blocks, edits, copies):
    """Compare physical line identities as well as texts, even where several lines have identical words."""
    def identity(item):
        return id(copies.get(id(item), item))

    for block in blocks:
        lines = tuple((identity(line), edits.get(id(line), line.text)) for line in block.lines or ())
        changed = any(id(line) in edits for line in block.lines or ())
        text = "\n".join(value for _, value in lines) if changed else block.text
        yield identity(block), text, lines


def _stage(blocks, edits):
    """Try the entire page on copies. Reject a split, reorder, lost line or any other text change."""
    from heocr.ocr.crnn import _set_line_texts

    copies = {}
    proposed = deepcopy(blocks, copies)
    changes, seen = [], set()
    for block in blocks:
        for line in block.lines or ():
            if id(line) not in edits:
                continue
            if (id(line) in seen or block.cells or block.note_refs or block.bidi_runs or block.label
                    or block.text != "\n".join(item.text for item in block.lines)):
                return None
            if any(edits[id(line)][box["start"]:box["end"]] != box["text"] for box in line.number_boxes or ()):
                return None
            seen.add(id(line))
            copies[id(line)]._before_note = line.text
            changes.append((copies[id(block)], copies[id(line)], edits[id(line)]))
    if seen != edits.keys():
        return None
    delta = _set_line_texts(changes)
    if tuple(_layout(proposed, {}, {})) != tuple(_layout(blocks, edits, copies)):
        return None
    return proposed, delta


def _same_margin(line, other):
    return not line.bbox or not other.bbox or abs(other.bbox[2] - line.bbox[2]) <= line.bbox[3] - line.bbox[1]


def _near_label(line, other):
    return (line.bbox and other.bbox and _same_margin(line, other)
            and abs(other.bbox[1] - line.bbox[1]) <= 3 * (line.bbox[3] - line.bbox[1]))


def _doubtful_openings(blocks, edits, openings, height):
    """Check a proposed opening against its own neighbours. A list elsewhere is not evidence against it."""
    labels = []
    doubtful = set()
    confirmed = set()
    marked_lines = set(openings)
    for block in blocks:
        for line in block.lines or ():
            added = id(line) in openings
            marked = block.role == "footnote" or any(m.opening for m in line._raised)
            if marked:
                marked_lines.add(id(line))
            if not added and not marked and (
                    block.role in {"header", "footer"} or not line.bbox or line.bbox[1] < height / 2):
                continue
            text = edits.get(id(line), line.text).replace("\u200e", "").replace("\u200f", "")
            first = re.match(r"^\s*[(\[]?([1-9]\d{0,2})(?:[.:)\]](?!\d)|(?=\s|$))", text)
            if added and (not first or first[1] != openings[id(line)]):
                doubtful.add(id(line))
            if not first:
                continue
            # Run-in notes can share a line. Exclude parenthesised citations
            # like "(page 4)" before looking for another numbered opening.
            rest = re.sub(r"\((?!\d{1,3}\))[^()]*\)", " ", text[first.end():])
            numbers = [first[1], *re.findall(r"(?<!\S)[(\[]?([1-9]\d{0,2})[)\]](?=\s|$)", rest)]
            labels.extend((line, int(number)) for number in numbers)
            if not added and any(m.opening and m.sure and _numbers(m.text) == first[1] for m in line._raised):
                confirmed.add(id(line))

    for i, (line, number) in enumerate(labels):
        if id(line) not in openings:
            continue
        # A neighbouring raised label that both readings saw establishes
        # a local run. Distant list items and folios can reuse its numbers.
        anchored = False
        for step in (-1, 1):
            if 0 <= i + step < len(labels):
                other, value = labels[i + step]
                if id(other) in confirmed and value == number + step and _near_label(line, other):
                    anchored = True

        for step in (-1, 1):
            nearest = True
            for j in range(i + step, len(labels) if step > 0 else -1, step):
                near, value = labels[j]
                aligned = _same_margin(line, near)
                if anchored and aligned and id(near) not in marked_lines and not _near_label(line, near):
                    continue
                # A duplicate matters even across columns. For order use the
                # nearest opening at the same margin in each direction.
                if value == number or (nearest and aligned and (value - number) * step <= 0):
                    doubtful.add(id(line))
                    break
                if aligned:
                    nearest = False
    return doubtful


def _edits(blocks, height):
    openings = {}
    edits, counts = {}, defaultdict(int)
    for block in blocks:
        for line in block.lines or ():
            text = line.text
            for mark in line._raised:
                new = carry(text, mark)
                if new is None:
                    continue
                if not _only_number(text, new, mark):
                    return {}, 0
                if mark.opening or not mark.before:
                    if id(line) in openings:
                        return {}, 0
                    openings[id(line)] = _numbers(mark.text)
                text = new
                counts[id(line)] += 1
            if text != line.text:
                edits[id(line)] = text
    # Removing an opening can expose a different neighbour. Check the
    # remaining proposals again before staging either copy of the page.
    while openings and (doubtful := _doubtful_openings(blocks, edits, openings, height)):
        for key in doubtful:
            edits.pop(key, None)
            del openings[key]
    return edits, sum(counts[key] for key in edits)


def apply(doc) -> None:
    """After ordering and repairs, commit a page only if both structured and plain text preserve its lines."""
    pages, plain = defaultdict(list), defaultdict(list)
    for i, block in enumerate(doc.blocks):
        pages[block.page].append(i)
    original = list(doc._plain_blocks or ())
    for i, block in enumerate(original):
        plain[block.page].append(i)
    for page in doc.pages:
        slots = pages[page.index]
        blocks = [doc.blocks[i] for i in slots]
        edits, count = _edits(blocks, page.height)
        for block in blocks:
            for line in block.lines or ():
                line._raised = ()
        if not edits or (staged := _stage(blocks, edits)) is None:
            continue
        if original:
            indices = plain[page.index]
            other = _stage([original[i] for i in indices], edits)
            if other is None:
                continue
            for i, block in zip(indices, other[0], strict=True):
                original[i] = block
        changed, delta = staged
        for i, block in zip(slots, changed, strict=True):
            doc.blocks[i] = block
        page.coverage["chars_ocr"] = page.coverage.get("chars_ocr", 0) + delta
        page.flags.append("ocr_note_marks_read")
        page.signals["ocr_note_marks_read"] = count
    if original:
        doc._plain_blocks = tuple(original)


__all__ = ["Mark", "RENDER_DPI", "Raised", "apply", "carry", "find", "look", "read"]
