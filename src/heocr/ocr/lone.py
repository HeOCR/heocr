"""Cut a figure out of a page by its ink alone, read it again, and say which figures of a table no second reading bears out.

A recognizer learns from lines of text, and misreads a short number with nothing beside it more often than one in a sentence:
62 as 02, 12 as 2. With white on both sides such a number can be cut out and read again in a size that suits the recognizer.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from heocr.ocr.tesseract import RENDER_DPI, OcrUnavailable

GAP = 1.0  # heights of white a lone number has on both sides: a word space is about a third
BREAK = 0.35  # heights of white between two of its own digits, at most
MARGIN = 0.5  # heights of paper left around it when it is read again
BOX_MARGIN = 0.15  # heights taken along around a box that is cut as it stands (``cut_box``)
HEIGHT, SMALLER = 40, 30  # ... with its digits this many pixels high; and once more, when that gives something else
LINE_PSM, WORD_PSM = 7, 8
FREE_MARGIN = 0.3  # box heights looked at around a detector's box: what runs out of that is not the figure
CROSSED = 0.15  # of the box's height squared: this much of other ink inside it makes any reading of it doubtful
SURE = 90.0  # a number read this surely, with no other ink in its box, is not asked about; and a reading this sure of another leaves it open
VOTES = 2  # of the four readings agree on a figure
LIKELY = 50.0  # the surest of them, at least
BATCH = 64  # crops per run


@dataclass
class Figure:
    text: str
    confidence: float
    image: object  # its crop (``cut``)
    place: object = None  # where the reading belongs


def _ink(gray, bound):
    from PIL import ImageFilter

    soft = gray.filter(ImageFilter.GaussianBlur(0.7))
    return soft.point(lambda v: 255 if v < bound else 0)


def _bound(gray) -> tuple[int, int]:
    """The grey level between ink and paper (Otsu), and the paper's own level."""
    counts = gray.histogram()
    total, weighted = sum(counts), sum(i * n for i, n in enumerate(counts))
    best, at, below, mass = -1.0, 128, 0, 0
    for level, n in enumerate(counts):
        below += n
        mass += level * n
        if not below or below == total:
            continue
        spread = (weighted * below / total - mass) ** 2 / (below * (total - below))
        if spread > best:
            best, at = spread, level + 1
    light = counts[at:]
    half, seen = sum(light) / 2, 0
    for level, n in enumerate(light, at):
        seen += n
        if seen >= half:
            return at, level
    return at, 255


def _runs(flags, gap: float) -> list[list[int]]:
    """Runs of set flags as [start, end), joined over ``gap`` unset ones or fewer."""
    runs: list[list[int]] = []
    for i, on in enumerate(flags):
        if not on:
            continue
        if runs and i - runs[-1][1] <= gap:
            runs[-1][1] = i + 1
        else:
            runs.append([i, i + 1])
    return runs


def cut(gray, box, limits=(None, None)):
    """The figure at ``box`` alone on a piece of its own paper, its digits ``HEIGHT`` pixels high. The ink decides where it
    ends, not the box, which can leave a digit out; ``limits`` are where a word beside it begins. None when something else
    stands close to it."""
    x0, y0, x1, y1 = box
    height = y1 - y0
    window = (max(0, int(x0 - GAP * height), 0 if limits[0] is None else min(int(limits[0]) + 1, int(x0))), max(0, int(y0 - 0.4 * height)),
              min(gray.width, int(x1 + GAP * height) + 1, gray.width if limits[1] is None else max(int(limits[1]), int(x1) + 1)),
              min(gray.height, int(y1 + 0.4 * height) + 1))
    if window[2] - window[0] < 4 or window[3] - window[1] < 4:
        return None
    part = gray.crop(window)
    bound, paper = _bound(part)
    ink = _ink(part, bound)
    inside = (0, int(y0 - window[1]), part.width, max(int(y0 - window[1]) + 1, int(y1 - window[1])))
    columns = ink.crop(inside).getprojection()[0]
    left, right = x0 - window[0], x1 - window[0]
    runs = [run for run in _runs(columns, BREAK * height) if run[1] > left and run[0] < right]
    if not runs:
        return None
    a, b = runs[0][0], runs[-1][1]
    if a == 0 and window[0] > 0 or b == part.width and window[2] < gray.width:
        return None  # ink goes on past the window: something stands beside it
    rows = [run for run in _runs(ink.crop((a, 0, b, part.height)).getprojection()[1], 1) if run[1] > inside[1] and run[0] < inside[3]]
    if not rows:
        return None
    top, bottom = max(rows, key=lambda run: run[1] - run[0])
    edge = max(1, round(0.1 * (bottom - top)))
    tight = part.crop((max(0, a - edge), max(0, top - edge), min(part.width, b + edge), min(part.height, bottom + edge)))
    return _set(tight, bottom - top, paper)


def cut_box(gray, box):
    """What stands in ``box`` and a little around it, set as ``cut`` sets a figure: for a box that is known to end where the figure
    does, with a bracket or the like close beside it. None when there is next to nothing in it."""
    around = BOX_MARGIN * (box[3] - box[1])
    part = gray.crop((max(0, int(box[0] - around)), max(0, int(box[1] - around)),
                      min(gray.width, int(box[2] + around) + 1), min(gray.height, int(box[3] + around) + 1)))
    return _set(part, part.height, _bound(part)[1]) if min(part.size) >= 4 else None


def cut_free(gray, box, marks: bool = False):
    """The figure inside ``box`` by its own ink, as ``cut`` gives it, where the box is much larger than the figure: a text
    detector's piece around one digit on a photo often takes in the ruling line beside it, and the two are read as another
    digit. Groups of ink that run out of the box's surroundings (lines, a neighbour's ink) are painted over. ``marks`` keeps
    points, commas and the like between the digits. Returns it, or None when no figure stands free, and whether ink that runs on
    lies inside the box itself."""
    import numpy as np
    from PIL import Image

    from heocr.ocr.pieces import _components

    x0, y0, x1, y1 = box
    height = y1 - y0
    margin = FREE_MARGIN * height
    window = (max(0, int(x0 - margin)), max(0, int(y0 - margin)), min(gray.width, int(x1 + margin) + 1), min(gray.height, int(y1 + margin) + 1))
    if min(window[2] - window[0], window[3] - window[1]) < 6:
        return None, False
    part = gray.crop(window)
    bound, paper = _bound(part)
    ink = np.asarray(_ink(part, bound)) > 0
    beside, whole, crossed = np.zeros_like(ink), [], 0
    for rows, first, last in _components(ink):
        top, bottom, left, right = int(rows.min()), int(rows.max()) + 1, int(first.min()), int(last.max()) + 1
        if top <= 1 or left <= 1 or bottom >= part.height - 1 or right >= part.width - 1:
            for y, a, b in zip(rows, first, last):
                beside[y, a:b + 1] = True
                if y0 <= y + window[1] <= y1:
                    crossed += max(0, min(int(b) + window[0], int(x1)) - max(int(a) + window[0], int(x0)) + 1)
        else:
            whole.append((top, bottom, left, right, int((last - first + 1).sum())))
    crossed = crossed > CROSSED * height
    tall = max((bottom - top for top, bottom, *_ in whole), default=0)
    digits = [group for group in whole if group[1] - group[0] >= 0.5 * tall]
    if not digits or tall < 0.2 * height:
        return None, crossed
    left, right = min(group[2] for group in digits), max(group[3] for group in digits)
    if marks:
        digits += [group for group in whole if group[4] >= max(4, (0.08 * tall) ** 2) and left - 0.3 * tall <= group[2] and group[3] <= right + 0.3 * tall]
    top, bottom, left, right = (pick(group[k] for group in digits) for k, pick in enumerate((min, max, min, max)))
    if bottom - top > 1.4 * tall:
        return None, crossed  # more than one line of it
    for _ in range(2):  # the soft edge of what is painted over
        wider = beside.copy()
        wider[1:] |= beside[:-1]
        wider[:-1] |= beside[1:]
        wider[:, 1:] |= beside[:, :-1]
        wider[:, :-1] |= beside[:, 1:]
        beside = wider
    pixels = np.asarray(part).copy()
    pixels[beside] = paper
    edge = max(1, round(0.1 * (bottom - top)))
    return _set(Image.fromarray(pixels).crop((max(0, left - edge), max(0, top - edge), min(part.width, right + edge), min(part.height, bottom + edge))),
                bottom - top, paper), crossed


def _set(tight, height: int, paper: int):
    """A figure ``height`` pixels high, on a piece of paper and ``HEIGHT`` pixels high."""
    from PIL import Image

    factor, pad = HEIGHT / height, round(MARGIN * HEIGHT)
    tight = tight.resize((max(1, round(tight.width * factor)), max(1, round(tight.height * factor))), Image.Resampling.BICUBIC)
    out = Image.new("L", (tight.width + 2 * pad, tight.height + 2 * pad), paper)
    out.paste(tight, (pad, pad))
    return out


def read_crops(engine, images, height: int = HEIGHT, psm: int = WORD_PSM) -> list[tuple[str, float]]:
    """What ``engine`` reads on crops of one word each, as ``cut`` makes them, brought to ``height``: the text, and the
    confidence of its least sure word (("", -1) where it reads nothing). One run for ``BATCH`` crops.
    ``engine`` needs Tesseract's ``recognize_batch`` only, so a reader of another kind can stand in for it."""
    from PIL import Image

    if height != HEIGHT:
        images = [image.resize((max(1, round(image.width * height / HEIGHT)), max(1, round(image.height * height / HEIGHT))),
                               Image.Resampling.LANCZOS) for image in images]
    out = []
    for start in range(0, len(images), BATCH):
        for result in engine.recognize_batch(images[start:start + BATCH], RENDER_DPI, psm=psm):
            words = [word for line in result.lines for word in line.words]
            out.append((" ".join(word.text for word in words), min((word.confidence for word in words), default=-1.0)))
    return out


def _digits(text: str) -> int:
    return sum(ch.isdigit() for ch in text)


CELL_WORDS = 4  # a line this short can be a table cell
_DASHES = dict.fromkeys(map(ord, "\u2010\u2011\u2012\u2013\u2014\u2212"), "-")


def _plain(text: str) -> str:
    """A number without what may stand around it: a currency sign, a bracket, a direction mark, a last full stop."""
    return re.sub(r"[^\d.,%:/+\-]", "", text.translate(_DASHES)).strip(".,:")


def confirm_lines(engine, gray, lines, other=None) -> None:
    """Read every number in the page's short lines again, however sure its first reading was, and mark those that are
    not borne out: neither by the page's reader in both sizes, nor by ``other()``. Nothing is changed in the text."""
    figures = []
    for line in lines:
        if not 0 < len(line.words) <= CELL_WORDS:
            continue
        for word, beside in zip(line.words, line.words[1:]):  # "15 1 2000": one value torn in pieces, each read right perhaps
            if _digits(word.text) and _digits(beside.text):
                word.unconfirmed = beside.unconfirmed = True
        for word in line.words:
            if any(ch.isdigit() for ch in word.text) and not word.unconfirmed:
                image = cut(gray, word.bbox)
                if image is None:
                    word.unconfirmed = True
                else:
                    figures.append(Figure(word.text, word.confidence, image, word))
    if not figures:
        return
    images = [figure.image for figure in figures]
    try:
        reader = other() if other is not None else None
        words, smaller = read_crops(engine, images), read_crops(engine, images, SMALLER)
        others = read_crops(reader, images, SMALLER, LINE_PSM) if reader is not None else [None] * len(images)
    except (OcrUnavailable, OSError, ValueError):
        words = smaller = others = [None] * len(images)
    for figure, word, small, reading in zip(figures, words, smaller, others, strict=True):
        first = _plain(figure.text)
        own = word is not None and _plain(word[0]) == _plain(small[0]) == first
        if not (own or reading is not None and _plain(reading[0]) == first):
            figure.place.unconfirmed = True


_SHORT = re.compile(r"\d{1,3}")


def _figure(text: str) -> str:
    """One to three digits a reading gives, with nothing but loose marks around them; else nothing."""
    plain = "" if any(ch.isalpha() for ch in text) else _plain(text)
    return plain if _SHORT.fullmatch(plain) else ""


def _voted(first: str, readings) -> tuple[str, float] | None:
    """The figure that ``VOTES`` of the readings agree on, the first one's included, when none of them is sure of another."""
    votes = [(figure, confidence) for text, confidence in readings if (figure := _figure(text))]
    counts = [figure for figure, _ in votes] + [figure for figure in (_figure(first),) if figure]
    if not votes:
        return None
    best = max(counts, key=counts.count)
    surest = max((confidence for figure, confidence in votes if figure == best), default=-1.0)
    if counts.count(best) < VOTES or surest < LIKELY or any(figure != best and confidence >= SURE for figure, confidence in votes):
        return None
    return best, surest


def _in_order(fewer: str, text: str) -> bool:
    """Whether the characters of ``fewer`` stand in ``text`` in the same order, with others between them or not."""
    rest = iter(text)
    return all(ch in rest for ch in fewer)


def _borne_out(first: str, readings) -> bool:
    """Whether the page's reader in both sizes, or the other reader, gives the same number. The sign before it is not looked at:
    it stands apart from the digits."""
    first, (one, two, three) = _plain(first).strip("+-"), [_plain(text).strip("+-") for text, _ in readings]
    return one == two == first or three == first


def settle_lines(engine, gray, lines, other=None) -> None:
    """Read the doubtful numbers in a photo's short lines again, free of the ruling lines beside them: those read less surely
    than ``SURE``, and those whose box other ink runs through, however surely they were read. A figure of one to three digits
    that stands alone is what ``VOTES`` of its readings agree on: the first one, two by the page's reader in two sizes, and one
    by ``other()``. Where they don't, and for longer numbers that are not borne out, the word is marked ``unconfirmed`` and
    keeps its text. Both readings of a changed one are kept."""
    figures = []
    for line in lines:
        if not 0 < len(line.words) <= CELL_WORDS:
            continue
        for word in line.words:
            digits = _digits(word.text)
            short = len(line.words) == 1 and (bool(_SHORT.fullmatch(word.text.strip(".,:;|'"))) or not digits and len(word.text) <= 2)
            if not (digits or short and word.confidence < SURE):
                continue
            image, crossed = cut_free(gray, line.bbox if short else word.bbox, marks=not short)  # alone, it has its piece's box
            crossed = crossed or short and cut_free(gray, word.bbox)[1]  # ... and the word's shows what the reader saw around that
            if word.confidence >= SURE and not crossed:
                continue
            if image is not None:
                figures.append(Figure(word.text, word.confidence, image, (line, word, short)))
            elif digits:
                word.unconfirmed = True
    if not figures:
        return
    images = [figure.image for figure in figures]
    try:
        reader = other() if other is not None else None
        words, smaller = read_crops(engine, images), read_crops(engine, images, SMALLER)
        others = read_crops(reader, images, SMALLER, LINE_PSM) if reader is not None else [("", -1.0)] * len(images)
    except (OcrUnavailable, OSError, ValueError):
        words = smaller = others = [("", -1.0)] * len(images)
    for figure, *readings in zip(figures, words, smaller, others, strict=True):
        line, word, short = figure.place
        if not short:
            word.unconfirmed = not _borne_out(figure.text, readings)
            continue
        settled = _voted(figure.text, readings)
        if settled is not None and len(settled[0]) < _digits(figure.text) and _in_order(settled[0], figure.text):
            settled = None  # the same figure with a digit gone: the cut can have lost it
        if not _digits(figure.text) and (settled is None or _figure(readings[-1][0]) != settled[0]):
            continue  # letters and marks become a figure only when the other reader sees it too
        if settled is None:
            word.unconfirmed = True
        elif settled[0] != _figure(figure.text):
            line.number_readings.append({"first": figure.text, "second": settled[0], "first_confidence": figure.confidence,
                                         "second_confidence": settled[1], "model": engine.lang, "lone": True})
            word.text, word.confidence = settled
            line.text, line.numbers_replaced = settled[0], line.numbers_replaced + 1
