"""A second look at numbers that stand alone: a price at the end of a line, a figure in a narrow column, a table cell.

A recognizer learns from lines of text, and misreads a short number with nothing beside it more often than one in a sentence:
62 as 02, 12 as 2, 33 as "בב". With white on both sides such a number can be cut out by its ink alone, and read again in a
size that suits the recognizer. Numbers inside sentences are never touched.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from heocr.ocr.tesseract import RENDER_DPI, OcrUnavailable

_FIGURE = re.compile(r"\d{1,4}")
_AMOUNT = re.compile(r"%?(?:\d{1,3}(?:,\d{3})+|\d{1,6})(?:\.\d{1,2})?%?")  # 1,400 12.50 7% and plain figures
_LONG = re.compile(r"\d{5,10}|\d{1,2}([./])\d{1,2}\1(?:\d{4}|\d{2})|\d{2,7}(?:-\d{2,7}){1,2}")  # 123456789 12.03.2024 052-1234567
_MARKED = re.compile(r"\d[.,]\d")
_LETTER = re.compile(r"[A-Za-z\u05d0-\u05ea]")
_LEADER = re.compile(r"[.…·•_|\-–—]+")  # dots or a line leading to the figure, a bullet, a rule read as a mark: no text beside it
_CURRENCY = re.compile(r"[₪$€]|ש[\"״']{1,2}ח")  # a price stands alone with its currency
_UNIT = re.compile(r"(?P<rtl>[\u05d0-\u05ea][\u05d0-\u05ea\"'״׳]{1,4})|(?P<ltr>[A-Za-z]{1,3})")  # ק"מ ליטר kg: one short word after a number
GAP = 1.0  # heights of white a lone number has on both sides: a word space is about a third
BREAK = 0.35  # heights of white between two of its own digits, at most
MARGIN = 0.5  # heights of paper left around it when it is read again
HEIGHT, SMALLER = 40, 30  # ... with its digits this many pixels high; and once more, when that gives something else
UNSURE = 94.0  # a number read with less confidence is read again
SHORT, BAD = 5, 80.0  # so is any other word this short, read with less than this: it may be a number
SURE = 80.0  # the new reading is taken when it has this confidence in both sizes ...
BORNE = 70.0  # a long number in a cell that the reader of another kind reads with SURE needs this from the page's reader
SURER = 90.0  # ... and this, when the first one had no digit: a mark between words is no number
OTHER, KEPT = 50.0, 60.0  # a figure the other reader reads too needs this from it; and the page's reader may not repeat the first one with that
DOUBTFUL = 85.0  # a figure first read with less, whose readings do not agree, is flagged
LINE_PSM, WORD_PSM = 7, 8
BATCH = 64  # crops per run


@dataclass
class Figure:
    text: str
    confidence: float
    image: object  # its crop (``cut``)
    place: object = None  # where the reading belongs
    second: str | None = None  # what it says on a closer look, when that is something else
    second_confidence: float = -1.0
    taken: bool = False


def lone_words(lines):
    """The numbers among a page's words that stand alone in their row and were read with some doubt, as ``(line, word, limits)``.
    A currency sign or one unit after the number (12 ק"מ) stands with it. ``limits``: where the words beside it begin, left
    and right, or None."""
    words = [(line, word) for line in lines for word in line.words if not _LEADER.fullmatch(word.text)]

    def beside(word):
        x0, y0, x1, y1 = word.bbox
        near: tuple[list, list] = [], []  # (gap in heights, word), left and right
        for _, other in words:
            if other is not word and min(y1, other.bbox[3]) - max(y0, other.bbox[1]) >= 0.4 * min(y1 - y0, other.bbox[3] - other.bbox[1]):
                side = int(other.bbox[0] + other.bbox[2] > x0 + x1)
                near[side].append(((other.bbox[0] - x1 if side else x0 - other.bbox[2]) / (y1 - y0), other))
        return [min(side, key=lambda v: v[0], default=None) for side in near]

    for line, word in words:
        x0, y0, x1, y1 = word.bbox
        if not looked_at(word) or y1 <= y0 or x1 <= x0:
            continue
        limits, alone, units = [None, None], True, 0
        for side, nearest in enumerate(beside(word)):
            if nearest is None or nearest[0] >= GAP:
                continue
            other = nearest[1]
            unit = _UNIT.fullmatch(other.text)
            if _CURRENCY.fullmatch(other.text) or unit and any(ch.isdigit() for ch in word.text) and side == (0 if unit["rtl"] else 1):
                further = beside(other)[side] if other.bbox[3] > other.bbox[1] else None
                units += not _CURRENCY.fullmatch(other.text)
                alone = alone and units <= 1 and (further is None or further[0] >= GAP)
                limits[side] = other.bbox[0] if side else other.bbox[2]
            else:
                alone = False
        if alone:
            yield line, word, limits


def looked_at(word) -> bool:
    """A lone number read with some doubt, or a short word read so badly that it may be one ("בב" for 33, ":" for 5)."""
    text = word.text
    if _AMOUNT.fullmatch(text) or _MARKED.search(text) and not _LETTER.search(text):
        return word.confidence < UNSURE
    return len(text) <= SHORT and word.confidence < BAD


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
    from PIL import Image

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
    factor = HEIGHT / (bottom - top)
    tight = tight.resize((max(1, round(tight.width * factor)), max(1, round(tight.height * factor))), Image.Resampling.BICUBIC)
    pad = round(MARGIN * HEIGHT)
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
    return _read_words(engine, images, RENDER_DPI, psm, bars=True)


def _read_words(engine, images, dpi: int, psm: int, bars: bool = False) -> list[tuple[str, float]]:
    """``read_crops`` of images as they are. Without ``bars`` a cell's own rules, which come back as "|", are left out."""
    out = []
    for start in range(0, len(images), BATCH):
        for result in engine.recognize_batch(images[start:start + BATCH], dpi, psm=psm):
            words = [word for line in result.lines for word in line.words if bars or word.text.strip("|")]
            out.append((" ".join(word.text for word in words), min((word.confidence for word in words), default=-1.0)))
    return out


def _marks(text: str) -> int:
    return sum(ch in ".,%" for ch in text)


def _digits(text: str) -> int:
    return sum(ch.isdigit() for ch in text)


def look_again(engine, figures: list[Figure], other=None) -> None:
    """Read each number's own crop again, in two sizes and as a word and as a line, and by ``other()``, a reader of another
    kind, when there is one. ``Figure.second`` holds the new reading, and ``Figure.taken`` says whether it stands now."""
    if not figures or not hasattr(engine, "recognize_batch"):
        return
    try:
        images = [figure.image for figure in figures]
        words = read_crops(engine, images)
        smaller = read_crops(engine, images, SMALLER)
        lines = others = [None] * len(figures)
        reader = other() if other is not None else None
        if reader is not None:
            lines, others = (read_crops(one, images, SMALLER, LINE_PSM) for one in (engine, reader))
        for figure, word, small, line, reading in zip(figures, words, smaller, lines, others, strict=True):
            found = _settled(figure.text, (word, small, line), reading)
            if found is not None:
                figure.second, figure.second_confidence, figure.taken = found[0], round(found[1], 2), True
            elif _FIGURE.fullmatch(figure.text) and figure.confidence < DOUBTFUL and figure.text not in (word[0], small[0]):
                figure.second, figure.second_confidence = word[0], round(word[1], 2)
    except (OcrUnavailable, OSError, ValueError):
        return  # the first readings stand


def _settled(first: str, own, other) -> tuple[str, float] | None:
    """What a number first read as ``first`` says, when its new readings settle it: ``own`` by the page's reader (as a word, as
    a smaller word, as a smaller line), ``other`` by a reader of another kind or None."""
    (text, confidence), (small, small_confidence), _ = own
    sure = SURE if _digits(first) else SURER
    if (text == small != first and min(confidence, small_confidence) >= sure and _FIGURE.fullmatch(text)
            and not _MARKED.search(first)):
        return text, min(confidence, small_confidence)  # a figure of one to four digits, on which both sizes agree
    if other is None or other[0] == first:
        return None
    text = other[0]
    more_marks = _marks(text) > _marks(first) and re.sub(r"\D", "", text) == re.sub(r"\D", "", first)
    # The two line readings can share a fault; with a mark to mistake for a digit, a word reading must bear out a new digit.
    counted = own if more_marks or not _marks(text) else own[:2]
    agreed = max((c for t, c in counted if t == text), default=-1.0)
    repeated = max((c for t, c in own if t == first), default=-1.0)
    if agreed < sure or repeated >= (agreed if more_marks else KEPT):  # a small mark is easily lost, a digit is not
        return None
    if _FIGURE.fullmatch(text) and not _MARKED.search(first):
        return (text, agreed) if other[1] >= OTHER else None
    if (_marks(text) and _AMOUNT.fullmatch(text) and (other[1] >= SURE or own[0][0] == own[1][0] == text) and _digits(text) >= _digits(first)
            and _marks(text) >= _marks(first.strip(".,"))):
        return text, agreed
    return None


def reread_lines(engine, gray, lines, other=None) -> None:
    """Look again at the lone numbers of a page's lines. Words and lines are changed in place; both readings are kept."""
    figures = []
    for line, word, limits in lone_words(lines):
        image = cut(gray, word.bbox, limits)
        if image is not None:
            figures.append(Figure(word.text, word.confidence, image, (line, word)))
    look_again(engine, figures, other)
    for figure in figures:
        if figure.second is None:
            continue
        line, word = figure.place
        line.number_readings.append({"first": figure.text, "second": figure.second, "first_confidence": figure.confidence,
                                     "second_confidence": figure.second_confidence, "model": engine.lang, "lone": True,
                                     **({} if figure.taken else {"used": False})})
        if figure.taken:
            word.text = figure.second
            line.text = " ".join(w.text for w in line.words)
            line.numbers_replaced += 1


def _wanted_whole(text: str, confidence: float) -> bool:
    """A cell to show whole to a reader of another kind: a 0 alone, or a long number read with some doubt."""
    return text == "0" or _digits(text) >= 5 and confidence < UNSURE and len(_LETTER.findall(text)) <= 2


def _whole_cell(first: str, others, own) -> tuple[str, float] | None:
    """What a cell first read as ``first`` says: ``others`` are the other reader's readings of the whole cell, in its own size and
    in half of it; ``own`` the page's reader's readings of its number cut out (as a word, as a smaller word, as a smaller line)."""
    for text, confidence in sorted(((text.strip(".,:; "), c) for text, c in others), key=lambda reading: -reading[1]):
        if first == "0":
            # The page's reader takes a lone 6 or 9 for a 0 in some types. It is never sure of that 0 on the enlarged number, as
            # it is of a true one.
            if text in ("6", "9") and confidence >= SURER and all(t != "0" or c < DOUBTFUL for t, c in own[:2]):
                return text, confidence
        elif text != first.strip(".,:; ") and _LONG.fullmatch(text) and confidence >= SURE and any(t.strip(".,:; ") == text and c >= BORNE for t, c in own):
            return text, confidence
    return None


def _whole_cells(engine, reader, cells) -> list[tuple]:
    """The cells that say something else to both readers than they were read as, as ``(cell, line, first confidence, text,
    confidence)``. The other reader reads some numbers right on the cell's own image and not on an enlarged crop."""
    from PIL import Image

    wanted = []
    for cell, crop, result in cells:
        read = [line for line in result.lines if line.words]
        if len(read) == 1 and read[0].text == cell.text:
            confidence = min(word.confidence for word in read[0].words)
            if _wanted_whole(cell.text, confidence):
                boxes = [word.bbox for word in read[0].words]
                number = cut(crop.convert("L"), [f(box[i] for box in boxes) for i, f in enumerate((min, min, max, max))])
                if number is not None:
                    wanted.append((cell, read[0], confidence, crop.convert("L"), number))
    if not wanted:
        return []
    others = []
    for part in (1, 2):
        images = [crop if part == 1 else crop.resize((max(1, crop.width // 2), max(1, crop.height // 2)), Image.Resampling.LANCZOS)
                  for *_, crop, _ in wanted]
        others.append(_read_words(reader, images, RENDER_DPI // part, LINE_PSM))
    doubted = [(item, readings) for item, readings in zip(wanted, zip(*others), strict=True)
               if any(text.strip(".,:; ") not in ("", item[0].text.strip(".,:; ")) for text, _ in readings)]
    numbers = [item[4] for item, _ in doubted]
    own = zip(read_crops(engine, numbers), read_crops(engine, numbers, SMALLER), read_crops(engine, numbers, SMALLER, LINE_PSM), strict=True)
    found = []
    for ((cell, line, confidence, _, _), readings), mine in zip(doubted, own, strict=True):
        settled = _whole_cell(cell.text, readings, mine)
        if settled is not None:
            found.append((cell, line, confidence, *settled))
    return found


def reread_cells(engine, cells, other=None) -> list[str]:
    """Look again at the table cells holding one number, with its unit or currency or without: ``(cell, its image, its
    reading)``. Cells are changed in place. Returns the flags their table gets."""
    figures = []
    for cell, crop, result in cells:
        read = [line for line in result.lines if line.words]
        if len(read) != 1 or read[0].text != cell.text or len(read[0].words) > 2:
            continue
        for line, word, limits in lone_words(read):
            image = cut(crop.convert("L"), word.bbox, limits)
            if image is not None:
                figures.append(Figure(word.text, word.confidence, image, (cell, line, word)))
    look_again(engine, figures, other)
    taken = {id(figure.place[0]) for figure in figures if figure.taken}
    left = [item for item in cells if id(item[0]) not in taken
            and _wanted_whole(item[0].text, min((w.confidence for line in item[2].lines for w in line.words), default=-1.0))]
    reader = other() if left and other is not None else None
    if reader is not None and hasattr(reader, "recognize_batch"):
        try:
            whole = _whole_cells(engine, reader, left)
        except (OcrUnavailable, OSError, ValueError):
            whole = []
        for cell, line, confidence, text, second_confidence in whole:
            figures = [figure for figure in figures if figure.place[0] is not cell]
            figures.append(Figure(cell.text, confidence, None, (cell, line, None), text, round(second_confidence, 2), True))
    flags = []
    for figure in figures:
        if figure.second is None:
            continue
        cell, line, word = figure.place
        second = figure.second if word is None else " ".join(figure.second if w is word else w.text for w in line.words)
        cell.readings = [{"model": engine.lang, "text": cell.text, "confidence": figure.confidence},
                         {"model": engine.lang, "text": second, "confidence": figure.second_confidence}]
        if figure.taken:
            cell.text = line.text = second
            if word is not None:
                word.text = figure.second
        for holder, flag in ((cell.flags, "number_read_again" if figure.taken else "number_disagreement"),
                             (flags, "numbers_from_second_reading" if figure.taken else "number_disagreement")):
            if flag not in holder:
                holder.append(flag)
    return flags
