"""Short pieces of text that no line of a scanned page covers: a figure alone in its column, a page number, one word.

Tesseract's page layout can leave such a piece out at one size or angle of the page and find it at another. The other recovery
steps look for whole missing lines of Hebrew (``ocrsparse``, ``ocrpixel``, ``ocrlines``, ``ocrfragments``). This one looks at what
is left of the page's ink when everything read is painted out:

- **Spots** (``find``): marks as high as the page's own words, next to each other in a row, with paper around them. Rules and
  frames are taken out first, worn ones too, and faint print is judged by the page's own ink. A doubtful word whose box holds
  more letters than the word covers nothing: Tesseract takes a frame with a label and a figure for one letter. Large or solid
  marks, printed codes, marks on the page's rim and pieces of a word already read are no spots.
- **Reading** (``read``): each spot is cut out, brought to a good size and contrast and read at two sizes; all of a page
  together. A reading counts only when both agree and are sure, and a figure only when the number model reads the same figure.
  For a detached Hebrew list label the number model can retry the digit without the printed dot.
- **Place** (``place``, ``into_rows``): between its neighbours of the column when Tesseract read the column by itself, else in
  the line of its row.
- What looks like text and is not read surely is reported, not dropped.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field, replace
from itertools import accumulate
from math import ceil, floor
import re
from statistics import median

from PIL import Image, ImageDraw, ImageFilter, ImageOps

from heocr.ocr.regions import INK_LEVEL, paper_level, text_marks
from heocr.ocr.tesseract import OcrLine, OcrResult, OcrUnavailable, OcrWord
from heocr.pdf.ocrtables import _runs
from heocr.pdf.perspective import _outlines

GLYPH = 20  # px: spots are looked for on a copy whose words are this high
MIN_WORDS = 5  # fewer words read: their height is measured on the page's ink instead
MIN_HEIGHT, MAX_HEIGHT = .004, .06  # of the page: words smaller or larger than this are no measure
INK_SHARE = .22  # a mark is darker than the paper by this share of what the page's own words are
MIN_CONTRAST = 8  # grey levels: less than this between paper and mark, and the page has nothing to find
LETTER_GAP = .7  # word heights between two marks of one spot, at most
NEAR = 1.5  # word heights: a figure and an unread spot this close in a row may be one number
LEADER_DOTS = 4  # this many more slight marks beside one in its row: a dotted line
SOLID = .85  # of its box is ink: a block or a bar, not a letter
FRAME = .25  # of the band around a spot is ink: a heavy frame or a picture, not text on paper
PATTERN = .1  # the same of a band a line wide, without rules and frames: a code or a pattern
RIM = .012  # of the page's width and height
PIECE_GAP = .25  # word heights from a word that was read: a piece of that word
LABEL_GAP, LABEL_GAP_IN_COLUMN = 2, 5  # word heights between a list's number and its text, at most
MAX_RUNS = 2000  # strokes long enough to be a piece of a rule
MAX_MARKS, MAX_SLIGHT, MAX_SPOTS = 600, 3000, 150  # more than this on a page: not a few pieces left out of a page that was read
READ_SIZES = ((34, .25), (46, .12))  # the page's words this many pixels high, with this much of the page around the spot
READ_DPI = 300
LINE_PSM, WORD_PSM = 7, 8
SURE_FIGURE, SURE_TWICE, SURE_WORD, SURE_LETTER = 85, 75, 80, 85  # confidence
OPEN = .5  # of its box is ink, at most: what one sure reading takes for a word; a code or a pattern is fuller
CROWD = 3  # pieces of ink this near a fuller spot: a pattern
STROKE = .7  # of its box is ink: a 1 this full may be an upright stroke
STROKES = "ויןםסxXoOlI"  # letters that a stroke, a ring, a square or a star is read as
ROOMY_SURE = 70  # a word less sure than this may be no word at all
DOUBT = 60  # a reading this sure says that a spot is text, not what it says
_LETTERS = re.compile(r"[0-9A-Za-z\u05d0-\u05ea]")
_FIGURES = re.compile(r"\d+(?:[.,:/]\d+)*")
_LETTER = re.compile("[A-Za-z\u05d0-\u05ea]")


@dataclass
class Spot:
    bbox: list  # page pixels
    area: int  # pixels of ink, on the small copy
    marks: int = 1  # as high as a letter
    height: float = 0.0  # of the page's words
    solid: float = 0.0  # ink as a share of the box


@dataclass
class Found:
    spots: list = field(default_factory=list)
    rules: list = field(default_factory=list)  # boxes of rules and frames, page pixels
    junk: list = field(default_factory=list)  # words read that are none: their boxes hold text that was not read


def word_height(gray, result) -> float | None:
    """How high the page's words are, in pixels: by the words read, or by its ink when it has few."""
    heights = [word.bbox[3] - word.bbox[1] for line in result.lines for word in line.words
               if len(word.text) > 1 and word.bbox[3] > word.bbox[1]]
    if len(heights) >= MIN_WORDS:
        return median(heights)
    marks = text_marks(gray)
    return 1.1 * median(marks) if marks else None


def _ink_level(small, words, paper) -> float:
    """How dark the page's own words are: thin or grey print is judged by its own ink. Without words, black."""
    levels = []
    for x0, y0, x1, y1 in words:
        box = (max(0, floor(x0)), max(0, floor(y0)), min(small.width, ceil(x1)), min(small.height, ceil(y1)))
        if box[2] > box[0] and box[3] > box[1]:
            need = .05 * (box[2] - box[0]) * (box[3] - box[1])
            levels.append(next(level for level, count in enumerate(accumulate(small.crop(box).histogram())) if count >= need))
    return median(levels) if levels else 0


def _join(box, other) -> list:
    return [min(box[0], other[0]), min(box[1], other[1]), max(box[2], other[2]), max(box[3], other[3])]


def _rows(marks, height) -> list[Spot]:
    """Marks next to each other in a row, less than about a letter's width apart, put together."""
    groups: list[Spot] = []
    for box, area in sorted(marks):
        group = Spot(list(box), area, 1)
        for other in [g for g in groups if max(g.bbox[0], group.bbox[0]) - min(g.bbox[2], group.bbox[2]) <= LETTER_GAP * height
                      and _beside(g.bbox, group.bbox) >= .4]:
            group = Spot(_join(group.bbox, other.bbox), group.area + other.area, group.marks + other.marks)
            groups.remove(other)
        groups.append(group)
    return groups


def _beside(a, b) -> float:
    """How much of the lower of two boxes is level with the other."""
    return (min(a[3], b[3]) - max(a[1], b[1])) / max(1e-6, min(a[3] - a[1], b[3] - b[1]))


def _add_slight(groups, slight, height) -> None:
    """Give points, commas, a yod and pieces of a broken letter to the group they stand in or at. A row of leader dots stays out."""
    cores = [list(group.bbox) for group in groups]
    for box, area in slight:
        x0, y0, x1, y1 = box
        for group, core in zip(groups, cores):
            if (core[0] - .35 * height <= x1 and x0 <= core[2] + .35 * height
                    and core[1] - .3 * height <= y0 and y1 <= core[3] + .3 * height):
                dots = sum(1 for other, _ in slight if other is not box and abs(other[1] - y0) <= .2 * height
                           and abs(other[0] - x0) <= 2 * height)
                if dots < LEADER_DOTS or core[0] <= x0 and x1 <= core[2]:
                    group.bbox = _join(group.bbox, box)
                    group.area += area
                break


def _vast(word, height) -> bool:
    """Whether the box is far too wide for the word, or as high as two rows."""
    x0, y0, x1, y1 = word.bbox
    return x1 - x0 > (1.3 * len(word.text) + 1) * height or y1 - y0 > 2.5 * height


def _doubtful(word, height) -> bool:
    """Whether a word is unsure and its box is large for it."""
    return word.confidence < ROOMY_SURE and (word.bbox[3] - word.bbox[1] > 1.7 * height or _vast(word, height))


def _inside(box, other) -> bool:
    """Whether the middle of ``box`` is in ``other``."""
    return other[0] <= (box[0] + box[2]) / 2 <= other[2] and other[1] <= (box[1] + box[3]) / 2 <= other[3]


def _rules(mask, piece, gap, least) -> list[tuple[int, int, int, int]]:
    """The rules along the rows of a mask, worn ones too: pieces at least ``piece`` long on one row or the next, at most ``gap``
    apart and at least ``least`` from end to end, most of it ink. As (first row, last row, start, end)."""
    chains: list[list[int]] = []  # first row, last row, start, end, ink
    runs = _runs(mask.tobytes(), *mask.size, max(4, round(piece)))
    if len(runs) > MAX_RUNS:  # a picture
        runs = [run for run in runs if run[2] - run[1] >= least][:MAX_RUNS]
    for y, start, end in sorted(runs, key=lambda run: (run[1], run[0])):
        chain = next((c for c in chains if c[0] - 1 <= y <= c[1] + 1 and start - c[3] <= gap and c[1] - c[0] <= 3), None)
        if chain is None:
            chains.append([y, y, start, end, end - start])
        else:
            chain[4] += max(0, end - max(start, chain[3]))
            chain[:4] = min(chain[0], y), max(chain[1], y), chain[2], max(chain[3], end)
    return [(top, bottom, start, end) for top, bottom, start, end, ink in chains
            if end - start >= least and ink >= .7 * (end - start)]


def _long_runs(mask, across, down) -> list[tuple[int, int, int, int]]:
    """The boxes of the mask's unbroken rows of ink at least ``across`` long, and columns at least ``down``."""
    turned = mask.transpose(Image.Transpose.TRANSPOSE)
    return ([(x0, y, x1, y + 1) for y, x0, x1 in _runs(mask.tobytes(), *mask.size, max(8, round(across)))]
            + [(x, y0, x + 1, y1) for x, y0, y1 in _runs(turned.tobytes(), *turned.size, max(8, round(down)))])


def _paint_rules(mask, rules) -> None:
    draw = ImageDraw.Draw(mask)
    for x0, y0, x1, y1 in rules:
        wide, high = (0, 1) if x1 - x0 > y1 - y0 else (1, 0)  # its ragged edges too
        draw.rectangle((x0 - wide, y0 - high, x1 - 1 + wide, y1 - 1 + high), fill=255)


def _without_rules(mask, height) -> list[tuple[int, int, int, int]]:
    """Take the rules and frames out of the mask, so that what touches them stands by itself. Returns their boxes."""
    rules = [(x0, y0, x1, y1 + 1) for y0, y1, x0, x1 in _rules(mask, height, .6 * height, 3 * height)]
    rules += [(x0, y0, x1 + 1, y1) for x0, x1, y0, y1 in _rules(mask.transpose(Image.Transpose.TRANSPOSE), .5 * height, .5 * height, 1.8 * height)]
    _paint_rules(mask, rules)
    return rules


def _ink_around(mask, box, band) -> float:
    """How much of the band around a box is ink."""
    x0, y0, x1, y1 = box
    around = (max(0, x0 - band), max(0, y0 - band), min(mask.width, x1 + band), min(mask.height, y1 + band))
    room = (around[2] - around[0]) * (around[3] - around[1]) - (x1 - x0) * (y1 - y0)
    return (mask.crop(around).histogram()[0] - mask.crop(box).histogram()[0]) / max(1, room)


def find(gray, result, tables=(), typical=None) -> Found:
    """The spots of a grey page, in its pixels. ``tables``: boxes (pixels) that are read in another way. ``typical``: how high
    the page's words are, when that is known."""
    typical = typical or word_height(gray, result)
    if typical is None or not MIN_HEIGHT * gray.height <= typical <= MAX_HEIGHT * gray.height:
        return Found()
    factor = min(1.0, GLYPH / typical)
    size = (max(1, round(gray.width * factor)), max(1, round(gray.height * factor)))
    small = gray if factor == 1 else gray.resize(size, Image.Resampling.BOX)
    fx, fy = small.width / gray.width, small.height / gray.height
    height = typical * fy

    def scaled(box):
        return box[0] * fx, box[1] * fy, box[2] * fx, box[3] * fy

    words = [word for line in result.lines for word in line.words]
    doubtful = [word for word in words if _doubtful(word, typical)]
    read = [scaled(word.bbox) for word in words if word not in doubtful]
    paper = paper_level(small)
    cut = paper - INK_SHARE * (paper - _ink_level(small, read, paper))
    if paper - cut < MIN_CONTRAST:
        return Found()
    mask = small.point(lambda level: 0 if level < cut else 255)
    pad = max(1, round(.12 * height))

    def paint(image, boxes) -> None:
        draw = ImageDraw.Draw(image)
        for x0, y0, x1, y1 in boxes:
            draw.rectangle((floor(x0) - pad, floor(y0) - pad, ceil(x1) + pad, ceil(y1) + pad), fill=255)

    paint(mask, [*read, *map(scaled, tables)])
    whole = mask.copy()
    rules = _without_rules(mask, height)
    marks, slight = [], []
    for outline in _outlines(mask):
        xs, ys = [x for x, _ in outline], [y for _, y in outline]
        box = (min(xs), min(ys), max(xs) + 1, max(ys) + 1)
        area = sum(end[0] - start[0] + 1 for start, end in zip(outline[::2], outline[1::2]))
        if area > 2 and box[3] - box[1] <= 1.6 * height and box[2] - box[0] <= 3 * height:
            (marks if box[3] - box[1] >= .4 * height else slight).append((box, area))
    if len(marks) > MAX_MARKS:  # a picture, or a page that was hardly read: other steps report it
        return Found()
    # A doubtful word whose box holds more letters than the word says nothing about them: a frame with a label and a figure
    # taken for one letter, or the figures of several rows. Any other one counts as read.
    def is_junk(word) -> bool:
        inside = sum(1 for box, _ in marks if _inside(box, scaled(word.bbox)))
        letters = len(_LETTERS.findall(word.text))
        return inside >= max(2, letters) if _vast(word, typical) else inside > letters + 1

    junk = [word for word in doubtful if is_junk(word)]
    kept = [scaled(word.bbox) for word in doubtful if word not in junk]
    paint(whole, kept)
    bare = whole.copy()  # without the rules of tables and forms; the edges of a printed code are short or broken
    _paint_rules(bare, [rule for rule in rules if max(rule[2] - rule[0], rule[3] - rule[1]) >= 5 * height])
    _paint_rules(bare, _long_runs(bare, 2 * height, 1.5 * height))
    read += kept
    marks, slight = ([mark for mark in part if not any(_inside(mark[0], box) for box in kept)] for part in (marks, slight))
    groups = _rows(marks, height)
    if len(slight) <= MAX_SLIGHT:
        _add_slight(groups, slight, height)
    spots = []
    for group in groups:
        x0, y0, x1, y1 = group.bbox
        w, h = x1 - x0, y1 - y0
        solid = group.area / (w * h)
        if not .5 * height <= h <= 1.9 * height or solid > (SOLID if w > .3 * height else STROKE):
            continue  # too high or low for text, a block, a stroke
        if min(x0 / small.width, y0 / small.height, 1 - x1 / small.width, 1 - y1 / small.height) < RIM:
            continue
        if any(_beside(other, group.bbox) >= .4 and max(other[0] - x1, x0 - other[2]) < PIECE_GAP * height for other in read):
            continue  # a piece of a word that was read
        band = max(3, round(.35 * height))
        if _ink_around(whole, group.bbox, band) > FRAME or _ink_around(bare, group.bbox, round(1.3 * height)) > PATTERN:
            continue
        if solid >= OPEN and sum(1 for box, _ in [*marks, *slight] if not (x0 <= box[0] and box[2] <= x1 and y0 <= box[1] and box[3] <= y1)
                                 and box[0] < x1 + band and box[2] > x0 - band and box[1] < y1 + band and box[3] > y0 - band) >= CROWD:
            continue
        spots.append(Spot([floor(x0 / fx), floor(y0 / fy), min(gray.width, ceil(x1 / fx)), min(gray.height, ceil(y1 / fy))],
                          group.area, group.marks, typical, solid))
    if len(spots) > MAX_SPOTS:
        return Found()
    return Found(spots, [(x0 / fx, y0 / fy, x1 / fx, y1 / fy) for x0, y0, x1, y1 in rules], junk)


def _strong(crop, paper):
    """The cut-out with its ink black and its paper white: faint print reads better."""
    need = .02 * crop.width * crop.height
    ink = next(level for level, count in enumerate(accumulate(crop.histogram())) if count >= need)
    span = max(1, paper - 6 - ink)
    return crop.point(lambda level: max(0, min(255, round((level - ink) * 255 / span))))


def _crop(gray, spot, height, margin, paper):
    """The spot on its paper, with the page's words ``height`` pixels high; the image, its origin and its scale on the page."""
    x0, y0, x1, y1 = spot.bbox
    pad = round(margin * spot.height)
    box = (max(0, x0 - pad), max(0, y0 - pad), min(gray.width, x1 + pad), min(gray.height, y1 + pad))
    scale = height / spot.height
    crop = gray.crop(box)
    crop = crop.resize((max(8, round(crop.width * scale)), max(8, round(crop.height * scale))), Image.Resampling.BICUBIC)
    crop = _strong(crop.filter(ImageFilter.GaussianBlur(1)), paper)
    border = round(.6 * height)
    return ImageOps.expand(crop, border=border, fill=255), (box[0] - border / scale, box[1] - border / scale), scale


def _readings(engine, images, psm) -> list:
    """One ``OcrResult`` for each image."""
    if not images:
        return []
    try:
        return engine.recognize_batch(images, READ_DPI, psm=psm)
    except OcrUnavailable:
        return [engine.recognize(image, dpi=READ_DPI, psm=psm) for image in images]


def _said(result) -> tuple[str, float]:
    """A reading's text and its least sure word."""
    words = [word for line in result.lines for word in line.words]
    return " ".join(word.text for word in words), min((word.confidence for word in words), default=-1)


def _figure(text) -> str:
    """The figure a reading is, without the marks around it; empty for anything else."""
    if _LETTER.search(text) or not re.search(r"\d", text):
        return ""
    figure = re.sub(r"[^\d.,:/%-]", "", text).strip(".,:/")
    return figure.strip("-") if figure[0] == figure[-1] == "-" else figure  # "- 7 -" is a page number, "-7" is below nought


def sure_text(spot, main, numbers) -> str | None:
    """What a spot says, when its readings settle it. ``main``: (text, confidence) of the page's model at two sizes and as one
    word; ``numbers``: of the number model at two sizes, empty when there is none."""
    (first, sure1), (second, sure2) = main[:2]
    said = [_figure(text) for text, _ in main]
    if any(said) and not _LETTER.search(first + second):
        # The page's model guesses figures, and can read a 6 as 0 twice and be sure of it: the number model has to agree.
        if len(numbers) < 2:
            return None
        (one, sure_one), (two, sure_two) = [(_figure(text), sure) for text, sure in numbers[:2]]
        figure = None
        if one and one == two and min(sure_one, sure_two) >= SURE_TWICE:
            figure = one if any(a == one and sure >= SURE_FIGURE for a, (_, sure) in zip(said, main)) else None
        elif said[0] and said[0] == said[1] and min(sure1, sure2) >= SURE_FIGURE:
            for (a, sure_a), (b, sure_b) in (((one, sure_one), (two, sure_two)), ((two, sure_two), (one, sure_one))):
                if a == said[0] and sure_a >= SURE_FIGURE and (not b or sure_b < SURE_FIGURE):
                    figure = a
        if figure == "1" and spot.solid > STROKE:  # an upright stroke looks like a 1
            return None
        dressed = first == second and said[0] == figure and re.fullmatch(r"[₪$€(]? ?[\d.,:/%-]+ ?[₪$€)]?", first)
        return first if dressed else figure
    if not first or first != second or min(sure1, sure2) < SURE_WORD:
        return None
    figures = _FIGURES.findall(first)
    if figures and not any(set(figures) <= set(_FIGURES.findall(text)) for text, _ in numbers):
        return None  # words with figures among them: these have to be the number model's too
    first = " ".join(token for token in first.split() if token != "₪")  # beside a word, it is a mark the model makes of dirt
    letters = "".join(_LETTERS.findall(first))
    if len(letters) < 2:  # dirt, a tick box and a small picture read as one letter or sign
        alone = (letters and letters not in STROKES and spot.marks == 1
                 and all(text == first and sure >= SURE_LETTER for text, sure in main))
        return first if alone else None
    return first


def looks_like_text(spot, said) -> bool:
    """Whether readings that do not settle a spot say that it is text: two of them agree, two see a figure, or one is sure of
    a word. Small pictures and codes get different signs and letters from each reading."""
    letters = Counter("".join(_LETTERS.findall(text)) for text, _ in said)
    sure = {}
    for text, confidence in said:
        key = "".join(_LETTERS.findall(text))
        sure[key] = max(confidence, sure.get(key, -1))
    return (any(count > 1 and sure[key] >= DOUBT and (len(key) > 1 or key.isdigit()) for key, count in letters.items())
            or sum(1 for text, confidence in said if re.search(r"\d", text) and confidence >= .7 * DOUBT) > 1
            or spot.solid < OPEN and any(len(key) > 1 and confidence >= DOUBT for key, confidence in sure.items()))


def read(engine, numbers, gray, spots, *, list_lines=(), in_column=False, stop=lambda: False) -> list[OcrLine | bool]:
    """Each spot read by itself: a line when its readings settle it; else whether they look like text at all.
    ``numbers()`` gives the number model. ``in_column``: the picture holds one column of its page and nothing else."""
    paper = paper_level(gray)
    cuts = [[_crop(gray, spot, height, margin, paper) for height, margin in READ_SIZES] for spot in spots]
    images = [cut[0] for pair in cuts for cut in pair]
    results = _readings(engine, images, LINE_PSM)
    words = _readings(engine, images[::2], WORD_PSM)
    main = [[_said(results[2 * i]), _said(results[2 * i + 1]), _said(words[i])] for i in range(len(spots))]
    figures = [i for i, said in enumerate(main) if any(re.search(r"\d", text) for text, _ in said)]
    second = {}
    model = numbers() if figures else None
    if model is not None and model is not engine:
        try:
            again = _readings(model, [cut[0] for i in figures for cut in cuts[i]], LINE_PSM)
        except OcrUnavailable:  # the figures stay unsettled; the words do not depend on it
            figures, again = [], []
        second = {i: [_said(again[2 * k]), _said(again[2 * k + 1])] for k, i in enumerate(figures)}
    lines = []
    for i, spot in enumerate(spots):
        text = sure_text(spot, main[i], second.get(i, ()))
        if text is None:
            lines.append(looks_like_text(spot, [*main[i], *second.get(i, ())]))
            continue
        box = [float(v) for v in spot.bbox]
        own = [word for line in results[2 * i].lines for word in line.words]
        if len(own) > 1 and " ".join(word.text for word in own) == text:
            _, (left, top), scale = cuts[i][0]
            placed = [OcrWord(word.text, [min(max(v / scale + (left, top)[k % 2], box[k % 2]), box[2 + k % 2]) for k, v in enumerate(word.bbox)],
                              word.confidence) for word in own]
        else:
            placed = [OcrWord(text, box, min(main[i][0][1], main[i][1][1]) if main[i][0][0] == text else main[i][1][1])]
        lines.append(OcrLine(text, box, [word.confidence for word in placed], ("heocr-spot", str(i)), placed))
    if list_lines and second and any(line is True for line in lines):
        _list_labels(gray, model, list_lines, spots, lines, main, second, stop, in_column)
    return lines


def _beside_hebrew(lines, box, height, in_column=False):
    """A detached label must be just to the right of the first Hebrew word. In a column by itself any text will do, a date too: no
    other column's figures can stand there."""
    before, after = _row_neighbour(lines, box, height, True)
    if before is not None or after is None:
        return False
    line = lines[after]
    if in_column:
        return 0 < box[0] - line.bbox[2] <= LABEL_GAP_IN_COLUMN * height
    return (0 < box[0] - line.bbox[2] <= LABEL_GAP * height
            and re.match("[א-ת]{2}", line.text) is not None)


def _digit_cut(gray, spot):
    """Require a separate low dot on the left. Only the numeral goes to the number reader."""
    crop = gray.crop(spot.bbox)
    ink = crop.point(lambda v: 255 if v < INK_LEVEL else 0)
    columns, _ = ink.getprojection()
    runs = list(re.finditer(b"\x01+", bytes(columns)))
    if len(runs) != 2:
        return None
    dot, digit = runs
    h = crop.height
    mark = ink.crop((0, 0, dot.end(), h)).getbbox()
    if (mark is None or mark[1] < .65 * h or not .06 * h <= dot.end() - dot.start() <= .3 * h
            or not .06 * h <= mark[3] - mark[1] <= .3 * h
            or not .25 * h <= digit.end() - digit.start() <= .9 * h):
        return None
    return crop.crop((digit.start(), 0, crop.width, h))


def _list_labels(gray, model, lines, spots, found, main, second, stop, in_column=False):
    """Recheck a rejected list number without its dot. Never infer a digit from position."""
    anchors = [(line.bbox, int(line.text[0])) for line in lines
               if re.match(r"[1-9]\. [א-ת]", line.text) and line.words
               and line.words[0].text == line.text[:2] and line.words[0].confidence >= SURE_FIGURE]
    if in_column:  # numbers before a date or an amount too
        first = [max(line.words, key=lambda word: word.bbox[2]) for line in lines if line.words]
        anchors = [(word.bbox, int(word.text.strip("."))) for word in first
                   if re.fullmatch(r"\.[1-9]|[1-9]\.", word.text) and word.confidence >= SURE_FIGURE]
    for spot, label in zip(spots, found):
        if (isinstance(label, OcrLine) and re.fullmatch(r"\.[1-9]|[1-9]\.", label.text)
                and _beside_hebrew(lines, spot.bbox, spot.height, in_column)):
            anchors.append((spot.bbox, int(label.text.strip("."))))
    if not anchors:
        return
    # Resolve only against prior, independent evidence. A recovered label
    # cannot license a second recovery farther down the list.
    pending, cuts = [], []
    for i, spot in enumerate(spots):
        if found[i] is not True or i not in second or spot.marks != 1 or spot.solid >= OPEN:
            continue
        x, y, right, bottom = spot.bbox
        if not in_column and x < .7 * gray.width or not _beside_hebrew(lines, spot.bbox, spot.height, in_column):
            continue
        # Page model at both sizes and as one word. No competing numeral
        # may appear in either of the original number-model readings.
        digit = main[i][0][0].strip(".")
        if (not re.fullmatch("[1-9]", digit)
                or not all(t in (digit, "." + digit, digit + ".") and score >= DOUBT for t, score in main[i])
                or sum("." in t for t, _ in main[i]) < 2
                or any(re.search(r"\d", t) and _figure(t) != digit for t, _ in second[i])):
            continue
        if not any(abs(box[2] - right) <= .5 * spot.height
                   and ((0 < y - box[3] <= gray.height / 4 and n + 1 == int(digit))
                        or (0 < box[1] - bottom <= gray.height / 4 and n - 1 == int(digit)))
                   for box, n in anchors):
            continue
        crop = _digit_cut(gray, spot)
        if crop is None:
            continue
        pending.append((i, digit))
        for height, _ in READ_SIZES:
            size = (round(crop.width * height / crop.height), height)
            cuts.append(ImageOps.expand(crop.resize(size), border=height // 2, fill=255))
    if not cuts or stop():
        return
    try:
        readings = _readings(model, cuts, LINE_PSM)
    except OcrUnavailable:
        return
    if len(readings) != len(cuts) or stop():
        return
    for k, (i, digit) in enumerate(pending):
        votes = [_said(r) for r in readings[2 * k:2 * k + 2]]
        if all(t == digit and score >= SURE_TWICE for t, score in votes):
            box = spots[i].bbox
            word = OcrWord(digit + ".", box, min(score for _, score in votes))
            found[i] = OcrLine(word.text, box, [word.confidence], ("heocr-spot", str(i)), [word])


def _across(a, b) -> float:
    return min(a[2], b[2]) - max(a[0], b[0])


def _same_row(a, b) -> bool:
    return min(a[3], b[3]) - max(a[1], b[1]) >= .5 * min(a[3] - a[1], b[3] - b[1])


def _row_neighbour(lines, box, height, rtl):
    """The index of the line before ``box`` in its row, and of the line after it."""
    before = after = None
    for i, line in enumerate(lines):
        if not _same_row(line.bbox, box) or line.bbox[3] - line.bbox[1] > 4 * height:  # a long line at a slight angle has a high box
            continue
        right = line.bbox[0] + line.bbox[2] > box[0] + box[2]
        gap = line.bbox[0] - box[2] if right else box[0] - line.bbox[2]
        if right == rtl:
            before = min(before or (gap, i), (gap, i))
        else:
            after = min(after or (gap, i), (gap, i))
    return before and before[1], after and after[1]


def _short(other, box, height) -> bool:
    """Whether ``other`` is the box of a short line in the column of ``box``."""
    width = other[2] - other[0]
    return width <= max(2 * (box[2] - box[0]), 6 * height) and _across(other, box) >= .5 * min(width, box[2] - box[0])


def _column_neighbour(lines, box, height):
    """The indices of the short lines right above and below ``box`` in its column. A line that is None is passed over."""
    above = below = None
    for i, line in enumerate(lines):
        if line is None or not _short(line.bbox, box, height) or _same_row(line.bbox, box):
            continue
        _, top, _, bottom = line.bbox
        if top + bottom < box[1] + box[3]:
            if box[1] - bottom <= 5 * height:
                above = min(above or (box[1] - bottom, i), (box[1] - bottom, i))
        elif top - box[3] <= 5 * height:
            below = min(below or (top - box[3], i), (top - box[3], i))
    return above and above[1], below and below[1]


def place(lines, line, height, rtl=True, own=None) -> OcrLine | None:
    """Put a line read by itself among ``lines`` (in place), where it belongs in the reading order. Returns the line of its row
    that it was put beside, if any. ``own``: the ids of the lines the page's reading had, when others were put among them
    already."""
    box = line.bbox
    before, after = _row_neighbour(lines, box, height, rtl)
    if after is not None and _inside(box, lines[after].bbox) and not (before is not None and _inside(box, lines[before].bbox)):
        before = None  # it stands in a gap of that line, not at the end of a line of the column before it

    def of_a_column(i) -> bool:  # Tesseract read the column by itself: two of its lines follow each other
        return i is not None and any(0 <= j < len(lines) and (own is None or id(lines[j]) in own) and _short(lines[j].bbox, box, height)
                                     and not _same_row(lines[i].bbox, lines[j].bbox) for j in (i - 1, i + 1))

    above, below = _column_neighbour([other if own is None or id(other) in own else None for other in lines], box, height)
    row = None
    if of_a_column(above):
        at, beside = above + 1, above
    elif of_a_column(below):
        at, beside = below, below
    elif before is not None:
        at, beside, row = before + 1, before, lines[before]
    elif after is not None:
        at, beside, row = after, after, lines[after]
    else:
        _, at = min(((other.bbox[1], i) for i, other in enumerate(lines) if other.bbox[1] >= box[3]), default=(0, len(lines)))
        beside = None
    if beside is not None:
        line.paragraph = lines[beside].paragraph
    lines.insert(at, line)
    return row


def into_rows(lines, rows, apart=(), rtl=True) -> list[OcrLine]:
    """The lines with those read by themselves joined to the line of their row (``rows``: pairs of such a line and its
    neighbour), except the lines whose id is in ``apart``: a table has them already."""
    joined: dict[int, OcrLine] = {}  # the id of a line -> the line it is part of now
    drop = set()
    for new, neighbour in rows:
        host, part = joined.get(id(neighbour), neighbour), joined.get(id(new), new)
        if host is part or {id(new), id(neighbour)} & set(apart) or host.text != " ".join(word.text for word in host.words):
            continue
        middle = sum(part.bbox[::2])
        at = sum(1 for word in host.words if (sum(word.bbox[::2]) > middle) == rtl)
        words = [*host.words[:at], *part.words, *host.words[at:]]
        whole = replace(host, text=" ".join(word.text for word in words), bbox=_join(host.bbox, part.bbox), words=words,
                        confidences=[word.confidence for word in words])
        for key in [key for key, line in joined.items() if line is host or line is part] + [id(neighbour), id(new)]:
            joined[key] = whole
        drop.add(id(new))
    return [joined.get(id(line), line) for line in lines if id(line) not in drop]


@dataclass
class Recovered:
    result: OcrResult  # the page's own when nothing was read
    rows: list = field(default_factory=list)  # (line read by itself, the line of its row it stands beside)
    added: list = field(default_factory=list)  # their texts
    unread: list = field(default_factory=list)  # boxes, page pixels


def recover(engine, numbers, gray, result, tables=(), rtl=True, stop=lambda: False, whole=(), *, places=None, typical=None,
            in_column=False) -> Recovered:
    """The page's reading with the short pieces of text it left out, each a line of its own, and those that could not be read.
    ``whole``: the ids of lines that keep all their words. ``typical``: as for ``find``. ``in_column``: as for ``read``."""
    seen = find(gray, result, tables, typical)
    spots = seen.spots
    if not spots or stop():
        return Recovered(result)
    try:
        list_lines = ()
        if rtl and getattr(engine, "lang", None) == "heocr_modern_measured":
            list_lines = [line for line in result.lines if id(line) not in whole]
        found = read(engine, numbers, _painted(gray, seen.rules), spots, list_lines=list_lines, in_column=in_column, stop=stop)
    except OcrUnavailable:
        return Recovered(result)
    height = spots[0].height
    # A piece of a date or an amount is worse than a gap: a figure stays unread when something unread, or a figure that was
    # read, is close beside it.
    unsettled = [spot.bbox for spot, line in zip(spots, found) if not isinstance(line, OcrLine)]
    figures = [word.bbox for line in result.lines for word in line.words if re.search(r"\d", word.text) and word not in seen.junk]

    def a_piece(spot) -> bool:
        return any(_beside(box, spot.bbox) >= .4 and max(box[0] - spot.bbox[2], spot.bbox[0] - box[2]) < gap * height
                   for boxes, gap in ((unsettled, NEAR), (figures, LETTER_GAP)) for box in boxes)

    while pieces := [i for i, line in enumerate(found) if isinstance(line, OcrLine) and re.search(r"\d", line.text) and a_piece(spots[i])]:
        for i in pieces:  # one after the other along the row
            found[i] = True
            unsettled.append(spots[i].bbox)
    settled = [spot.bbox for spot, line in zip(spots, found) if isinstance(line, OcrLine)]
    lines = [line for line in (line if id(line) in whole else _without_junk(line, settled, seen.junk) for line in result.lines)
             if line is not None]
    unread = [spot.bbox for spot, line in zip(spots, found) if line is True and (spot.marks > 1 or _aligned(lines, spot.bbox, height))
              or line is False and _among_figures(lines, spot.bbox, height)]
    added = sorted((line for line in found if isinstance(line, OcrLine)), key=lambda line: (line.bbox[1], -line.bbox[2]))
    if not added:
        return Recovered(result, unread=unread)
    own = {id(line) for line in lines}
    if places is None:
        rows = [(line, row) for line in added if (row := place(lines, line, height, rtl, own)) is not None]
    else:
        with places.lines([*lines, *added]):
            rows = [(line, row) for line in added if (row := place(lines, line, height, rtl, own)) is not None]
    return Recovered(OcrResult(lines, result.line_model_sha256), rows, [line.text for line in added], unread)


def _painted(gray, rules):
    """The page with its rules and frames painted over, for reading what stands at them."""
    if not rules:
        return gray
    out, paper = gray.copy(), paper_level(gray)
    draw = ImageDraw.Draw(out)
    for x0, y0, x1, y1 in rules:
        draw.rectangle((floor(x0) - 1, floor(y0) - 1, ceil(x1), ceil(y1)), fill=paper)
    return out


def _without_junk(line, settled, junk) -> OcrLine | None:
    """The line without the ``junk`` words that held a spot read now. The line itself when there are none, None when nothing is
    left."""
    words = [word for word in line.words if word not in junk or not any(_inside(box, word.bbox) for box in settled)]
    if len(words) == len(line.words):
        return line
    if not words:
        return None
    box = [f(word.bbox[k] for word in words) for f, k in ((min, 0), (min, 1), (max, 2), (max, 3))]
    return replace(line, text=" ".join(word.text for word in words), bbox=box, words=words, confidences=[word.confidence for word in words])


def _aligned(lines, box, height) -> bool:
    return any(i is not None for i in (*_row_neighbour(lines, box, height, True), *_column_neighbour(lines, box, height)))


def _among_figures(lines, box, height) -> bool:
    """Whether the column's next line above or below is a figure: what stands there is one too, read or not."""
    return any(i is not None and _figure(lines[i].text) for i in _column_neighbour(lines, box, height))
