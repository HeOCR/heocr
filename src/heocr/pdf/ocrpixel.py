"""Recover corroborated horizontal line bands from uncovered scan pixels."""

from __future__ import annotations

from dataclasses import replace
from itertools import accumulate, groupby
from math import ceil, floor
import re
from statistics import mean, median
from types import SimpleNamespace

import numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageFilter, ImageOps

from heocr.ocr.regions import paper_level
from heocr.ocr.tesseract import OcrResult, OcrUnavailable
from heocr.pdf.ocrsparse import LINE_PSM, _reading_slot
from heocr.pdf.ocrtables import _runs
from heocr.pdf.perspective import _outlines

MIN_UNCOVERED_INK = 0.72
SHADED_MIN_UNCOVERED_INK = 0.20
SHADE_PAPER_DELTA = 50
SHADE_MAX_SPREAD = 32
MAX_BANDS = 12
THUMBNAIL = 1300
BODY_MARGIN = 0.085
MIN_MEAN_CONFIDENCE = 77
MIN_LETTERS = 6  # Hebrew letters a strip of ink must read as to be a line of text
RUN_MARKS, RUN_LETTERS = 4, 3  # marks a row of ink needs to be read, and Hebrew letters it must read as to be reported
RAW_LINE = 13  # Tesseract's page mode for a cut that is one line
LETTERS_TO_MARKS = .4  # Hebrew letters a row reads as, at least, for each of its marks
MARK_PX = 32  # the height of a line on the copy of the page its rows are looked for on
WORD = 12  # of the height of a line: the widest mark, a word whose letters touch
RUN_GAP = 1.5  # of the height of a line: the widest space between two words of a row
LARGE = 4  # times the height of the page's lines: the largest title that is looked for
MAX_ROWS = 40  # rows of ink that are read on a page
LETTER = .3  # of the height of a line: ink that nowhere stands this high is no print but a row of dots, dashes or a rule
PALE = .65  # of the contrast of the page's print: paler ink shows through from the other side of the paper
LINE_READER_SURE = 0.80  # the line reader's confidence that takes a band Tesseract is unsure of (DEV, 12-10)
_HEBREW = re.compile(r"[\u05d0-\u05ea]")


def _intersects(a, b):
    return min(a[2], b[2]) > max(a[0], b[0]) and min(a[3], b[3]) > max(a[1], b[1])


def _foreground(gray, window):
    """How much darker each pixel is than the paper around it: the page closed by a square as wide as ``window``."""
    background = np.asarray(gray)
    if not background.size:
        return gray.copy()
    for darker in (np.maximum, np.minimum):
        for axis in (0, 1):  # a square is a row of columns
            background = _widest(background, window // 2, axis, darker)
    return ImageChops.subtract(Image.fromarray(background), gray)


def _widest(levels, reach, axis, pick):
    """``pick`` of every pixel and its neighbours up to ``reach`` away along ``axis``. The window is doubled until it is wide enough."""
    levels = np.moveaxis(np.pad(levels, [(reach, reach) if i == axis else (0, 0) for i in (0, 1)], mode="edge"), axis, 0)
    wide, full = 1, 2 * reach + 1
    while wide < full:
        step = min(wide, full - wide)
        levels = pick(levels[:-step], levels[step:])
        wide += step
    return np.ascontiguousarray(np.moveaxis(levels, 0, axis))


def _mask(gray, native, typical, *, preview_size=THUMBNAIL):
    thumb = gray.copy()
    thumb.thumbnail((preview_size, preview_size), Image.Resampling.LANCZOS)
    w, h = thumb.size
    sx, sy = w / gray.width, h / gray.height
    glyph = typical * sy
    foreground = _foreground(thumb, max(5, round(.38 * glyph) | 1))
    mask = foreground.point(lambda v: 0 if v >= 27 else 255)
    draw = ImageDraw.Draw(mask)
    # The original raster stays untouched. Rules and separators should not
    # connect glyph components or serve as text evidence for a proposal.
    horizontal = _runs(mask.tobytes(), w, h, max(12, round(7 * glyph)))
    turned = mask.transpose(Image.Transpose.TRANSPOSE)
    vertical = _runs(turned.tobytes(), h, w, max(12, round(6 * glyph)))
    for y, x0, x1 in horizontal:
        draw.line((x0, y, x1 - 1, y), fill=255)
    for x, y0, y1 in vertical:
        draw.line((x, y0, x, y1 - 1), fill=255)
    for line in native:
        x0, y0, x1, y1 = line.bbox
        draw.rectangle((floor(x0 * sx) - 1, floor(y0 * sy) - 1,
                        ceil(x1 * sx) + 1, ceil(y1 * sy) + 1), fill=255)
    return mask, sx, sy


def _glyphs(mask, height, margin=BODY_MARGIN, widest=1.5):
    boxes = []
    for outline in _outlines(mask):
        xs, ys = zip(*outline)
        x0, x1, y0, y1 = min(xs), max(xs) + 1, min(ys), max(ys) + 1
        if not margin * mask.height <= y0 < y1 <= (1 - margin) * mask.height:
            continue
        if .28 * height <= y1 - y0 <= 1.45 * height and 2 <= x1 - x0 <= widest * height:
            boxes.append((x0, y0, x1, y1))
    return boxes


def _bands(boxes, height, minimum_width):
    center = lambda b: (b[1] + b[3]) / 2
    rows = []
    for box in sorted(boxes, key=center):
        if not rows or center(box) - rows[-1][0] > .57 * height:
            rows.append((center(box), []))
        rows[-1][1].append(box)
    for _, row in rows:
        ordered = sorted(row)
        column = 0
        right = 0
        cuts = []
        for box in ordered:
            if box[0] - right > 2.1 * height:
                column += 1
            right = max(right, box[2])
            cuts.append((column, box))
        for _, component in groupby(cuts, key=lambda pair: pair[0]):
            run = [box for _, box in component]
            if len(run) < 8:
                continue
            x0, y0 = min(b[0] for b in run), min(b[1] for b in run)
            x1, y1 = max(b[2] for b in run), max(b[3] for b in run)
            if x1 - x0 < minimum_width or y1 - y0 > 1.55 * height:
                continue
            # A diagonal stamp can contribute a few glyphs to a row, but a
            # full candidate needs a common baseline at both ends.
            side = max(2, len(run) // 4)
            if abs(median(b[3] for b in run[:side]) - median(b[3] for b in run[-side:])) > .31 * height:
                continue
            yield x0, y0, x1, y1


def _read(engine, gray, box, dpi, paper, border, sure=None):
    x0, y0, x1, y1 = box
    crop = ImageOps.expand(gray.crop(box), border=border, fill=paper)
    result = engine.recognize(crop, dpi=dpi, psm=LINE_PSM)
    if len(result.lines) != 1:
        return None
    line, = result.lines
    if len(line.words) < 3 or len(_HEBREW.findall(line.text)) < MIN_LETTERS:
        return None
    if mean(word.confidence for word in line.words) < MIN_MEAN_CONFIDENCE and not (sure is not None and sure(crop)):
        return None
    def page_box(bounds):
        a, b, c, d = bounds
        return [max(x0, a + x0 - border), max(y0, b + y0 - border),
                min(x1, c + x0 - border), min(y1, d + y0 - border)]
    words = [replace(word, bbox=page_box(word.bbox)) for word in line.words]
    if any(w.bbox[0] >= w.bbox[2] or w.bbox[1] >= w.bbox[3] for w in words):
        return None
    return replace(line, bbox=page_box(line.bbox), words=words)


def _shaded(gray, box, paper):
    """Check the tight OCR box, since padding can cross the edge of a filled band."""
    x0, y0, x1, y1 = box
    if x1 - x0 < 3 or y1 <= y0:
        return False
    cuts = [x0 + (x1 - x0) * i // 3 for i in range(4)]
    tones = []
    for left, right in zip(cuts, cuts[1:]):
        histogram = gray.crop((left, y0, right, y1)).histogram()
        target = ceil(.8 * (right - left) * (y1 - y0))
        tones.append(next(value for value, count in enumerate(accumulate(histogram)) if count >= target))
    return max(tones) <= paper - SHADE_PAPER_DELTA and max(tones) - min(tones) <= SHADE_MAX_SPREAD


def recover_pixel_lines(engine, gray, result, scale, outside_share, stop=lambda: False, *, short=True, line_reader=None):
    """Add new lines without re-reading or replacing the native text.

    A band that Tesseract reads with low confidence (pointed or cantillated print, for one) is still taken as a line
    when ``line_reader`` (the document's line reader, which reads every line of the page afterwards) reads it surely:
    at least ``LINE_READER_SURE``, with as many Hebrew letters as Tesseract's reading needs."""
    sure, vouched = None, {}
    if line_reader is not None:
        def sure(_crop):
            # The line reader reads the band itself once (a tight grey crop, as it reads every line); it gives the
            # same reading each time, so Tesseract's two framings are not asked to agree when it vouches.
            if "band" not in vouched:
                try:
                    reading = line_reader.read_many([gray.crop(vouched["box"])])[0]
                except Exception:  # a reader failure leaves Tesseract's gate as it was
                    reading = None
                vouched["band"] = (reading is not None and reading.confidence is not None
                                   and reading.confidence >= LINE_READER_SURE and len(_HEBREW.findall(reading.text)) >= MIN_LETTERS)
            return vouched["band"]
    native = result.lines
    shaded_only = outside_share < MIN_UNCOVERED_INK
    eligible = outside_share >= SHADED_MIN_UNCOVERED_INK if shaded_only else short
    if engine.psm != 3 or not eligible or len(native) < 2 or stop():
        return result
    typical = median(line.bbox[3] - line.bbox[1] for line in native)
    if not .005 * gray.height <= typical <= .06 * gray.height:
        return result
    mask, sx, sy = _mask(gray, native, typical)
    if mask.histogram()[0] > .24 * mask.width * mask.height:
        return result
    proposals = []
    for a, b, c, d in _bands(_glyphs(mask, typical * sy), typical * sy, .15 * mask.width):
        box = (max(0, floor(a / sx) - 3), max(0, floor(b / sy - .16 * typical)),
               min(gray.width, ceil(c / sx) + 3), min(gray.height, ceil(d / sy + .16 * typical)))
        if any(_intersects(box, line.bbox) for line in native):
            continue
        slot = _reading_slot(box, native, gray.width, typical, edge_share=.09)
        if slot is not None:
            proposals.append((-(box[2] - box[0]), box, slot))
    if not proposals:
        return result

    insertions = {}
    accepted = []
    dpi = round(scale * 72)
    paper = 255
    page_paper = None
    for _, box, (index, paragraph) in sorted(proposals)[:MAX_BANDS]:
        if stop():
            break
        if any(_intersects(box, line.bbox) for line in accepted):
            continue
        vouched.clear()
        vouched["box"] = box
        try:
            a, b, c, d = box
            foreground = _foreground(gray.crop(box), min(25, max(5, round(.38 * typical) | 1)))
            flattened = foreground.point(lambda v: max(0, 255 - 3 * max(0, v - 17)))
            first = _read(engine, flattened, (0, 0, c - a, d - b), dpi, paper, border=10, sure=sure)
            confirm = (_read(engine, flattened, (0, 0, c - a, d - b), dpi, paper, border=20, sure=sure)
                       if first and not stop() else None)
        except OcrUnavailable:
            continue
        # Tesseract's two framings agree, or, where it was unsure, the line reader read the band surely.
        by_reader = bool(vouched.get("band"))
        agree = first and confirm and (first.text.split() == confirm.text.split() or by_reader)
        if agree:
            offset = lambda xyxy: [v + (a, b)[i % 2] for i, v in enumerate(xyxy)]
            line = replace(first, paragraph=paragraph, bbox=offset(first.bbox),
                           words=[replace(w, bbox=offset(w.bbox)) for w in first.words])
            accepted.append(line)
            if shaded_only and not by_reader:  # a line the line reader reads surely needs no shading
                if page_paper is None:
                    page_paper = paper_level(gray)
                if not _shaded(gray, line.bbox, page_paper):
                    continue
            insertions.setdefault(index, []).append(line)
    if not insertions:
        return result
    lines = []
    for i, line in enumerate(native):
        lines.extend(sorted(insertions.get(i, ()), key=lambda extra: extra.bbox[1]))
        lines.append(line)
    lines.extend(sorted(insertions.get(len(native), ()), key=lambda extra: extra.bbox[1]))
    return OcrResult(lines)



def ink_rows(gray, lines, boxes) -> list[tuple[list[float], int]]:
    """The boxes, and the numbers of marks, of rows of marks as high as letters that no line of ``lines`` and none of ``boxes`` (tables, places already
    reported) covers: whole lines, the rest of a line of which a part was read, and titles in letters up to ``LARGE`` times the
    height of the page's lines. Ink much paler than the page's print is left out: it shows through from the other side of the paper.
    So is a row of dots to write on, whose dots look higher than they are on the thickened copy the marks are found on.
    Nothing is read here: a row may be a drawing."""
    if len(lines) < 2:
        return []
    typical = median(line.bbox[3] - line.bbox[1] for line in lines)
    if not .005 * gray.height <= typical <= .06 * gray.height:
        return []
    covered = [line.bbox for line in lines] + [list(box) for box in boxes]
    rows, print_contrast = [], None
    for size in (1, LARGE ** .5, LARGE):
        height = typical * size
        if height > .12 * gray.height:
            break
        mask, sx, sy = _mask(gray, [SimpleNamespace(bbox=box) for box in covered + [box for box, _ in rows]], height, preview_size=round(max(gray.size) * min(1, MARK_PX / height)))
        if mask.histogram()[0] > .24 * mask.width * mask.height:
            break
        ink = mask
        mask = mask.filter(ImageFilter.MinFilter(3))  # thin print falls apart into bits: they are one letter again
        for (a, b, c, d), marks in _runs_of(_glyphs(mask, height * sy, margin=0, widest=WORD), height * sy):
            box = [max(0, floor(a / sx) - 3), max(0, floor(b / sy - .16 * height)),
                   min(gray.width, ceil(c / sx) + 3), min(gray.height, ceil(d / sy + .16 * height))]
            if _share_covered(box, covered) > .5 or is_flat(gray, box, typical):
                continue
            if print_contrast is None:
                _, print_contrast = _print_mask(gray, lines)
            if _contrast(gray, ink, box) >= PALE * print_contrast:
                rows.append((box, marks))
    return rows


def is_flat(gray, box, typical) -> bool:
    """Whether the ink in ``box`` is a row of dots or dashes, or a rule: nowhere as high as a letter of lines ``typical`` pixels high.

    It is measured in strips about as wide as a letter, so that a leaning row is flat as well. A long row may have one higher strip:
    the edge of a letter or a bracket beside it. A box without clear ink is not called flat."""
    x0, y0, x1, y1 = max(0, floor(box[0])), max(0, floor(box[1])), min(gray.width, ceil(box[2])), min(gray.height, ceil(box[3]))
    if x0 >= x1 or y0 >= y1:
        return False
    levels = gray.crop((x0, y0, x1, y1))
    histogram = levels.histogram()
    paper, dark = _level(histogram, .8), _level(histogram, .005)
    if paper - dark < 25:
        return False
    ink = np.asarray(levels) < paper - .45 * (paper - dark)
    step, strips, high = max(4, round(.65 * typical)), 0, 0
    for x in range(0, ink.shape[1], step):
        rows = np.flatnonzero(ink[:, x:x + step].sum(axis=1) >= 2)
        strips += len(rows) > 0
        high += len(rows) > 0 and rows[-1] - rows[0] + 1 >= LETTER * typical
    return bool(strips and high <= (strips >= 8))


def _contrast(gray, mask, box) -> float:
    """How much darker than the paper the ink of ``mask`` is inside ``box`` (page pixels), in levels; 0 without ink."""
    sx, sy = mask.width / gray.width, mask.height / gray.height
    part = (max(0, floor(box[0] * sx)), max(0, floor(box[1] * sy)), min(mask.width, ceil(box[2] * sx)), min(mask.height, ceil(box[3] * sy)))
    if part[0] >= part[2] or part[1] >= part[3]:
        return 0
    levels = gray.resize((part[2] - part[0], part[3] - part[1]), Image.Resampling.BOX,
                         box=(part[0] / sx, part[1] / sy, min(gray.width, part[2] / sx), min(gray.height, part[3] / sy)))
    ink = levels.histogram(ImageOps.invert(mask.crop(part)))
    return _level(levels.histogram(), .8) - _level(ink, .5) if any(ink) else 0


def _level(histogram, share) -> int:
    """The level that ``share`` of the pixels do not exceed."""
    need = share * sum(histogram)
    return next(level for level, count in enumerate(accumulate(histogram)) if count >= need)


def _print_mask(gray, lines):
    """The ink of the whole page, and how much darker than the paper the page's own print is: the middle one of its lines."""
    typical = median(line.bbox[3] - line.bbox[1] for line in lines)
    mask, _, _ = _mask(gray, [], typical, preview_size=round(max(gray.size) * min(1, MARK_PX / typical)))
    return mask, median(_contrast(gray, mask, line.bbox) for line in lines)


def without_pale(gray, lines, boxes) -> list[list[float]]:
    """Those of ``boxes`` whose ink is about as dark as the page's print."""
    if not boxes or len(lines) < 2:
        return boxes
    mask, contrast = _print_mask(gray, lines)
    return [box for box in boxes if _contrast(gray, mask, box) >= PALE * contrast]


def _share_covered(box, covered) -> float:
    """The widest part of ``box`` that one of ``covered`` runs through at its middle, as a share of its width."""
    middle = (box[1] + box[3]) / 2
    return max((min(right, box[2]) - max(left, box[0]) for left, top, right, bottom in covered if top <= middle <= bottom), default=0) / (box[2] - box[0])


def _runs_of(marks, height):
    """Marks that stand side by side, a word's space apart at most, as boxes with their number: at least ``RUN_MARKS`` of them.
    Letters that touch are one mark, which counts for as many as its width holds."""
    runs = []
    for mark in sorted(marks):
        for run in reversed(runs):
            last = run[-1]
            level = min(mark[3], last[3]) - max(mark[1], last[1])
            if mark[0] - max(m[2] for m in run[-3:]) <= RUN_GAP * height and level >= .4 * min(mark[3] - mark[1], last[3] - last[1]):
                run.append(mark)
                break
        else:
            runs.append([mark])
    for run in runs:
        x0, y0, x1, y1 = (f(m[i] for m in run) for i, f in enumerate((min, min, max, max)))
        count = sum(max(1, round((m[2] - m[0]) / (.6 * height))) for m in run)
        if count >= RUN_MARKS and x1 - x0 >= height and y1 - y0 <= 1.8 * height:
            yield (x0, y0, x1, y1), count


def uncovered_lines(engine, gray, lines, boxes, dpi, stop=lambda: False) -> list[list[float]]:
    """The rows of ``ink_rows`` that read as Hebrew when they are cut out: text that was lost.

    The last look at a page, whatever steps came before it. A row is only reported, so one reading is enough, sure or not. It is
    read as one line whatever is on it (``RAW_LINE``): Tesseract's own look for a line in a strip finds none in many a strip of
    pointed print. A drawing read so gives a letter or two for all its marks, and text about one for each."""
    if engine.psm != 3 or stop():
        return []
    rows = sorted(ink_rows(gray, lines, boxes), key=lambda row: row[0][0] - row[0][2])[:MAX_ROWS]
    if not rows or stop():
        return []
    strips = []
    for box, _ in rows:
        strip = gray.crop(box)
        strips.append(ImageOps.expand(strip, border=10, fill=_level(strip.histogram(), .8)))
    try:
        readings = engine.recognize_batch(strips, dpi, psm=RAW_LINE)
    except OcrUnavailable:
        return []
    if len(readings) != len(rows):
        return []  # no telling which reading is whose
    found = [box for (box, marks), reading in zip(rows, readings, strict=True)
             if sum(len(_HEBREW.findall(line.text)) for line in reading.lines) >= max(RUN_LETTERS, LETTERS_TO_MARKS * marks)]
    return sorted(found, key=lambda box: (box[1], -box[2]))
