"""Add lines that the half-size number pass cut and the page reading missed. Off by default.

The number check reads the whole page a second time at half size, so Tesseract lays the page out again
there. That layout sometimes holds a line the page's own layout never cut. Where such a box lies on a
spot no line covers and its place in the reading order is clear, this step crops it from the page and
reads it with the page's own model as a single line. A box with more ink just past either end is part
of a longer line and is left alone. A line is added only when two readings with different margins
agree. The half-size pass's text is never used, and no existing line changes or moves.
"""

from __future__ import annotations

from dataclasses import replace
from math import ceil, floor
from statistics import mean, median
import re

from PIL import Image, ImageDraw, ImageOps

from heocr.ocr.regions import paper_level
from heocr.ocr.tesseract import OcrResult, OcrUnavailable
from heocr.pdf.ocrsparse import LINE_PSM


class Settings:
    """Every tunable value, in units of the page's median line height unless it says otherwise.
    They were fixed on training pages only; change them only on training pages."""

    min_height = 0.5  # a box outside these heights is not one line of this page's text
    max_height = 1.8
    min_width = 1.0
    max_covered = 0.25  # skip a box that the page's lines already cover by more than this share
    same_column = 0.5  # a neighbour shares this much of the narrower width
    neighbour_gap = 3.0  # and is no farther above or below than this
    pad = 0.12
    side_clear = 0.8  # no ink this far past either end: a box that stops inside a line cuts it
    side_skip = 0.1  # ink this close to an end is the box's own (its edges come from a half-size page)
    side_ink = 0.65  # ink is darker than this share of the paper around the box
    max_boxes = 40  # read at most this many per page
    min_confidence = 60.0  # mean word confidence of each reading
    min_characters = 2  # Hebrew letters and digits


_CONTENT = re.compile(r"[א-ת0-9]")
_BORDERS = (10, 20)


def _content(text: str) -> str:
    return "".join(_CONTENT.findall(text))


def _share_covered(box, others) -> float:
    """The share of ``box`` inside the union of ``others`` (rasterized in the box's own pixels)."""
    x0, y0, x1, y1 = (int(floor(box[0])), int(floor(box[1])), int(ceil(box[2])), int(ceil(box[3])))
    if x1 <= x0 or y1 <= y0:
        return 0.0
    mask = Image.new("L", (x1 - x0, y1 - y0), 0)
    draw = ImageDraw.Draw(mask)
    for other in others:
        a, b, c, d = max(x0, floor(other[0])), max(y0, floor(other[1])), min(x1, ceil(other[2])), min(y1, ceil(other[3]))
        if c > a and d > b:
            draw.rectangle((a - x0, b - y0, c - x0 - 1, d - y0 - 1), fill=255)
    return mask.histogram()[255] / (mask.width * mask.height)


def slot(box, lines, typical, settings=Settings):
    """Where a line at ``box`` goes among ``lines``: ``(index, paragraph)``, or ``None`` when its place
    is not clear. It needs a neighbour just above or below it in the same column. With both, the two
    must be next to each other in the existing order."""
    middle = (box[1] + box[3]) / 2
    above = below = None  # (gap, index)
    for index, line in enumerate(lines):
        other = line.bbox
        shared = min(box[2], other[2]) - max(box[0], other[0])
        if shared <= 0 or shared < settings.same_column * min(box[2] - box[0], other[2] - other[0]):
            continue
        centre = (other[1] + other[3]) / 2
        if box[1] <= centre <= box[3]:
            return None  # a line in the same column already sits on these rows
        gap = max(0.0, box[1] - other[3], other[1] - box[3])
        if gap > settings.neighbour_gap * typical:
            continue
        found = (gap, index)
        if centre < middle:
            above = found if above is None or found < above else above
        else:
            below = found if below is None or found < below else below
    if above is not None and below is not None and below[1] != above[1] + 1:
        return None
    if above is not None:
        return above[1] + 1, lines[above[1]].paragraph
    if below is not None:
        return below[1], lines[below[1]].paragraph
    return None


def candidates(boxes, lines, typical, blocked=(), settings=Settings):
    """The line-sized ``boxes`` that no line covers and whose place is clear, as
    ``(box, index, paragraph)`` from the top of the page, right to left."""
    read = [line.bbox for line in lines]
    chosen = []
    for box in sorted(boxes, key=lambda b: (b[1], -b[2], b[3], b[0])):
        width, height = box[2] - box[0], box[3] - box[1]
        if not settings.min_height * typical <= height <= settings.max_height * typical:
            continue
        if width < settings.min_width * typical:
            continue
        middle_x, middle_y = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
        if any(b[0] <= middle_x <= b[2] and b[1] <= middle_y <= b[3] for b in blocked):
            continue
        if _share_covered(box, [*read, *(c[0] for c in chosen)]) > settings.max_covered:
            continue
        place = slot(box, lines, typical, settings)
        if place is not None:
            chosen.append((list(box), *place))
    return chosen[: settings.max_boxes]


def _sides_clear(gray, box, typical, settings) -> bool:
    """Whether both ends of ``box`` are free of ink on its middle rows, so that it does not stop partway
    along a longer line. It looks at the page as it is: words already read count as ink too."""
    reach = max(2, round(settings.side_clear * typical))
    skip = max(2, round(settings.side_skip * typical))
    height = box[3] - box[1]
    top, bottom = max(0, int(floor(box[1] + 0.25 * height))), min(gray.height, int(ceil(box[3] - 0.25 * height)))
    left, right = int(floor(box[0])), int(ceil(box[2]))
    x0, x1 = max(0, left - reach), min(gray.width, right + reach)
    if bottom - top < 1:
        return False
    histogram = gray.crop((x0, top, x1, bottom)).histogram()
    seen, paper = 0, 255
    for level, count in enumerate(histogram):  # the 90th percentile: the paper right here, in its own light
        seen += count
        if seen >= 0.9 * sum(histogram):
            paper = level
            break
    limit = settings.side_ink * paper
    for a, b in ((x0, left - skip), (right + skip, x1)):
        if b - a < 1:
            continue
        strip = gray.crop((a, top, b, bottom)).point(lambda v: 255 if v < limit else 0)
        columns = strip.resize((strip.width, 1), Image.BOX).tobytes()
        inked = sum(value * strip.height >= 2 * 255 for value in columns)  # two dark pixels or more
        if inked >= max(2, round(0.1 * typical)):
            return False
    return True


def _read(engine, image, dpi, paper, border, origin, limits, settings):
    result = engine.recognize(ImageOps.expand(image, border=border, fill=paper), dpi=dpi, psm=LINE_PSM)
    if len(result.lines) != 1:
        return None
    line, = result.lines
    if len(_content(line.text)) < settings.min_characters or not line.words:
        return None
    if mean(word.confidence for word in line.words) < settings.min_confidence:
        return None
    x, y = origin

    def on_page(bounds):
        a, b, c, d = bounds
        return [max(limits[0], a + x - border), max(limits[1], b + y - border),
                min(limits[2], c + x - border), min(limits[3], d + y - border)]

    words = [replace(word, bbox=on_page(word.bbox)) for word in line.words]
    if any(w.bbox[0] >= w.bbox[2] or w.bbox[1] >= w.bbox[3] for w in words):
        return None
    return replace(line, bbox=on_page(line.bbox), words=words)


def _crop(gray, box, typical, settings):
    """``box`` with a small margin: the crop, its origin on the page, and its limits there."""
    pad = max(2, round(settings.pad * typical))
    x0, y0 = max(0, int(floor(box[0])) - pad), max(0, int(floor(box[1])) - pad)
    x1, y1 = min(gray.width, int(ceil(box[2])) + pad), min(gray.height, int(ceil(box[3])) + pad)
    if x1 - x0 < 3 or y1 - y0 < 3:
        return None
    return gray.crop((x0, y0, x1, y1)), (x0, y0), (x0, y0, x1, y1)


def _repeats(found, lines) -> bool:
    """The new reading only says again what a line it touches already says."""
    text = _content(found.text)
    box = found.bbox
    return any(text in _content(line.text) for line in lines
               if min(box[2], line.bbox[2]) > max(box[0], line.bbox[0])
               and min(box[3], line.bbox[3]) > max(box[1], line.bbox[1]))


def add_halfsize_lines(engine, gray, result, boxes, box_page_size, scale, blocked=(),
                       stop=lambda: False, settings=Settings):
    """``result`` with the lines recovered from ``boxes`` (line boxes on a copy of ``gray`` of size
    ``box_page_size``) inserted; ``result`` itself when nothing is added."""
    native = result.lines
    if engine.psm != 3 or not native or not boxes or stop():
        return result
    typical = median(line.bbox[3] - line.bbox[1] for line in native)
    if not 0.005 * gray.height <= typical <= 0.06 * gray.height:
        return result
    across, down = gray.width / box_page_size[0], gray.height / box_page_size[1]
    on_page = [[b[0] * across, b[1] * down, b[2] * across, b[3] * down] for b in boxes]
    chosen = candidates(on_page, native, typical, blocked, settings)
    if not chosen:
        return result
    paper = paper_level(gray)
    dpi = round(scale * 72)
    insertions: dict[int, list] = {}
    for box, index, paragraph in chosen:
        if stop():
            break
        if not _sides_clear(gray, box, typical, settings):
            continue
        cut = _crop(gray, box, typical, settings)
        if cut is None:
            continue
        image, origin, limits = cut
        try:
            first = _read(engine, image, dpi, paper, _BORDERS[0], origin, limits, settings)
            second = (_read(engine, image, dpi, paper, _BORDERS[1], origin, limits, settings)
                      if first and not stop() else None)
        except OcrUnavailable:
            continue
        if first and second and first.text.split() == second.text.split() and not _repeats(first, native):
            insertions.setdefault(index, []).append(replace(first, paragraph=paragraph))
    if not insertions:
        return result
    lines = []
    for index in range(len(native) + 1):
        lines.extend(insertions.get(index, ()))
        if index < len(native):
            lines.append(native[index])
    return replace(result, lines=lines)
