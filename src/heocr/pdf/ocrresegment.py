"""Cut again inside layout boxes that Tesseract drew and then read nothing in.

Tesseract's layout pass sometimes draws one box around several pieces (rows glued by an underline row,
columns side by side, a graphic beside a label) and its line reader returns no word for it. Such a box
never becomes a line, so any text inside it is lost unless another box covers it. This step, off by
default, takes those boxes, hides what other lines already read, splits the remaining ink into rows and
side-by-side pieces, and reads each piece as a single line. A piece is added only when two readings with
different margins agree. Native lines are never changed or moved.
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
from heocr.pdf.ocrtables import _runs


class Settings:
    """Every tunable value, in units of the page's median line height unless it says otherwise.
    PROVISIONAL: these values are first guesses, not yet fixed on training data."""

    box_min_height = 1.8  # a box this tall can hold several rows ...
    box_min_width = 8.0  # ... and a box this wide can hold pieces side by side
    box_max_read_share = 0.5  # skip a box that recognized lines already cover by this share
    ink_delta = 60  # grey levels below the paper level that count as ink
    rule_min_length = 6.0  # a straight dark run this long is a rule, not text
    column_gap = 1.6  # a blank stretch this wide splits a row into pieces
    piece_min_height = 0.45  # thinner pieces are underline or rule rows
    piece_max_height = 1.8
    piece_min_width = 0.6
    piece_max_ink = 0.55  # a denser piece is a graphic, not print
    max_boxes = 24  # per page
    max_pieces = 40  # per page
    min_confidence = 60.0  # mean word confidence of each reading
    min_characters = 2  # Hebrew letters and digits


_CONTENT = re.compile(r"[א-ת0-9]")
_BORDERS = (10, 20)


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


def candidates(empty, lines, typical, settings=Settings):
    """The wordless boxes that could hold more than one piece and are not already read, tallest first."""
    read = [line.bbox for line in lines]
    chosen = []
    for box in empty:
        width, height = box[2] - box[0], box[3] - box[1]
        if width <= 0 or height <= 0:
            continue
        if height <= settings.box_min_height * typical and width <= settings.box_min_width * typical:
            continue
        if _share_covered(box, read) >= settings.box_max_read_share:
            continue
        chosen.append(list(box))
    return sorted(chosen, key=lambda b: (b[1] - b[3], b[1], b[0]))[: settings.max_boxes]


def _blank_split(profile, min_blank):
    """Spans of non-zero entries; blank stretches shorter than ``min_blank`` don't split."""
    spans = []
    for index, value in enumerate(profile):
        if not value:
            continue
        if spans and index - spans[-1][1] < min_blank:
            spans[-1][1] = index + 1
        else:
            spans.append([index, index + 1])
    return spans


def _profile(mask, axis):
    """1 where a row (axis 1) or column (axis 0) of a 0/255 ink-is-0 image holds ink."""
    turned = mask if axis == 1 else mask.transpose(Image.Transpose.TRANSPOSE)
    data, width = turned.tobytes(), turned.width
    return [int(b"\x00" in data[i * width : (i + 1) * width]) for i in range(turned.height)]


def pieces(gray, box, lines, typical, paper, settings=Settings):
    """Line-sized pieces of unread ink inside ``box``, in page pixels, top to bottom and right to left."""
    x0, y0 = max(0, int(floor(box[0]))), max(0, int(floor(box[1])))
    x1, y1 = min(gray.width, int(ceil(box[2]))), min(gray.height, int(ceil(box[3])))
    if x1 - x0 < 3 or y1 - y0 < 3:
        return []
    limit = max(0, paper - settings.ink_delta)
    mask = gray.crop((x0, y0, x1, y1)).point(lambda v: 0 if v <= limit else 255)
    draw = ImageDraw.Draw(mask)
    for line in lines:  # what is already read never gets read twice
        a, b, c, d = line.bbox
        if c > x0 and a < x1 and d > y0 and b < y1:
            draw.rectangle((floor(a - x0), floor(b - y0), ceil(c - x0) - 1, ceil(d - y0) - 1), fill=255)
    length = max(12, round(settings.rule_min_length * typical))
    across = _runs(mask.tobytes(), mask.width, mask.height, length)
    turned = mask.transpose(Image.Transpose.TRANSPOSE)
    down = _runs(turned.tobytes(), turned.width, turned.height, max(12, round(1.5 * typical)))
    for y, a, b in across:
        draw.line((a, y, b - 1, y), fill=255)
    for x, a, b in down:  # a vertical rule is taller than any letter
        draw.line((x, a, x, b - 1), fill=255)
    found = []
    # Rows first, then each row's side-by-side pieces, then each piece's own rows (a tall column
    # beside two short ones would otherwise glue them).
    for top, bottom in _blank_split(_profile(mask, 1), 2):
        row = mask.crop((0, top, mask.width, bottom))
        for left, right in _blank_split(_profile(row, 0), max(2, round(settings.column_gap * typical))):
            part = row.crop((left, 0, right, row.height))
            for upper, lower in _blank_split(_profile(part, 1), 2):
                cell = part.crop((0, upper, part.width, lower))
                inked = _blank_split(_profile(cell, 0), cell.width + 1)
                if not inked:
                    continue
                a, b = inked[0]
                width, height = b - a, lower - upper
                if not settings.piece_min_height * typical <= height <= settings.piece_max_height * typical:
                    continue
                if width < settings.piece_min_width * typical:
                    continue
                if cell.crop((a, 0, b, cell.height)).histogram()[0] > settings.piece_max_ink * width * height:
                    continue
                found.append((x0 + left + a, y0 + top + upper, x0 + left + b, y0 + top + lower))
    return sorted(found, key=lambda p: (p[1], -p[2]))


def _read(engine, gray, box, dpi, paper, border, settings):
    x0, y0, x1, y1 = box
    crop = ImageOps.expand(gray.crop(box), border=border, fill=paper)
    result = engine.recognize(crop, dpi=dpi, psm=LINE_PSM)
    if len(result.lines) != 1:
        return None
    line, = result.lines
    if len(_CONTENT.findall(line.text)) < settings.min_characters or not line.words:
        return None
    if mean(word.confidence for word in line.words) < settings.min_confidence:
        return None

    def on_page(bounds):
        a, b, c, d = bounds
        return [max(x0, a + x0 - border), max(y0, b + y0 - border),
                min(x1, c + x0 - border), min(y1, d + y0 - border)]

    words = [replace(word, bbox=on_page(word.bbox)) for word in line.words]
    if any(w.bbox[0] >= w.bbox[2] or w.bbox[1] >= w.bbox[3] for w in words):
        return None
    return replace(line, bbox=on_page(line.bbox), words=words)


def _slot(box, lines):
    """Where a new line goes in the existing order: before the first line that starts below its middle
    and shares its horizontal span, else after the last line above it, else at the end."""
    middle = (box[1] + box[3]) / 2
    shares = lambda other: min(box[2], other[2]) > max(box[0], other[0])
    for index, line in enumerate(lines):
        if shares(line.bbox) and line.bbox[1] >= middle:
            return index, line.paragraph
    for index in range(len(lines) - 1, -1, -1):
        if lines[index].bbox[3] <= middle:
            return index + 1, lines[index].paragraph
    return len(lines), lines[-1].paragraph


def resegment(engine, gray, result, empty, scale, stop=lambda: False, settings=Settings):
    """``result`` with the lines recovered from the wordless boxes ``empty`` inserted; ``result`` itself
    when nothing is added."""
    native = result.lines
    if engine.psm != 3 or not native or not empty or stop():
        return result
    typical = median(line.bbox[3] - line.bbox[1] for line in native)
    if not 0.005 * gray.height <= typical <= 0.06 * gray.height:
        return result
    boxes = candidates(empty, native, typical, settings)
    if not boxes:
        return result
    paper = paper_level(gray)
    dpi = round(scale * 72)
    accepted = []
    tried = []
    for box in boxes:
        for piece in pieces(gray, box, [*native, *accepted], typical, paper, settings):
            if stop() or len(tried) >= settings.max_pieces:
                break
            if _share_covered(piece, tried) >= 0.5:  # overlapping boxes propose the same ink twice
                continue
            tried.append(piece)
            pad = max(2, round(0.12 * typical))
            padded = (max(0, piece[0] - pad), max(0, piece[1] - pad),
                      min(gray.width, piece[2] + pad), min(gray.height, piece[3] + pad))
            try:
                first = _read(engine, gray, padded, dpi, paper, _BORDERS[0], settings)
                second = _read(engine, gray, padded, dpi, paper, _BORDERS[1], settings) if first and not stop() else None
            except OcrUnavailable:
                continue
            if first and second and first.text.split() == second.text.split():
                accepted.append(first)
    if not accepted:
        return result
    insertions: dict[int, list] = {}
    for line in sorted(accepted, key=lambda l: (l.bbox[1], -l.bbox[2])):
        index, paragraph = _slot(line.bbox, native)
        insertions.setdefault(index, []).append(replace(line, paragraph=paragraph))
    lines = []
    for index in range(len(native) + 1):
        lines.extend(insertions.get(index, ()))
        if index < len(native):
            lines.append(native[index])
    return OcrResult(lines)
