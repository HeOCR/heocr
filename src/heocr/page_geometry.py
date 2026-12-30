"""Pixel geometry for logical text, following the OCR-D PAGE adapter.

The document records line boxes in points. An optional raster lets us fit
word boxes to ink without keeping images in the document or doing OCR again.
"""

from __future__ import annotations

import hashlib
import unicodedata
from contextlib import closing, contextmanager
from io import BytesIO
from itertools import groupby
from typing import NamedTuple

from heocr.api import IMAGE_FORMATS, _source_bytes
from heocr.ocr.orientation import box_before_turn, turned
from heocr.ocr.regions import RENDER_DPI
from heocr.paragraphs import _turn_read_in

Box = tuple[int, int, int, int]


class TextLine(NamedTuple):
    box: Box
    direction: str
    words: list[tuple[str, Box]]


def _direction(word, default):
    for char in word:
        kind = unicodedata.bidirectional(char)
        if kind in ("R", "AL"):
            return "rtl"
        if kind == "L":
            return "ltr"
    return default


def _visual_order(words, direction):
    """Place opposite-script runs in their own direction. Never reverse text."""
    scripts = []
    for word in words:
        # Numbers following Latin text belong to the same LTR run (ABC 123).
        fallback = scripts[-1] if scripts and any(c.isdecimal() for c in word) else direction
        scripts.append(_direction(word, fallback))
    runs = []
    for script, group in groupby(range(len(words)), scripts.__getitem__):
        indices = list(group)
        runs.append(indices[::-1] if script == "rtl" else indices)
    if direction == "rtl":
        runs.reverse()
    return [idx for run in runs for idx in run]


def _word_boxes(text, box, image, direction):
    """Adapted from ocrd_heocr.geometry.word_boxes, with a raster-free fallback."""
    left, top, right, bottom = box
    words = text.split()
    order = _visual_order(words, direction)
    width = right - left
    if width < len(words):
        raise ValueError("Line too narrow for its words")
    ink = None
    if image is not None:
        import numpy as np

        gray = np.asarray(image.crop(box).convert("L"))
        ink = gray < np.percentile(gray, [2, 90]).mean()
    lengths = [sum(not unicodedata.combining(c) for c in words[i]) or 1 for i in order]
    cuts = _edges(ink, width, lengths)
    rects = {}
    for i, x0, x1 in zip(order, cuts, cuts[1:]):
        rect = (left + x0, top, left + x1, bottom)
        if ink is not None:
            y, x = np.nonzero(ink[:, x0:x1])
            if len(x):
                rect = (
                    left + x0 + int(x.min()),
                    top + int(y.min()),
                    left + x0 + int(x.max()) + 1,
                    top + int(y.max()) + 1,
                )
        rects[i] = rect
    return [(word, rects[i]) for i, word in enumerate(words)]


def _edges(ink, width, lengths):
    count = len(lengths)
    if ink is not None and count > 1:
        import numpy as np

        changes = np.diff(np.r_[0, ~ink.any(axis=0), 0])
        gaps = [
            (j - i, (i + j) // 2)
            for i, j in zip(np.flatnonzero(changes == 1), np.flatnonzero(changes == -1))
            if i > 0 and j < width
        ]
        if len(gaps) >= count - 1:
            widest = sorted(gaps, reverse=True)[: count - 1]
            return [0, *sorted(int(x) for _, x in widest), width]
    # Reserve one pixel per word before dividing the remaining width.
    total = sum(lengths)
    cuts = [0]
    used = 0
    for i, length in enumerate(lengths, 1):
        used += length
        cuts.append(i + round((width - count) * used / total))
    return cuts


def _spans(block):
    """The block's text with its boxes. A label the reader took out of the text ("1.", "(א)") is printed text too: it
    goes back before the first line, whose box still covers it."""
    label = "" if block.kind == "table" else block.label or ""
    if label and "label_suffix_nothing" not in block.flags:
        label += " "
    if block.cells:
        # PAGE text lines are not a table-structure format. Use each cell's
        # own geometry if available, otherwise one band per row.
        for i, row in enumerate(block.cells):
            cells = [c for c in row if c.text.strip()]
            if any(c.bbox is None for c in cells):
                if block.bbox is None:
                    raise ValueError("HeOCR table has no coordinates")
                x, y, r, b = block.bbox
                step = (b - y) / len(block.cells)
                yield (
                    " ".join(c.text for c in cells),
                    (x, y + i * step, r, y + (i + 1) * step),
                    block.direction,
                )
            else:
                for c in cells:
                    yield c.text, c.bbox, c.direction
    elif block.lines:
        for i, line in enumerate(block.lines):
            yield line.text if i else label + line.text, line.bbox, line.direction
    else:
        yield label + block.text, block.bbox, block.direction


def _extent(start, end, scale, limit):
    low, high = max(0, round(start * scale)), min(limit, round(end * scale))
    if high > low:
        return low, high
    # A real sliver can disappear in rounding. Use its one enclosing pixel.
    if max(start, 0) < min(end, limit / scale):
        pixel = min(limit - 1, max(0, int(start * scale)))
        return pixel, pixel + 1
    raise ValueError("Invalid HeOCR line coordinates")


def _lines(block, page, width, height, image, turn=0):
    # The record is already in source coordinates. Split lines and fit words
    # in the frame used for recognition, then undo that turn on each box.
    source_size = width, height
    points = page.width, page.height
    if turn in (90, 270):
        width, height = height, width
        points = points[::-1]
    sx, sy = width / points[0], height / points[1]
    for text, box, direction in _spans(block):
        if not text.strip():
            continue
        if box is None:
            raise ValueError("HeOCR text is missing a line box")
        if turn:
            box = box_before_turn(box, 360 - turn, points)
        x, y, r, b = box
        parts = text.splitlines()
        dy = (b - y) / len(parts)
        for i, part in enumerate(parts):
            if not part.strip():
                continue
            left, right = _extent(x, r, sx, width)
            top, bottom = _extent(y + i * dy, y + (i + 1) * dy, sy, height)
            rect = left, top, right, bottom
            base = direction or _direction(part, "rtl")
            tokens = part.split()
            if right - left < len(tokens):
                # Fewer pixels than words. Keep the line position for each
                # token rather than inventing boundaries outside the line.
                words = [(token, rect) for token in tokens]
            else:
                words = _word_boxes(part, rect, image, base)
            if turn:
                rect = tuple(box_before_turn(rect, turn, source_size))
                words = [(word, tuple(box_before_turn(bounds, turn, source_size))) for word, bounds in words]
            yield TextLine(rect, base, words)


def union(boxes):
    x, y, r, b = zip(*boxes)
    return min(x), min(y), max(r), max(b)


@contextmanager
def _rasters(doc, source):
    if source is None:
        yield lambda index: None
        return
    body = _source_bytes(source)
    if hashlib.sha256(body).hexdigest() != doc.sha256:
        raise ValueError("The layout source must match the extracted document")
    if doc.format in IMAGE_FORMATS:
        from PIL import Image

        from heocr.images import _oriented

        with Image.open(BytesIO(body)) as image:

            def frame(index):
                image.seek(index)
                return _oriented(image.copy())

            yield frame
    elif doc.format == "pdf":
        import pypdfium2 as pdfium

        from heocr.pdf.frame import frame_of
        from heocr.pdf.pagesize import correct_sizes
        from heocr.pdf.pdfium_lock import PDFIUM
        from heocr.pdf.reader import _render

        try:
            with PDFIUM, closing(pdfium.PdfDocument(body)) as pdf:
                correct_sizes(pdf, len(doc.pages))

                def render(index):
                    with closing(pdf[index]) as page:
                        return _render(page, frame_of(page))[0]

                yield render
        except pdfium.PdfiumError as exc:
            raise ValueError(f"Cannot render PDF for layout export: {exc}") from exc
    else:
        raise ValueError("Layout export needs an image or PDF source")


def pages(doc, source):
    """Preserve page and block order, including empty pages and table cells."""
    if not doc.pages:
        raise ValueError("Layout export needs pages with coordinates. Use an image or PDF")
    blocks = {page.index: [] for page in doc.pages}
    for block in doc.blocks:
        if block.page in blocks:
            blocks[block.page].append(block)
        elif block.text.strip() or block.cells or block.lines:
            raise ValueError("Layout export needs a page for every text block")
    with _rasters(doc, source) as raster:
        for page in doc.pages:
            if page.width <= 0 or page.height <= 0:
                raise ValueError("Invalid page dimensions")
            image = raster(page.index)
            if image is not None:
                width, height = image.size
            elif "pixels" in page.signals:
                width, height = page.signals["pixels"]
            else:
                width = round(page.width * RENDER_DPI / 72)
                height = round(page.height * RENDER_DPI / 72)
            turn = _turn_read_in(page)
            if turn not in (90, 180, 270):
                turn = 0
            if turn and image is not None:
                image = turned(image, turn)
            regions = []
            for block in blocks[page.index]:
                lines = list(_lines(block, page, width, height, image, turn))
                if lines:
                    regions.append(lines)
            yield page.index, width, height, regions
            del image
