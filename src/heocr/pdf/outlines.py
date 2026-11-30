"""Locate likely outlined headings missing from a PDF's selectable layer."""

from __future__ import annotations

import ctypes
from itertools import islice
from statistics import median

from heocr.pdf.frame import Frame
from heocr.pdf.lines import Atom, BuiltLine, components, rows

# A heading is a run of several letter-like contours in a single row.
MIN_LETTERS = 5
MIN_CONTOUR_POINTS = 6
MAX_PATH_OBJECTS = 2000
MAX_SEGMENTS = 12000


def _contours(raw, path, count, frame, matrix):
    """Give the bounding box of each filled contour in the same frame as the text."""
    points = []
    x, y = ctypes.c_float(), ctypes.c_float()
    for i in range(count):
        seg = raw.FPDFPath_GetPathSegment(path, i)
        if raw.FPDFPathSegment_GetType(seg) == raw.FPDF_SEGMENT_MOVETO:
            if len(points) >= MIN_CONTOUR_POINTS:
                yield _bounds(points)
            points = []
        if raw.FPDFPathSegment_GetPoint(seg, ctypes.byref(x), ctypes.byref(y)):
            points.append(frame.point(matrix.a * x.value + matrix.c * y.value + matrix.e,
                                      matrix.b * x.value + matrix.d * y.value + matrix.f))
    if len(points) >= MIN_CONTOUR_POINTS:
        yield _bounds(points)


def _bounds(points):
    xs, ys = zip(*points)
    return min(xs), min(ys), max(xs), max(ys)


def _above_text(box, body):
    """There is body below the region and no selectable text in the region."""
    x0, y0, x1, y1 = box
    nearby = False
    for left, top, right, bottom in body:
        if min(x1, right) <= max(x0, left):
            continue
        if min(y1, bottom) > max(y0, top):
            return False
        if 0 <= top - y1 <= 4 * (bottom - top):
            nearby = True
    return nearby


def outlined_headings(page, frame: Frame, lines: list[BuiltLine]) -> list[list[float]]:
    """Find likely heading boxes on a text-layer page, without rasterizing it.

    Look for letter-sized, filled contours in a horizontal row above the body.
    A simple rectangle has too few contour points. A shape such as a stylized
    wordmark may still be flagged as possible text.
    """
    import pypdfium2.raw as raw
    from pypdfium2 import PdfiumError

    body = [line.bbox for line in lines if line.text.strip()]
    if not body:
        return []
    body_height = median(box[3] - box[1] for box in body)
    min_height = max(4, 0.5 * body_height)
    max_height = 4 * body_height
    ink: list[Atom] = []
    budget = MAX_SEGMENTS
    fill, stroke = ctypes.c_int(), ctypes.c_int()
    red, green, blue, alpha = (ctypes.c_uint() for _ in range(4))
    # Top-level path coordinates are in the page's user space. Form-local paths
    # would require the enclosing forms' transforms and clipping.
    objects = page.get_objects(filter=[raw.FPDF_PAGEOBJ_PATH], max_depth=1)
    for obj in islice(objects, MAX_PATH_OBJECTS):
        if not raw.FPDFPath_GetDrawMode(obj.raw, ctypes.byref(fill), ctypes.byref(stroke)) or not fill.value:
            continue
        if raw.FPDFPageObj_GetFillColor(obj.raw, ctypes.byref(red), ctypes.byref(green),
                                        ctypes.byref(blue), ctypes.byref(alpha)) and not alpha.value:
            continue
        count = raw.FPDFPath_CountSegments(obj.raw)
        if not MIN_CONTOUR_POINTS <= count <= budget:
            continue
        try:
            left, top, right, bottom = frame.box(*obj.get_bounds())
        except PdfiumError:
            continue
        if not (min_height <= bottom - top <= max_height and right - left >= min_height * 0.15):
            continue
        matrix = raw.FS_MATRIX()
        if not raw.FPDFPageObj_GetMatrix(obj.raw, ctypes.byref(matrix)):
            continue
        budget -= count
        for x0, y0, x1, y1 in _contours(raw, obj.raw, count, frame, matrix):
            height, width = y1 - y0, x1 - x0
            if min_height <= height <= max_height and 0.15 * height <= width <= 1.8 * height:
                if 0 <= x0 < x1 <= frame.width and 0 <= y0 < y1 <= frame.height:
                    ink.append(Atom("", x0, y0, x1, y1, height, len(ink)))
    if len(ink) < MIN_LETTERS:
        return []
    typical = median(a.height for a in ink)
    boxes = []
    for row in rows(ink, typical):
        for group in components(row, typical):
            letters = []
            # Inner contours are counters of a letter, not extra letters.
            for mark in sorted(group, key=lambda a: (a.x0, -a.x1)):
                if not letters or mark.x1 > letters[-1].x1:
                    letters.append(mark)
            if len(letters) < MIN_LETTERS:
                continue
            box = [letters[0].x0, min(a.y0 for a in letters), letters[-1].x1, max(a.y1 for a in letters)]
            if box[2] - box[0] >= 3 * median(a.height for a in letters) and _above_text(box, body):
                boxes.append(box)
    return boxes
