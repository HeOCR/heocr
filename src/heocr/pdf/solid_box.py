"""An opaque rectangle painted over earlier native type, with nothing drawn on top.

Check the path, paint order and final pixels independently. Only black and white
fills qualify. Never infer coverage from a character's centre or loose line box.
"""

from collections import defaultdict
from contextlib import closing
import ctypes
from itertools import islice
from math import ceil

from heocr.pdf.forms import SAME, page_bounds, placed

MAX_COVERS = 200
BAND_HEIGHT = 32
TILE = 256


def _rect(raw, segment):
    points = []
    x, y = ctypes.c_float(), ctypes.c_float()
    for i in range(5):
        s = segment(i)
        kind = raw.FPDF_SEGMENT_LINETO if i else raw.FPDF_SEGMENT_MOVETO
        if (not s or raw.FPDFPathSegment_GetType(s) != kind
                or not raw.FPDFPathSegment_GetPoint(s, x, y)):
            return None
        points.append((x.value, y.value))
    if (points[0] != points[-1] or len(set(points)) != 4
            or any(x != u and y != v for (x, y), (u, v) in zip(points, points[1:]))):
        return None
    xs, ys = zip(*points)
    return min(xs), min(ys), max(xs), max(ys)


def _plain(raw, obj, frame):
    if raw.FPDFPageObj_HasTransparency(obj):
        return False
    clip = raw.FPDFPageObj_GetClipPath(obj)
    n = raw.FPDFClipPath_CountPaths(clip) if clip else 0
    if n == -1:
        return True
    # Some identity forms explicitly clip to the entire visible page.
    if n != 1 or raw.FPDFClipPath_CountPathSegments(clip, 0) != 5:
        return False
    rect = _rect(raw, lambda i: raw.FPDFClipPath_GetPathSegment(clip, 0, i))
    return rect and frame.box(*rect) == (0, 0, frame.width, frame.height)


def _simple(raw, obj, frame):
    parent = obj.container
    if parent is not None and (parent.container is not None or parent.get_matrix().get() != SAME
                               or raw.FPDFPageObj_CountMarks(parent) or not _plain(raw, parent.raw, frame)):
        return False
    return _plain(raw, obj.raw, frame)


def _box(raw, obj, frame):
    fill, stroke = ctypes.c_int(), ctypes.c_int()
    rgba = [ctypes.c_uint() for _ in range(4)]
    if (raw.FPDFPath_CountSegments(obj) != 5 or not raw.FPDFPath_GetDrawMode(obj, fill, stroke)
            or not fill.value or raw.FPDFPageObj_CountMarks(obj)
            or not raw.FPDFPageObj_GetFillColor(obj, *rgba)
            or [c.value for c in rgba] not in ([0, 0, 0, 255], [255, 255, 255, 255])
            or not _simple(raw, obj, frame)):
        return None
    matrix = obj.get_matrix().get()
    if matrix[1] or matrix[2]:
        return None
    rect = _rect(raw, lambda i: raw.FPDFPath_GetPathSegment(obj, i))
    if not rect:
        return None
    # Use the fill alone. Object bounds include the stroke outside it.
    a, b, c, d = frame.box(*placed(matrix, rect))
    x, y, u, v = max(0, a), max(0, b), min(frame.width, c), min(frame.height, d)
    if u - x >= 4 and v - y >= 4 and (u - x) * (v - y) <= 500_000:
        return (x, y, u, v), rgba[0].value
    return None


def _confirmed(page, frame, candidates):
    """Share a bounded render among nearby boxes, but check every interior independently."""
    groups = defaultdict(list)
    for i, (box, color, full, partial) in enumerate(candidates):
        if not (full or partial):
            continue
        x, y, u, v = box
        # Small boxes in one tile fit in a crop of at most twice the tile size.
        tile = (int(x // TILE), int(y // TILE)) if max(u - x, v - y) <= TILE else i
        crop = (x + 1, frame.height - v + 1, frame.width - u + 1, y + 1)
        groups[tile].append((i, crop, color))
    confirmed = set()
    for group in groups.values():
        crop = tuple(map(min, zip(*(item[1] for item in group))))
        # PDFium rounds each crop edge up independently at the requested scale.
        origin = [ceil(3 * edge) for edge in crop]
        with closing(page.render(scale=3, crop=crop, fill_color=(127, 127, 127, 255))) as bitmap:
            image = bitmap.to_pil()
            for i, edges, color in group:
                left, bottom, right, top = (ceil(3 * edge) - start for edge, start in zip(edges, origin))
                region = image if len(group) == 1 else image.crop((left, top, image.width - right, image.height - bottom))
                if region.getextrema() == ((color, color),) * 3:
                    confirmed.add(i)
    return confirmed


def _overlaps(box, other):
    x, y, u, v = box
    a, b, c, d = other
    return a < u and x < c and b < v and y < d


def _candidates(raw, objects, frame):
    # Index the display list once. Do not inspect a cell background as a
    # possible cover if no earlier run overlaps it. Later paint always vetoes.
    bands = defaultdict(list)
    boxes = []
    for i, obj in enumerate(objects):
        if not bands and obj.type != raw.FPDF_PAGEOBJ_TEXT:
            continue
        bounds = frame.box(*page_bounds(obj))
        if not _overlaps(bounds, (0, 0, frame.width, frame.height)):
            continue
        rows = range(int(max(0, bounds[1]) // BAND_HEIGHT), int(min(frame.height, bounds[3]) // BAND_HEIGHT) + 1)
        if (len(boxes) < MAX_COVERS and obj.type == raw.FPDF_PAGEOBJ_PATH
                and raw.FPDFPath_CountSegments(obj) == 5
                and any(objects[j].type == raw.FPDF_PAGEOBJ_TEXT and _overlaps(bounds, other)
                        for row in rows for j, other in bands[row])):
            if item := _box(raw, obj, frame):
                boxes.append((i, rows, *item))
        # Even after reaching the limit, index every later object for the veto.
        if boxes or obj.type == raw.FPDF_PAGEOBJ_TEXT:
            for row in rows:
                bands[row].append((i, bounds))

    candidates = []
    by_run = defaultdict(list)
    for pivot, rows, box, color in boxes:
        hits = {j for row in rows for j, other in bands[row] if j != pivot and _overlaps(box, other)}
        if not hits or max(hits) > pivot:
            continue
        item = (box, color, set(), set())
        for j in hits:
            obj = objects[j]
            if (obj.type == raw.FPDF_PAGEOBJ_TEXT and raw.FPDFTextObj_GetTextRenderMode(obj) == 0
                    and _simple(raw, obj, frame)):
                by_run[ctypes.cast(obj.raw, ctypes.c_void_p).value].append(item)
        candidates.append(item)
    return candidates, by_run


def _inspect(raw, page, layer, frame, count):
    objects = list(islice(page.get_objects(max_depth=2), 5001))
    if len(objects) > 5000:
        return set(), []
    candidates, by_run = _candidates(raw, objects, frame)
    if not by_run:
        return set(), []
    for i in range(count):
        obj = raw.FPDFText_GetTextObject(layer, i)
        matches = by_run.get(ctypes.cast(obj, ctypes.c_void_p).value)
        if not matches:
            continue
        code = raw.FPDFText_GetUnicode(layer, i)
        if not 0 < code < 0x110000 or 0xD800 <= code <= 0xDFFF or chr(code).isspace():
            continue
        ink = frame.box(*layer.get_charbox(i))
        a, b, c, d = ink
        if a >= c or b >= d or frame.outside(ink):
            continue
        for box, _, full, partial in matches:
            if not _overlaps(box, ink):
                continue
            x, y, u, v = box
            if x + 1 <= a and y + 1 <= b and c <= u - 1 and d <= v - 1:
                full.add(i)
            else:
                partial.add(i)

    omitted, kept, reports = set(), set(), []
    for i in sorted(_confirmed(page, frame, candidates)):
        box, _, full, partial = candidates[i]
        # A single letter can straddle two adjacent boxes. Count it once.
        partial -= kept
        if full or partial:
            kept.update(partial)
            omitted.update(full)
            reports.append({"bbox": [round(z, 2) for z in box], "omitted": len(full), "partial": len(partial)})
    return omitted, reports


def covered_letters(page, layer, frame, count):
    """Return layer indices to skip and count-only evidence in page coordinates."""
    from pypdfium2 import PdfiumError, raw

    if (frame.page_rotate or not 0 < count <= 40000 or max(frame.width, frame.height) > 16000
            or raw.FPDFPage_GetAnnotCount(page) != 0):
        return set(), []
    try:
        return _inspect(raw, page, layer, frame, count)
    except (PdfiumError, ValueError, OverflowError, MemoryError):
        return set(), []
