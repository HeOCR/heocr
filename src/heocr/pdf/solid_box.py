"""An opaque rectangle painted over earlier native type, with nothing drawn on top.

Check the path, paint order and final pixels independently. Only black and white
fills qualify. Never infer coverage from a character's centre or loose line box.
"""

from contextlib import closing
import ctypes
from itertools import islice

from heocr.pdf.forms import SAME, page_bounds, placed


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


def _solid(page, frame, box, color):
    # Ignore the antialiased outline. A grey canvas distinguishes unpainted
    # paper from opaque white. Render only a bounded crop, never the whole file.
    x, y, u, v = box
    crop = (x + 1, frame.height - v + 1, frame.width - u + 1, y + 1)
    with closing(page.render(scale=3, crop=crop, fill_color=(127, 127, 127, 255))) as bitmap:
        return bitmap.to_pil().getextrema() == ((color, color),) * 3


def _overlaps(box, other):
    x, y, u, v = box
    a, b, c, d = other
    return a < u and x < c and b < v and y < d


def _earlier(raw, objects, pivot, box, frame):
    runs = set()
    for i, obj in enumerate(objects):
        if i == pivot or (i < pivot and obj.type != raw.FPDF_PAGEOBJ_TEXT):
            continue
        if not _overlaps(box, frame.box(*page_bounds(obj))):
            continue
        if i > pivot:
            return set()  # even a later drawing of the same color is uncertain
        if raw.FPDFTextObj_GetTextRenderMode(obj) == 0 and _simple(raw, obj, frame):
            runs.add(ctypes.cast(obj.raw, ctypes.c_void_p).value)
    return runs


def _inspect(raw, page, layer, frame, count):
    # Bound both the search and the number of renders on vector-heavy pages.
    objects = list(islice(page.get_objects(max_depth=2), 5001))
    if len(objects) > 5000:
        return set(), []
    covers = []
    for i, obj in enumerate(objects):
        if obj.type == raw.FPDF_PAGEOBJ_PATH and (item := _box(raw, obj, frame)):
            covers.append((i, *item))
            if len(covers) > 8:
                return set(), []
    omitted, kept, reports = set(), set(), []
    for pivot, box, color in covers:
        runs = _earlier(raw, objects, pivot, box, frame)
        if not runs:
            continue
        full, partial = set(), set()
        for i in range(count):
            obj = raw.FPDFText_GetTextObject(layer, i)
            if ctypes.cast(obj, ctypes.c_void_p).value not in runs:
                continue
            code = raw.FPDFText_GetUnicode(layer, i)
            if not 0 < code < 0x110000 or 0xD800 <= code <= 0xDFFF or chr(code).isspace():
                continue
            ink = frame.box(*layer.get_charbox(i))
            a, b, c, d = ink
            if a >= c or b >= d or frame.outside(ink) or not _overlaps(box, ink):
                continue
            x, y, u, v = box
            if x + 1 <= a and y + 1 <= b and c <= u - 1 and d <= v - 1:
                full.add(i)
            else:
                partial.add(i)
        if (full or partial) and _solid(page, frame, box, color):
            # A single letter can straddle two adjacent boxes. Count it once.
            partial -= kept
            if not (full or partial):
                continue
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
