"""Native type obscured by a rectangle with a solid final interior.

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


def _clip(raw, obj, frame):
    if raw.FPDFPageObj_HasTransparency(obj):
        return None
    clip = raw.FPDFPageObj_GetClipPath(obj)
    n = raw.FPDFClipPath_CountPaths(clip) if clip else 0
    if n == -1:
        return (0, 0, frame.width, frame.height)
    # Some identity forms explicitly clip to the entire visible page.
    if n != 1 or raw.FPDFClipPath_CountPathSegments(clip, 0) != 5:
        return None
    rect = _rect(raw, lambda i: raw.FPDFClipPath_GetPathSegment(clip, 0, i))
    return rect and frame.box(*rect)


def _unconditional(raw, obj):
    # Structure tags and artifacts do not control visibility. PDFium exposes
    # the OC tag but not its default layer state. Keep type if that is unknown.
    count = raw.FPDFPageObj_CountMarks(obj)
    if not 0 <= count <= 64:
        return False
    for i in range(count):
        mark = raw.FPDFPageObj_GetMark(obj, i)
        name, length = (ctypes.c_ushort * 128)(), ctypes.c_ulong()
        if (not mark or not raw.FPDFPageObjMark_GetName(mark, name, ctypes.sizeof(name), length)
                or not 4 <= length.value <= ctypes.sizeof(name) or length.value % 2
                or bytes(name)[:length.value - 2] == "OC".encode("utf-16-le")):
            return False
    return True


def _simple_clip(raw, obj, frame):
    parent = obj.container
    if parent is not None and (
        parent.container is not None or parent.get_matrix().get() != SAME or not _unconditional(raw, parent)
        or _clip(raw, parent.raw, frame) != (0, 0, frame.width, frame.height)
    ):
        return None
    return _clip(raw, obj.raw, frame)


BLACK = ((0, 0, 0), (35, 31, 32))  # RGB black and PDFium's conversion of process black


def _color(raw, obj):
    rgba = [ctypes.c_uint() for _ in range(4)]
    if raw.FPDFPageObj_GetFillColor(obj, *rgba) and rgba[3].value == 255:
        return tuple(c.value for c in rgba[:3])
    return None


def black_fill(raw, obj):
    """Cheap screen for black-on-black type in the classification pass."""
    if obj.type == raw.FPDF_PAGEOBJ_PATH:
        fill, stroke = ctypes.c_int(), ctypes.c_int()
        if not raw.FPDFPath_GetDrawMode(obj, fill, stroke) or not fill.value:
            return False
    return _color(raw, obj) in BLACK


def _box(raw, obj, frame):
    fill, stroke = ctypes.c_int(), ctypes.c_int()
    if (raw.FPDFPath_CountSegments(obj) != 5 or not raw.FPDFPath_GetDrawMode(obj, fill, stroke)
            or not fill.value or not _unconditional(raw, obj)):
        return None
    clip = _simple_clip(raw, obj, frame)
    color = _color(raw, obj)
    if not clip or (color not in BLACK and color != (255, 255, 255)):
        return None
    matrix = obj.get_matrix().get()
    if (matrix[1] or matrix[2]) and (matrix[0] or matrix[3]):
        return None
    rect = _rect(raw, lambda i: raw.FPDFPath_GetPathSegment(obj, i))
    if not rect:
        return None
    # Use the fill alone. Object bounds include the stroke outside it.
    a, b, c, d = frame.box(*placed(matrix, rect))
    x, y, u, v = max(0, a), max(0, b), min(frame.width, c), min(frame.height, d)
    # A marked bar can have its own rectangular clip, rounded separately.
    # Require the whole interior and use only the intersection, never a
    # tolerance outside the painted area.
    left, top, right, bottom = clip
    if left > x + 1 or top > y + 1 or right < u - 1 or bottom < v - 1:
        return None
    x, y, u, v = max(x, left), max(y, top), min(u, right), min(v, bottom)
    if u - x >= 4 and v - y >= 4 and (u - x) * (v - y) <= 500_000:
        return (x, y, u, v), color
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
        rotation = (frame.rotation - frame.page_rotate) % 360
        with closing(page.render(scale=3, rotation=rotation, crop=crop, fill_color=(127, 127, 127, 255))) as bitmap:
            image = bitmap.to_pil()
            for i, edges, color in group:
                left, bottom, right, top = (ceil(3 * edge) - start for edge, start in zip(edges, origin))
                region = image if len(group) == 1 else image.crop((left, top, image.width - right, image.height - bottom))
                if region.getextrema() == tuple((c, c) for c in color):
                    confirmed.add(i)
    return confirmed


def _overlaps(box, other):
    x, y, u, v = box
    a, b, c, d = other
    return a < u and x < c and b < v and y < d


def _candidates(raw, objects, frame):
    # Index the display list once. Some editors draw the bar first and
    # then paint matching black type on it. Do not treat ordinary labels
    # or white paragraph backgrounds as covers in that order.
    bands = defaultdict(list)
    paths = []
    for i, obj in enumerate(objects):
        if obj.type == raw.FPDF_PAGEOBJ_PATH and raw.FPDFPath_CountSegments(obj) != 5:
            continue
        bounds = frame.box(*page_bounds(obj))
        if not _overlaps(bounds, (0, 0, frame.width, frame.height)):
            continue
        rows = range(int(max(0, bounds[1]) // BAND_HEIGHT), int(min(frame.height, bounds[3]) // BAND_HEIGHT) + 1)
        if obj.type == raw.FPDF_PAGEOBJ_PATH:
            paths.append((i, rows, bounds))
        elif paths or obj.type == raw.FPDF_PAGEOBJ_TEXT:
            for row in rows:
                bands[row].append((i, bounds))

    candidates = []
    by_run = defaultdict(list)
    for pivot, rows, bounds in paths:
        hits = {j for row in rows for j, other in bands[row] if _overlaps(bounds, other)}
        if not hits or not (cover := _box(raw, objects[pivot], frame)):
            continue
        box, color = cover
        # Later paths and type must leave the final pixels uniform. Keep
        # the veto for pictures, masks and uncertain containers.
        if any(j > pivot and objects[j].type != raw.FPDF_PAGEOBJ_TEXT for j in hits):
            continue
        item = (box, color, set(), set())
        matched = False
        for j in hits:
            obj = objects[j]
            if obj.type != raw.FPDF_PAGEOBJ_TEXT or raw.FPDFTextObj_GetTextRenderMode(obj) != 0:
                continue
            same_black = color in BLACK and _color(raw, obj) == color
            if j > pivot and (not same_black or not _unconditional(raw, obj)):
                continue
            # A clip on the letters themselves can only shrink their ink.
            # Still require a plain cover and an untransformed container.
            if obj.container is not None or not same_black:
                if _simple_clip(raw, obj, frame) != (0, 0, frame.width, frame.height):
                    continue
            elif raw.FPDFPageObj_HasTransparency(obj):
                continue
            by_run[ctypes.cast(obj.raw, ctypes.c_void_p).value].append((item, same_black))
            matched = True
        if matched:
            candidates.append(item)
            if len(candidates) == MAX_COVERS:
                break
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
        for (box, _, full, partial), same_black in matches:
            if not _overlaps(box, ink):
                continue
            x, y, u, v = box
            # Matching black cannot change the fill. It still has to fit
            # completely. For contrasting ink stay a point inside each edge.
            margin = 0 if same_black else 1
            if x + margin <= a and y + margin <= b and c <= u - margin and d <= v - margin:
                full.add(i)
            else:
                partial.add(i)

    confirmed = sorted(_confirmed(page, frame, candidates))
    omitted = set().union(*(candidates[i][2] for i in confirmed))
    counted, reports = set(), []
    for i in confirmed:
        box, _, full, partial = candidates[i]
        # Overlapping bars can touch the same letter. Full coverage wins.
        full -= counted
        partial -= omitted
        partial -= counted
        if full or partial:
            counted.update(full, partial)
            reports.append({"bbox": [round(z, 2) for z in box], "omitted": len(full), "partial": len(partial)})
    return omitted, reports


def covered_letters(page, layer, frame, count):
    """Return layer indices to skip and count-only evidence in page coordinates."""
    from pypdfium2 import PdfiumError, raw

    if (not 0 < count <= 40000 or max(frame.width, frame.height) > 16000
            or raw.FPDFPage_GetAnnotCount(page) != 0):
        return set(), []
    try:
        return _inspect(raw, page, layer, frame, count)
    except (PdfiumError, ValueError, OverflowError, MemoryError):
        return set(), []
