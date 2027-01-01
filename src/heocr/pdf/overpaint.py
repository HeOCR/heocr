"""A covered pass of native type, painted again on the same baseline.

A fill alone is never evidence of a duplicate. Work only with direct page objects,
in paint order, and compare the glyph boxes and font of each complete run. A
match needs a common translation across a substantial, overlapping line.
"""

from collections import defaultdict
import ctypes
from dataclasses import dataclass

from heocr.pdf.clip import Box


def _address(obj):
    return ctypes.cast(obj, ctypes.c_void_p).value


def _plain(raw, obj):
    # PDFium returns a handle even when there is no clipping data (-1 paths).
    # Zero paths can still mean a text clip. Do not treat it as clear.
    clip = raw.FPDFPageObj_GetClipPath(obj)
    return (not raw.FPDFPageObj_HasTransparency(obj)
            and clip and raw.FPDFClipPath_CountPaths(clip) == -1)


def _ordinary_marks(raw, obj):
    count = raw.FPDFPageObj_CountMarks(obj)
    if not 0 <= count <= 16:
        return False
    for index in range(count):
        mark = raw.FPDFPageObj_GetMark(obj, index)
        name, size = (raw.FPDF_WCHAR * 32)(), ctypes.c_ulong()
        if (not raw.FPDFPageObjMark_GetName(mark, name, ctypes.sizeof(name), ctypes.byref(size))
                or size.value > ctypes.sizeof(name) or bytes(name)[:size.value] == b"O\0C\0\0\0"):
            return False  # e.g. text on an optional layer
    return True


def _color(raw, obj):
    rgba = [ctypes.c_uint() for _ in range(4)]
    if raw.FPDFPageObj_GetFillColor(obj, *map(ctypes.byref, rgba)):
        return tuple(c.value for c in rgba)
    return (0, 0, 0, 0)


def _paper(raw, obj):
    fill, stroke = ctypes.c_int(), ctypes.c_int()
    if (raw.FPDFPath_CountSegments(obj) != 5
            or not raw.FPDFPath_GetDrawMode(obj, ctypes.byref(fill), ctypes.byref(stroke))
            or not fill.value or stroke.value or not _plain(raw, obj)
            or raw.FPDFPageObj_CountMarks(obj) != 0 or _color(raw, obj) != (255, 255, 255, 255)):
        return False
    matrix = raw.FS_MATRIX()
    if not raw.FPDFPageObj_GetMatrix(obj, ctypes.byref(matrix)) or matrix.b or matrix.c:
        return False
    points = []
    x, y = ctypes.c_float(), ctypes.c_float()
    for i in range(5):
        seg = raw.FPDFPath_GetPathSegment(obj, i)
        kind = raw.FPDF_SEGMENT_LINETO if i else raw.FPDF_SEGMENT_MOVETO
        if (raw.FPDFPathSegment_GetType(seg) != kind
                or not raw.FPDFPathSegment_GetPoint(seg, ctypes.byref(x), ctypes.byref(y))):
            return False
        points.append((x.value, y.value))
    return (points[0] == points[-1] and len(set(points)) == 4
            and all(x == a or y == b for (x, y), (a, b) in zip(points, points[1:])))


@dataclass
class _Run:
    address: int
    box: Box
    font: int
    color: tuple[int, int, int]
    glyphs: list[tuple[int, Box]]


def _copy(a, b, dx):
    if not a.font or a.font != b.font or a.color != b.color or len(a.glyphs) != len(b.glyphs) or not a.glyphs:
        return False
    return all(code == other and all(abs(x + delta - y) < 0.03
                                     for x, delta, y in zip(box, (dx, 0, dx, 0), new))
               for (code, box), (other, new) in zip(a.glyphs, b.glyphs))


def _matches(before, after):
    """One complete matching line, including punctuation and superscripts in their own runs."""
    if not before or len(before) > len(after) or len(after) > 128:
        return None
    before.sort(key=lambda r: r.box[0])
    after.sort(key=lambda r: r.box[0])
    matches = []
    for start in range(len(after) - len(before) + 1):
        dx = after[start].box[0] - before[0].box[0]
        if abs(dx) >= 2 and all(_copy(a, b, dx) for a, b in zip(before, after[start:])):
            matches.append(round(dx, 1))
    return matches[0] if len(matches) == 1 else None


def _runs(raw, objects, pivot, cover):
    left, bottom, right, top = cover
    obstacles = []
    runs = {}
    for i, obj in enumerate(objects):
        if i == pivot:
            continue
        x, y, u, v = box = obj.get_bounds()
        if u <= left or x >= right or v <= bottom or y >= top:
            continue
        if obj.type != raw.FPDF_PAGEOBJ_TEXT:
            if i > pivot:
                obstacles.append(box)
            continue
        if x >= u or y >= v:
            continue
        obj = obj.raw
        m = raw.FS_MATRIX()
        red, green, blue, alpha = _color(raw, obj)
        if (not _plain(raw, obj) or raw.FPDFTextObj_GetTextRenderMode(obj) != 0
                or not raw.FPDFPageObj_GetMatrix(obj, ctypes.byref(m)) or m.b or m.c or min(m.a, m.d) <= 0
                or max(red, green, blue) > 64 or alpha != 255 or not _ordinary_marks(raw, obj)):
            if i > pivot:
                obstacles.append(box)
            continue
        run = _Run(_address(obj), box, _address(raw.FPDFTextObj_GetFont(obj)), (red, green, blue), [])
        runs[run.address] = (round(m.f, 1), i > pivot, run)
    if len(obstacles) > 16:
        return {}
    for key, (_, _, run) in list(runs.items()):
        a, b, c, d = run.box
        if any(x < c and u > a and v > b and y < d for x, y, u, v in obstacles):
            del runs[key]
    return runs


def covered_pass(page, textpage, frame, count):
    """Return skipped object addresses and geometry only. No source strings leave this function."""
    from pypdfium2 import PdfiumError, raw

    if frame.page_rotate or count < 8 or count > 40000 or raw.FPDFPage_CountObjects(page) > 5000:
        return set(), []
    try:
        return _covered(raw, page, textpage, frame, count)
    except PdfiumError:
        return set(), []  # uncertain bounds


def _covered(raw, page, textpage, frame, count):
    objects = list(page.get_objects(max_depth=1))
    covers = [i for i, obj in enumerate(objects) if obj.type == raw.FPDF_PAGEOBJ_PATH
              and i and i + 1 < len(objects) and _paper(raw, obj.raw)
              and obj.get_bounds()[3] - obj.get_bounds()[1] >= 12]
    if len(covers) != 1:
        return set(), []
    pivot = covers[0]
    left, bottom, right, top = cover = objects[pivot].get_bounds()
    x, y, u, v = frame.box(*cover)
    if not (0 <= x < u <= frame.width and 0 <= y < v <= frame.height):
        return set(), []
    runs = _runs(raw, objects, pivot, cover)
    if len({side for _, side, _ in runs.values()}) < 2:
        return set(), []
    # A leading space can extend outside the paper. Every ink box must be inside it.
    blocked = set()
    for index in range(count):
        item = runs.get(_address(raw.FPDFText_GetTextObject(textpage, index)))
        if item is None:
            continue
        baseline, _, run = item
        code = raw.FPDFText_GetUnicode(textpage, index)
        if not 0 < code < 0x110000 or raw.FPDFText_HasUnicodeMapError(textpage, index) != 0:
            blocked.add(baseline)
        elif not chr(code).isspace():
            x, y, u, v = box = textpage.get_charbox(index)
            if not (left <= x < u <= right and bottom <= y < v <= top):
                blocked.add(baseline)
            run.glyphs.append((code, box))
    lines = defaultdict(lambda: ([], []))
    for y, side, run in runs.values():
        if y not in blocked and run.glyphs:
            lines[y][side].append(run)
    # A short run (a reference digit for instance) needs the same translation
    # as a longer overlapping line under this very rectangle.
    matches = [(a, dx) for a, b in lines.values() if (dx := _matches(a, b)) is not None]
    shifts = {dx for a, dx in matches if abs(dx) < a[-1].box[2] - a[0].box[0]
              and sum(chr(c).isalnum() for run in a for c, _ in run.glyphs) >= 4}
    found = [run for a, dx in matches if dx in shifts for run in a]
    if not found:
        return set(), []
    report = {"bbox": [round(z, 2) for z in frame.box(*cover)], "objects": len(found),
              "chars": sum(len(run.glyphs) for run in found)}
    return {run.address for run in found}, [report]



def paragraph_with_notes(table, covers):
    """A repainted sentence beside short margin notes can suggest a grid of aligned rows.
    Prefer lines when only the prose column has figures. Ruled tables never come here.
    """
    if not table.bbox or not table.cells:
        return False
    x, y, u, v = table.bbox
    if not any(left <= x + 0.1 and top <= y + 0.1 and right >= u - 0.1 and bottom >= v - 0.1
               for left, top, right, bottom in (cover["bbox"] for cover in covers)):
        return False
    for col, cells in enumerate(zip(*table.cells)):
        if not any(len(c.text.split()) >= 5 and c.text.rstrip().endswith((".", ":", ";")) for c in cells):
            continue
        labels = [c.text for row in table.cells for j, c in enumerate(row) if j != col and c.text.strip()]
        if labels and all(len(t.split()) <= 3 and not any(ch.isdigit() for ch in t) for t in labels):
            return True
    return False
