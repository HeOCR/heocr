"""What a PDF's clipping paths hide.

A page can draw more than it shows: a program that prints one long page as many draws all of it on every page, each
time clipped to that page's part. A viewer shows nothing outside an object's clipping paths, so heocr does not read it.

pdfium gives an object's bounds and its clipping paths in one space, at page level and inside a form alike. A path is
taken by its bounding box, which holds all it shows, so only what is surely hidden counts as such: where the clipping is
not known, the text is kept. So it is with a path that has no area, with clipping by letters (text render modes 4 to 7),
and with the clipping of a form as a whole, which is not on the objects inside it.
"""

import ctypes

Box = tuple[float, float, float, float]


def clip_box(raw, obj) -> Box | None:
    """The box (left, bottom, right, top) that holds all an object shows, or None when nothing clips it. It can be empty:
    left past right, or bottom past top."""
    clip = raw.FPDFPageObj_GetClipPath(obj)
    if not clip:
        return None
    out = None
    x, y = ctypes.c_float(), ctypes.c_float()
    for path in range(max(0, raw.FPDFClipPath_CountPaths(clip))):
        xs, ys = [], []
        for i in range(max(0, raw.FPDFClipPath_CountPathSegments(clip, path))):
            if raw.FPDFPathSegment_GetPoint(raw.FPDFClipPath_GetPathSegment(clip, path, i), ctypes.byref(x), ctypes.byref(y)):
                xs.append(x.value)
                ys.append(y.value)
        if xs and min(xs) < max(xs) and min(ys) < max(ys):  # a point or a line is a slip of the program that wrote it
            box = min(xs), min(ys), max(xs), max(ys)
            out = box if out is None else (max(out[0], box[0]), max(out[1], box[1]), min(out[2], box[2]), min(out[3], box[3]))
    return out


def hidden(raw, obj) -> bool:
    """Whether an object lies wholly outside its clipping paths."""
    box = clip_box(raw, obj)
    if box is None:
        return False
    left, bottom, right, top = (ctypes.c_float() for _ in range(4))
    if not raw.FPDFPageObj_GetBounds(obj, ctypes.byref(left), ctypes.byref(bottom), ctypes.byref(right), ctypes.byref(top)):
        return False
    return (max(left.value, box[0]) >= min(right.value, box[2]) or max(bottom.value, box[1]) >= min(top.value, box[3])) \
        and left.value < right.value and bottom.value < top.value
