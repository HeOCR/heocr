"""Pages whose stated size cannot be right, given the size their picture plausibly has.

A scan without a resolution can say 1 dpi, as some TIFF files do, and a converter that believes it makes a PDF page of 1,240
inches; one that takes 10,000 dpi makes a page the size of a pea. pdfium cannot render the first at any usual resolution, and
every distance in points is wrong on both. Such a page, when one picture covers it, is scaled in the loaded copy of the
document before anything looks at it, so the rest of the route meets an ordinary page. The file itself is not touched.

A page of text or drawings keeps its size: its letters are read by their size against each other, and it may be a real plan.
"""
from __future__ import annotations

import ctypes
import math

from heocr.images import ASSUMED_DPI, MAX_DPI
from heocr.ocr.regions import MAX_RENDER_PIXELS

LARGEST = 200 * 72.0  # points: the largest page the PDF format knows
LARGE, LOW_DPI = 30 * 72.0, 40.0  # a page this large, with fewer dots of its picture to the inch, is no scan's size either ...
SMALL = 3 * 72.0  # ... nor one this small with more than ``MAX_DPI``
COVERS = 0.85  # of the page: its picture
SHEET = 841.89  # points: the longer side of A4
USUAL_DPI = (72, 75, 96, 100, 150, 200, 240, 300, 400, 600)
NEAR = 0.04  # a picture whose longer side is an A4 sheet's at a usual resolution, give or take this much, has that resolution
MAX_RENDER_SIDE = 32_000  # Tesseract reads no image with a longer side


def render_scale(page, scale: float, *, max_side: int = MAX_RENDER_SIDE) -> float:
    """Cap a PDF render's pixel area and longest side, in pixels per point."""
    width, height = page.get_size()
    if width * height * scale * scale > MAX_RENDER_PIXELS:
        scale = (MAX_RENDER_PIXELS / (width * height)) ** 0.5
    return min(scale, min(max_side, MAX_RENDER_SIDE) / max(width, height, 1e-6))


def plausible_dpi(pixels: int) -> float:
    """The resolution of a page whose longer side has this many pixels: an A4 sheet's, when that is one scanners and cameras give."""
    fits = pixels / (SHEET / 72)
    for dpi in USUAL_DPI:
        if abs(fits / dpi - 1) <= NEAR:
            return float(dpi)
    return fits if USUAL_DPI[0] <= fits <= USUAL_DPI[-1] else float(ASSUMED_DPI)


def correct_sizes(pdf, pages: int) -> dict[int, dict]:
    """Scale the pages of impossible size, and say which: by page, the stated size in points, and the resolution they now have."""
    from pypdfium2 import PdfiumError

    corrected = {}
    for index in range(pages):
        try:
            width, height = pdf.get_page_size(index)
            longer = max(width, height)
            if SMALL <= longer <= LARGE or min(width, height) <= 0:
                continue
            page = pdf[index]
        except PdfiumError:
            continue  # the page is reported when it is read
        try:
            dpi = _corrected(page, longer)
        except PdfiumError:
            continue
        finally:
            page.close()
        if dpi is not None:
            corrected[index] = {"stated_size": [round(width, 2), round(height, 2)], "dpi": round(dpi, 1)}
    return corrected


def _corrected(page, longer: float) -> float | None:
    import pypdfium2.raw as raw

    from heocr.pdf.forms import page_bounds
    from heocr.pdf.frame import visible_box

    x0, y0, x1, y1 = visible_box(page)
    area, pixels = 0.0, (0, 0)
    for count, obj in enumerate(page.get_objects(max_depth=8)):
        if count >= 2000:
            break
        if obj.type != raw.FPDF_PAGEOBJ_IMAGE:
            continue
        a, b, c, d = page_bounds(obj)
        covers = max(0.0, min(c, x1) - max(a, x0)) * max(0.0, min(d, y1) - max(b, y0))
        if covers > area:
            area, pixels = covers, obj.get_px_size()
            across = max(c - a, d - b)
    if area < COVERS * (x1 - x0) * (y1 - y0) or not max(pixels):
        return None
    stated = max(pixels) / across * 72
    if not (longer > LARGEST or longer > LARGE and stated < LOW_DPI or longer < SMALL and stated > MAX_DPI):
        return None
    dpi = plausible_dpi(max(pixels))
    factor = stated / dpi
    if not math.isfinite(factor) or factor <= 0:
        return None
    matrix = raw.FS_MATRIX(factor, 0, 0, factor, -x0 * factor, -y0 * factor)
    if not raw.FPDFPage_TransFormWithClip(page, ctypes.byref(matrix), None):
        return None
    raw.FPDFPage_TransformAnnots(page, factor, 0, 0, factor, -x0 * factor, -y0 * factor)
    box = 0.0, 0.0, (x1 - x0) * factor, (y1 - y0) * factor
    page.set_mediabox(*box)
    page.set_cropbox(*box)
    return dpi
