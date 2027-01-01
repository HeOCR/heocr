"""Recover line boundaries from an intact HeOCR search layer, without another OCR pass."""

from __future__ import annotations

import ctypes
import math
import re
import unicodedata
from collections import Counter
from contextlib import closing
from itertools import groupby

from heocr.contract import Block, Cell, Line, Page
from heocr.page_geometry import union
from heocr.pdf.frame import frame_of
from heocr.pdf.search_font import LINE_FRACTION


def _value(mark, key, limit):
    import pypdfium2.raw as raw

    size = ctypes.c_ulong()
    get = raw.FPDFPageObjMark_GetParamBlobValue
    if not get(mark, key, None, 0, size) or not 0 < size.value <= limit:
        raise ValueError("Missing or oversize search line property")
    buf = (ctypes.c_ubyte * size.value)()
    if not get(mark, key, buf, size.value, size):
        raise ValueError("Cannot read search line property")
    return bytes(buf)


def _characters(text):
    # PDFium can mirror brackets, normalize ligatures, reorder points and
    # insert spaces. A stale alternate spelling must not replace other words.
    # PDFium also mirrors curly quotes and exposes a hyphen at a
    # line break as a soft break (STX).
    text = text.translate(str.maketrans("“‘\x02", "”’-"))
    return Counter(ch for ch in unicodedata.normalize("NFKD", text)
                   if not ch.isspace() and not unicodedata.mirrored(ch) and unicodedata.category(ch) != "Cf")


def _lines(page, textpage):
    import pypdfium2.raw as raw

    frame = frame_of(page)
    for obj in page.get_objects(filter=[raw.FPDF_PAGEOBJ_TEXT], textpage=textpage):
        if (obj.level or raw.FPDFTextObj_GetTextRenderMode(obj) != 3 or raw.FPDFPageObj_CountMarks(obj) != 1
                or obj.get_font().get_base_name() != "HeOCRBlank"):
            raise ValueError("Mixed text layer")
        mark = raw.FPDFPageObj_GetMark(obj, 0)
        group, rtl, role, cell, rows = _value(mark, b"HeOCRLine", 64).decode("ascii").split("/")
        alt = _value(mark, b"Alt", 65536)
        text = alt[2:].decode("utf-16-be")
        if (not alt.startswith(b"\xfe\xff") or not group.isdecimal() or rows not in ("0", "1") or rtl not in ("0", "1")
                or role not in ("body", "header", "footer", "footnote", "textbox", "endnote", "navigation")
                or _characters(obj.extract()) != _characters(text)):
            raise ValueError("Inconsistent search line")
        # Use the recorded baseline and em height. The font renderer adds
        # a small overshoot to glyph bounds, enough to change paragraph gaps.
        box = list(frame.box(*obj.get_bounds()))
        matrix = obj.get_matrix()
        _, baseline = frame.point(matrix.e, matrix.f)
        # A scan with implausible dimensions may already have been scaled
        # by pagesize.correct_sizes in the loaded copy.
        size = obj.get_font_size() * math.hypot(matrix.c, matrix.d)
        if box[1] <= baseline <= box[3] and abs(box[3] - box[1] - size) < size * .02:
            centre = baseline - .3 * size
            half = size / (2 * LINE_FRACTION)
            box[1], box[3] = centre - half, centre + half
        yield (group, role, rows), cell, Line(text, box, "rtl" if rtl == "1" else "ltr")


def read_layer(doc, index, page):
    import pypdfium2 as pdfium

    try:
        with closing(page.get_textpage()) as textpage:
            lines = list(_lines(page, textpage))
        blocks = list(_blocks(lines, index))
    except (ValueError, pdfium.PdfiumError):
        return False
    if not lines:
        return False
    chars = sum(len(line.text) for _, _, line in lines)
    doc.blocks.extend(blocks)
    doc.pages.append(Page(index, *page.get_size(), "T1", "text_layer",
                          {"text_objects": len(lines), "fonts": ["HeOCRBlank"]},
                          {"chars_total": chars, "chars_read": chars}, ["text_layer_is_ocr", "heocr_search_layer"]))
    return True


def _join_words(entries):
    for cell, group in groupby(entries, key=lambda item: item[1]):
        if not re.fullmatch(r"w[0-9]+", cell):
            yield from group
            continue
        words = [line for _, _, line in group]
        box = list(union(word.bbox for word in words))
        yield None, "-", Line(" ".join(word.text for word in words), box, words[0].direction)


def _blocks(lines, index):
    # Limit sparse tables from untrusted PDF properties before allocating cells.
    remaining = 100000
    for (_, role, rows), group in groupby(lines, key=lambda entry: entry[0]):
        entries = list(_join_words(group))
        part = [line for _, _, line in entries]
        box = list(union(line.bbox for line in part))
        if all(cell == "-" for _, cell, _ in entries):
            yield Block("text", "\n".join(line.text for line in part), role=role, page=index, bbox=box,
                        source="text_layer", tool="pypdfium2", direction=part[0].direction, lines=part,
                        flags=["ocr_rows"] if rows == "1" else [])
            continue
        # A title can occupy a single cell above rows with several cells.
        # Validate every declared width before allocating the grid.
        widths = {}
        positions = []
        height = None
        for _, location, line in entries:
            if not re.fullmatch(r"[0-9]+(?:,[0-9]+){3}", location):
                raise ValueError("Invalid search layer cell")
            i, j, nr, nc = map(int, location.split(","))
            if height is None:
                height = nr
            if nr != height or i >= nr or j >= nc or widths.setdefault(i, nc) != nc:
                raise ValueError("Invalid search layer table bounds")
            positions.append((i, j, line))
        # Empty rows have no text objects. Allow for the widest row there.
        width = max(widths.values())
        remaining -= height * width
        if remaining < 0:
            raise ValueError("Oversize search layer table")
        cells = [[Cell("") for _ in range(widths.get(i, width))] for i in range(height)]
        for i, j, line in positions:
            c = cells[i][j]
            c.text = f"{c.text}\n{line.text}" if c.text else line.text
            c.bbox = list(union([c.bbox, line.bbox])) if c.bbox else line.bbox
        yield Block("table", cells=cells, role=role, page=index, bbox=box, source="text_layer", tool="pypdfium2")
