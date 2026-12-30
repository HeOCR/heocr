"""Page content a viewer paints separately from the PDF text layer."""

import ctypes
from contextlib import closing

from heocr.contract import Block, Line, Unread
from heocr.pdf.lines import build_lines, is_rtl


def _optional(raw, obj):
    for i in range(raw.FPDFPageObj_CountMarks(obj)):
        mark = raw.FPDFPageObj_GetMark(obj, i)
        size = ctypes.c_ulong()
        name = (ctypes.c_ushort * 3)()
        if (raw.FPDFPageObjMark_GetName(mark, name, 6, ctypes.byref(size))
                and bytes(name) == b"O\0C\0\0\0"):
            yield mark


def hide_disabled(page, doc, index):
    """Ask PDFium which optional-content marks are enabled in the opening view.

    Paint a black square per marked object on a separate load of the same page,
    with its own content disabled. A white sample means PDFium suppressed that
    square. This also works for white type, covered objects and repeated names.
    Nothing is saved to the PDF. Keep the source objects alive until rendering.
    """
    import pypdfium2 as pdfium
    import pypdfium2.raw as raw

    from heocr.pdf.frame import visible_box

    marked = [(obj, marks) for obj in page.get_objects(max_depth=8)
              if (marks := list(_optional(raw, obj)))]
    if not marked:
        return
    with closing(page.pdf[index]) as probe:
        for obj in probe.get_objects(max_depth=1):
            raw.FPDFPageObj_SetIsActive(obj, False)
        left, bottom, right, top = visible_box(probe)
        step = (right - left) / len(marked)
        for i, (_, marks) in enumerate(marked):
            rect = raw.FPDFPageObj_CreateNewRect(left + i * step, bottom, step, top - bottom)
            if not rect or not all(raw.FPDFPageObj_AddExistingMark(rect, mark) for mark in marks):
                if rect:
                    raw.FPDFPageObj_Destroy(rect)
                raise pdfium.PdfiumError("Could not check PDF layer visibility")
            raw.FPDFPath_SetDrawMode(rect, raw.FPDF_FILLMODE_ALTERNATE, False)
            raw.FPDFPageObj_SetFillColor(rect, 0, 0, 0, 255)
            raw.FPDFPage_InsertObject(probe, rect)
        width = len(marked) * 4
        with closing(pdfium.PdfBitmap.new_native(width, 4, raw.FPDFBitmap_Gray)) as bitmap:
            bitmap.fill_rect((255, 255, 255, 255), 0, 0, width, 4)
            raw.FPDF_RenderPageBitmap(bitmap, probe, 0, 0, width, 4, (-probe.get_rotation() // 90) % 4, 0)
            for i, (obj, _) in enumerate(marked):
                if bitmap.buffer[2 * bitmap.stride + 4 * i + 2] > 127:
                    raw.FPDFPageObj_SetIsActive(obj, False)
                    if "pdf_hidden_layer" not in doc.flags:
                        doc.flags.append("pdf_hidden_layer")
                        doc.unread.append(Unread(scope="document", reason="pdf_hidden_layer",
                                                 detail="Optional content invisible in the opening view was omitted."))


def painted_letters(page, index, indices, frame):
    """Isolate normal appearances on a disposable page. In particular don't
    read /Contents, /V, or the page behind the widget as its painted value.
    """
    import pypdfium2 as pdfium
    import pypdfium2.raw as raw

    from heocr.pdf.reader import page_text

    with closing(pdfium.PdfDocument.new()) as scratch:
        scratch.import_pages(page.pdf, [index])
        with closing(scratch[0]) as copy:
            for i in reversed(range(raw.FPDFPage_GetAnnotCount(copy))):
                if i not in indices:
                    raw.FPDFPage_RemoveAnnot(copy, i)
            for obj in list(copy.get_objects(max_depth=1)):
                copy.remove_obj(obj)
                obj.close()
            copy.gen_content()
            if raw.FPDFPage_Flatten(copy, 0) != 1:
                return []
        with closing(scratch[0]) as flat:
            flat.set_rotation(frame.rotation)
            return page_text(flat).atoms


def inside(atoms, box):
    x, y, right, bottom = box
    chosen = [a for a in atoms if x <= (a.x0 + a.x1) / 2 <= right and y <= (a.y0 + a.y1) / 2 <= bottom]
    return "\n".join(line.text for line in build_lines(chosen).lines).strip()


def place(doc, record, box, value, flag):
    """Keep a flattened copy, otherwise insert by position beside the nearest label."""
    x, y, right, bottom = box
    pos = len(doc.blocks)
    nearest = float("inf")
    anchor = None
    for i, block in enumerate(doc.blocks):
        if block.page != record.index or not block.bbox:
            continue
        if block.cells:
            runs = (c for row in block.cells for c in row)
        else:
            runs = block.lines or [block]
        for run in runs:
            left, top, end, base = run.bbox or block.bbox
            if base <= y or top >= bottom:
                if top >= bottom and nearest == float("inf"):
                    pos = min(i, pos)
                continue
            if (end > x and left < right and value.split() and
                    (" " + " ".join(value.split()) + " ") in (" " + " ".join(run.text.split()) + " ")):
                return
            gap = max(left - right, x - end, 0)
            if gap < nearest:
                nearest = gap
                pos = i + 1
                anchor = (block, run)
    # Two label rows can share one paragraph. Attach the answer to its row
    # before paragraph reflow, preserving the original physical line order.
    if anchor and flag == "pdf_widget":
        block, run = anchor
        if (block.lines and len(block.lines) > 1 and block.source == "text_layer" and not block.note_refs
                and block.text == "\n".join(line.text for line in block.lines) and "\n" not in value):
            run.text += " " + value
            run.bbox = _union(run.bbox, box)
            block.bbox = _union(block.bbox, box)
            block.text = "\n".join(line.text for line in block.lines)
            run.flags.append(flag)
            if flag not in block.flags:
                block.flags.append(flag)
            record.coverage["selection_safe"] = False
            return
    direction = "rtl" if is_rtl(value) else "ltr"
    doc.blocks.insert(pos, Block(kind="text", text=value, source="text_layer", page=record.index, tool="heocr.pdf",
                                 direction=direction, bbox=box, flags=[flag], lines=[Line(value, box, direction)]))
    record.coverage["selection_safe"] = False


def _union(a, b):
    return [min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3])]
