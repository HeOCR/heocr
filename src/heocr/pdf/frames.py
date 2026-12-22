"""Preserve explicitly tagged, positioned text frames in the PDF record."""

from collections import defaultdict
from contextlib import closing
import ctypes
from dataclasses import replace
import math

from heocr.contract import Document, time_up
from heocr.pdf.frame import frame_of
from heocr.pdf.pdfium_lock import PDFIUM


def _type(raw, element) -> str:
    size = raw.FPDF_StructElement_GetRawType(element, None, 0)
    if not 2 <= size <= 128 or size % 2:
        return ""
    value = (ctypes.c_ushort * (size // 2))()
    if raw.FPDF_StructElement_GetRawType(element, value, size) != size:
        return ""
    return bytes(value).decode("utf-16-le", errors="replace").rstrip("\0")


def _frame_box(raw, element):
    boxes = []
    for index in range(raw.FPDF_StructElement_GetAttributeCount(element)):
        attr = raw.FPDF_StructElement_GetAttributeAtIndex(element, index)
        value = raw.FPDF_StructElement_Attr_GetValue(attr, b"BBox") if attr else None
        if not value:
            continue
        if raw.FPDF_StructElement_Attr_CountChildren(value) != 4:
            return None
        box = []
        for index in range(4):
            child = raw.FPDF_StructElement_Attr_GetChildAtIndex(value, index)
            number = ctypes.c_float()
            if not child or not raw.FPDF_StructElement_Attr_GetNumberValue(child, ctypes.byref(number)):
                return None
            box.append(number.value)
        if not all(math.isfinite(n) for n in box) or not (box[0] < box[2] and box[1] < box[3]):
            return None
        boxes.append(tuple(box))
    return boxes[0] if len(boxes) == 1 else None


def _tagged_boxes(page):
    import pypdfium2.raw as raw

    tree = raw.FPDF_StructTree_GetForPage(page.raw)
    if not tree:
        return []
    try:
        limit = 4096
        count = raw.FPDF_StructTree_CountChildren(tree)
        if not 0 < count <= limit:
            return []
        stack = [raw.FPDF_StructTree_GetChildAtIndex(tree, i) for i in range(count)]
        frame = frame_of(page)
        boxes = []
        while stack:
            element = stack.pop()
            if not element:
                continue
            count = raw.FPDF_StructElement_CountChildren(element)
            limit -= 1 + count
            if count < 0 or limit < 0:
                return []
            children = [raw.FPDF_StructElement_GetChildAtIndex(element, i) for i in range(count)]
            # LibreOffice Writer assigns its custom Frame contents tag under a
            # Div with Layout/BBox. A generic Div is insufficient evidence.
            if _type(raw, element) == "Div" and any(
                child and _type(raw, child) == "Frame contents" for child in children
            ):
                if box := _frame_box(raw, element):
                    boxes.append(frame.box(*box))
            stack.extend(children)
        return boxes
    finally:
        raw.FPDF_StructTree_Close(tree)


def _overlaps(a, b):
    return min(a[2], b[2]) > max(a[0], b[0]) and min(a[3], b[3]) > max(a[1], b[1])


def _inside(box, frame):
    return frame[0] <= box[0] < box[2] <= frame[2] and frame[1] <= box[1] < box[3] <= frame[3]


def mark(doc: Document, body: bytes) -> bool:
    """Change roles only where one complete layer block agrees with one frame."""
    import pypdfium2 as pdfium
    import pypdfium2.raw as raw

    if not callable(getattr(raw, "FPDF_StructElement_GetRawType", None)):
        return False
    groups = defaultdict(list)
    for index, block in enumerate(doc.blocks):
        if block.page is not None and block.bbox:
            groups[block.page].append((index, block))
    if not groups or time_up(doc):
        return False

    changed = False
    try:
        with PDFIUM, closing(pdfium.PdfDocument(body)) as pdf:
            if not raw.FPDFCatalog_IsTagged(pdf.raw):
                return False
            for page_index, blocks in groups.items():
                if time_up(doc):
                    break
                try:
                    with closing(pdf[page_index]) as page:
                        boxes = _tagged_boxes(page)
                except pdfium.PdfiumError:
                    continue
                for box in boxes:
                    if sum(_overlaps(other, box) for other in boxes) != 1:
                        continue
                    covered = [(i, block) for i, block in blocks if _overlaps(block.bbox, box)]
                    if len(covered) != 1:
                        continue
                    index, block = covered[0]
                    if (block.kind == "text" and block.role == "body" and block.source == "text_layer"
                            and block.text.strip() and _inside(block.bbox, box)):
                        doc.blocks[index] = replace(block, role="textbox", flags=[*block.flags, "tagged_text_frame"])
                        changed = True
    except pdfium.PdfiumError:
        pass
    return changed
