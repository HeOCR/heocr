"""Mark the text boxes of a slide exported to PDF by a presentation program.

A slide PDF from Impress or PowerPoint keeps each shape's text as its own layer block, but writes no
frame tag that tells a text box from the rest (the tagged-frame pass in ``frames`` needs one). The
PPTX reader calls native text boxes that sit side by side on one row ``textbox``; this applies the
same geometry to those PDFs, and only to them: the document's producer must be a presentation
program, so two columns of an ordinary page are never taken for boxes.
"""

from contextlib import closing
from dataclasses import replace

from heocr.contract import Document, time_up

PRODUCERS = ("impress", "powerpoint")
ROW_OVERLAP = 0.5  # as the PPTX reader: boxes share a row when their heights overlap by this share
MAX_BLOCKS = 64


def _presentation(body: bytes) -> bool:
    import pypdfium2 as pdfium

    try:
        with closing(pdfium.PdfDocument(body)) as pdf:
            meta = pdf.get_metadata_dict()
    except pdfium.PdfiumError:
        return False
    return any(name in (meta.get(key) or "").lower() for key in ("Producer", "Creator") for name in PRODUCERS)


def _overlap(a, b, axis: int) -> float:
    return min(a[axis + 2], b[axis + 2]) - max(a[axis], b[axis])


def mark(doc: Document, body: bytes) -> bool:
    """Give role ``textbox`` to isolated body blocks that share a row in distinct horizontal slots."""
    pages: dict[int, list] = {}
    for index, block in enumerate(doc.blocks):
        if block.page is not None and block.bbox:
            pages.setdefault(block.page, []).append((index, block))
    if not pages or time_up(doc) or not _presentation(body):
        return False
    changed = False
    for blocks in pages.values():
        if len(blocks) > MAX_BLOCKS:
            continue
        isolated = [
            (i, b) for i, b in blocks
            if b.kind == "text" and b.role == "body" and b.source == "text_layer" and b.text.strip()
            and not any(o is not b and _overlap(b.bbox, o.bbox, 0) > 0 and _overlap(b.bbox, o.bbox, 1) > 0
                        for _, o in blocks)
        ]
        for i, b in isolated:
            beside = any(
                o is not b and _overlap(b.bbox, o.bbox, 0) < 0
                and _overlap(b.bbox, o.bbox, 1) >= ROW_OVERLAP * min(b.bbox[3] - b.bbox[1], o.bbox[3] - o.bbox[1])
                for _, o in isolated
            )
            if beside:
                doc.blocks[i] = replace(b, role="textbox", flags=[*b.flags, "slide_text_box"])
                changed = True
    return changed
