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
from heocr.pdf.pdfium_lock import PDFIUM

PRODUCERS = ("impress", "powerpoint")
ROW_OVERLAP = 0.5  # as the PPTX reader: boxes share a row when their heights overlap by this share
MAX_BLOCKS = 64
STACK_GAP = 1.0  # lines of one shape: the gap between them is at most one line high


def _presentation(body: bytes) -> bool:
    import pypdfium2 as pdfium

    try:
        with PDFIUM, closing(pdfium.PdfDocument(body)) as pdf:
            meta = pdf.get_metadata_dict()
    except pdfium.PdfiumError:
        return False
    return any(name in (meta.get(key) or "").lower() for key in ("Producer", "Creator") for name in PRODUCERS)


def _overlap(a, b, axis: int) -> float:
    return min(a[axis + 2], b[axis + 2]) - max(a[axis], b[axis])


def _line_height(block) -> float:
    """The height of a block's tallest line (the block's own height when it records no lines)."""
    return max((line.bbox[3] - line.bbox[1] for line in block.lines or ()), default=block.bbox[3] - block.bbox[1])


def _stacked(a, b) -> bool:
    """Whether two boxes are lines of one shape: the same column, one right under the other."""
    narrow = min(a[2] - a[0], b[2] - b[0])
    gap = max(a[1], b[1]) - min(a[3], b[3])
    line = min(a[3] - a[1], b[3] - b[1])
    return _overlap(a, b, 0) >= 0.5 * narrow and gap <= STACK_GAP * line


def _shapes(isolated):
    """Group the lines a producer writes one by one back into shapes (stacked boxes in one column)."""
    parent = list(range(len(isolated)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in range(len(isolated)):
        for j in range(i + 1, len(isolated)):
            if _stacked(isolated[i][1].bbox, isolated[j][1].bbox):
                parent[find(i)] = find(j)
    groups: dict[int, list] = {}
    for i, item in enumerate(isolated):
        groups.setdefault(find(i), []).append(item)
    return list(groups.values())


def mark(doc: Document, body: bytes) -> bool:
    """Give role ``textbox`` to shapes that share a row in distinct horizontal slots with another shape."""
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
                        and not _stacked(b.bbox, o.bbox) for _, o in blocks)
        ]
        shapes = []
        for group in _shapes(isolated):
            boxes = [b.bbox for _, b in group]
            shapes.append((group, (min(x[0] for x in boxes), min(x[1] for x in boxes),
                                   max(x[2] for x in boxes), max(x[3] for x in boxes))))
        texts = [b for _, b in blocks if b.kind == "text" and b.text.strip()]
        top = min((b.bbox[1] for b in texts), default=0)
        tall = max((_line_height(b) for b in texts), default=0)
        for group, box in shapes:
            # The slide's title is the topmost, tallest line: a label that shares its row does not make it a box.
            # Lines, not blocks: a producer that writes a shape as one block (Impress) makes a body shape taller.
            if any(b.bbox[1] == top and _line_height(b) >= tall for _, b in group):
                continue
            beside = any(
                other is not group and _overlap(box, obox, 0) < 0
                and _overlap(box, obox, 1) >= ROW_OVERLAP * min(box[3] - box[1], obox[3] - obox[1])
                for other, obox in shapes
            )
            if beside:
                for i, b in group:
                    doc.blocks[i] = replace(b, role="textbox", flags=[*b.flags, "slide_text_box"])
                changed = True
    return changed
