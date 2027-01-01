"""Link explicitly connected numeric markers in the opt-in PDF document roles."""

from collections import Counter, defaultdict
from contextlib import closing
import ctypes
from dataclasses import dataclass, replace
import math
import re

from heocr.contract import Block, Document, Line, time_up
from heocr.pdf.document_roles import _split_safe
from heocr.pdf.frame import frame_of
from heocr.pdf.pdfium_lock import PDFIUM

_MARKER = re.compile(r"[0-9]{1,3}|[ivxlc]{1,6}")  # Arabic numerals, or lower-case Roman ones as endnotes are usually marked
_LINK_LIMIT = 512


@dataclass(frozen=True)
class _Link:
    box: tuple[float, float, float, float]
    dest: tuple[float, float]
    label: str


def _links(pdf, page, page_index):
    import pypdfium2.raw as raw

    frame = frame_of(page)
    cursor, annotation = ctypes.c_int(), raw.FPDF_LINK()
    links = []
    with closing(page.get_textpage()) as text:
        for _ in range(_LINK_LIMIT):
            if not raw.FPDFLink_Enumerate(page.raw, ctypes.byref(cursor), ctypes.byref(annotation)):
                return links
            dest = raw.FPDFLink_GetDest(pdf.raw, annotation)
            rect = raw.FS_RECTF()
            if (not dest or raw.FPDFDest_GetDestPageIndex(pdf.raw, dest) != page_index
                    or not raw.FPDFLink_GetAnnotRect(annotation, ctypes.byref(rect))):
                continue
            flags = [ctypes.c_int() for _ in range(3)]
            coords = [ctypes.c_float() for _ in range(3)]
            if not raw.FPDFDest_GetLocationInPage(dest, *(ctypes.byref(v) for v in [*flags, *coords])):
                continue
            x, y = coords[0].value, coords[1].value
            left, bottom, right, top = rect.left, rect.bottom, rect.right, rect.top
            if (not flags[0].value or not flags[1].value or not all(math.isfinite(n) for n in (x, y, left, bottom, right, top))
                    or not (left < right and bottom < top) or right-left > 24 or top-bottom > 24):
                continue
            label = text.get_text_bounded(left, bottom, right, top).strip()
            if _MARKER.fullmatch(label):
                links.append(_Link(frame.box(left, bottom, right, top), frame.point(x, y), label))
    return []


def _points_at(link, other):
    x, y = link.dest
    left, top, right, bottom = other.box
    # Destination points lie at the edge of a label. Allow rounding between
    # the link rectangle and the independently positioned destination.
    return left - 1 <= x <= right + 1 and top - 1 <= y <= bottom + 1


def _on_line(link, line):
    left, top, right, bottom = link.box
    x, y = (left + right) / 2, (top + bottom) / 2
    x0, y0, x1, y1 = line.bbox
    return x0 - 2 <= x <= x1 + 2 and y0 <= y <= y1


def _anchor_text(line, label):
    if not line.text.endswith(label):
        return ""
    before = line.text[:-len(label)].rstrip()
    return before if before and not before[-1].isdigit() else ""


def _matches(blocks, links):
    body = [(i, j, line) for i, b in blocks if b.source == "text_layer" and _split_safe(b)
            for j, line in enumerate(b.lines)]
    # A margin footnote, or a one-line body note that only a reciprocal link proves to be an endnote.
    notes = [(i, b.lines[0], "footnote" if b.role == "footnote" else "endnote") for i, b in blocks
             if (b.role in ("footnote", "body") and b.source == "text_layer" and not b.note_id
                 and b.lines and len(b.lines) == 1 and b.text == b.lines[0].text)]
    candidates = []
    for link in links:
        anchors = [(i, j, _anchor_text(line, link.label)) for i, j, line in body if _on_line(link, line)]
        if len(anchors) != 1 or not anchors[0][2]:
            continue
        targets = [back for back in links if back.label == link.label
                   and back.box[1] > link.box[3] and _points_at(link, back) and _points_at(back, link)]
        if len(targets) != 1:
            continue
        marker = re.compile(rf"^{re.escape(link.label)}\s+(.+)$")
        matched = [(i, marker.fullmatch(line.text), kind) for i, line, kind in notes if _on_line(targets[0], line)]
        if len(matched) == 1 and matched[0][1]:
            (i, j, text), (note, match, kind) = anchors[0], matched[0]
            candidates.append((i, j, text, note, match[1], link.label, kind))
    anchor_counts = Counter((i, j) for i, j, *_ in candidates)
    note_counts = Counter(c[3] for c in candidates)
    label_counts = Counter(c[5] for c in candidates)
    return [c for c in candidates if anchor_counts[c[0], c[1]] == note_counts[c[3]] == label_counts[c[5]] == 1]


def _piece(block: Block, lines: list[Line], index: int, refs=None):
    box = [fn(line.bbox[i] for line in lines) for i, fn in enumerate((min, min, max, max))]
    flags = [*block.flags, "pdf_footnote_link"] if refs else block.flags
    return replace(block, text="\n".join(line.text for line in lines), lines=lines, bbox=box, flags=flags,
                   note_refs=refs, repairs=block.repairs if index == 0 else [], checks=block.checks if index == 0 else None)


def _split(block, anchors):  # anchors: line index -> (text, note id, kind)
    parts = []
    begin = 0
    for at, (text, note_id, kind) in sorted(anchors.items()):
        if begin < at:
            parts.append(_piece(block, block.lines[begin:at], len(parts)))
        part = _piece(block, [replace(block.lines[at], text=text)], len(parts),
                      [{"kind": kind, "id": note_id, "offset": len(text)}])
        parts.append(part)
        begin = at + 1
    if begin < len(block.lines):
        parts.append(_piece(block, block.lines[begin:], len(parts)))
    return parts


def mark(doc: Document, pdf_bytes: bytes, endnotes: bool = False) -> dict[int, list[_Link]]:
    """Attach reciprocal links. Return the links read successfully, keyed by page."""
    import pypdfium2 as pdfium

    roles = ("footnote", "body") if endnotes else ("footnote",)  # body-line endnotes only when document roles were asked for
    pages = {b.page for b in doc.blocks if b.role in roles and b.source == "text_layer" and b.page is not None}
    if not pages or time_up(doc):
        return {}
    grouped = defaultdict(list)
    for i, block in enumerate(doc.blocks):
        if block.page in pages:
            grouped[block.page].append((i, block))

    linked = {}
    anchors, notes = defaultdict(dict), {}
    try:
        with PDFIUM, closing(pdfium.PdfDocument(pdf_bytes)) as pdf:
            for page_index, blocks in grouped.items():
                if time_up(doc):
                    break
                try:
                    with closing(pdf[page_index]) as page:
                        links = _links(pdf, page, page_index)
                except pdfium.PdfiumError:
                    continue
                linked[page_index] = links
                for i, j, text, note, note_text, label, kind in _matches(blocks, links):
                    note_id = f"pdf-{page_index + 1}-{label}"
                    anchors[i][j] = (text, note_id, kind)
                    block = doc.blocks[note]
                    notes[note] = replace(block, note_id=note_id, text=note_text, role=kind,
                                          lines=[replace(block.lines[0], text=note_text)],
                                          flags=[*block.flags, "pdf_footnote_link"])
    except pdfium.PdfiumError:
        return {}

    if notes:
        if doc._plain_blocks is None:
            doc._plain_blocks = tuple(doc.blocks)
        doc.blocks[:] = [part for i, b in enumerate(doc.blocks)
                         for part in (_split(b, anchors[i]) if i in anchors else [notes.get(i, b)])]
    return linked
