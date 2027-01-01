"""Corroborate an exposed body line with other pages of the same PDF."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import re

from heocr.contract import Block, Line, Page
from heocr.pdf.document_roles import _group, _split_safe


@dataclass(frozen=True)
class Edge:
    line: Line
    centre: float
    distance: float
    height: float
    neighbour: str
    number: int | None


def _edge(blocks: list[Block], page: Page, top: bool, options: dict) -> Edge | None:
    # Work after the ordinary margin pass. A folio can share the baseline
    # of a short title already in the header.
    body = [b for b in blocks if b.role == "body" and (b.text.strip() or b.cells)]
    if not body or any(b.half or not b.bbox for b in body):
        return None
    if options.get("join_tables") and any(b.kind == "table" for b in body):
        return None  # A joined table may leave this page with no anchor for its margins.
    block = body[0 if top else -1]
    if not _split_safe(block) or block.fields or block.bidi_runs or "ocr_rows" in block.flags:
        return None
    line = block.lines[0 if top else -1]
    left, y, right, bottom = line.bbox
    height = bottom - y
    depth = (bottom if top else page.height - y) / page.height
    if not (0 < height <= .035 * page.height and 0 < depth <= .18 and 0 < right - left <= .85 * page.width):
        return None
    text = " ".join(line.text.split())
    digits = re.fullmatch(r"[-–—]?\s*([1-9][0-9]{0,3})\s*[-–—]?", text)
    number = int(digits[1]) if digits else None
    if number is not None:
        if not options.get("page_folios") or page.signals.get("margin_line_numbers"):
            return None
    elif (not options.get("running_lines") or not 4 <= len(text) <= 80 or any(c.isdigit() for c in text)
          or not re.search("[א-ת]", text) or text.endswith((":", "?", "!", ".", ","))):
        return None

    # A real row, note or label at the same height blocks the whole decision.
    other = [(l.bbox, l.text) for l in block.lines if l is not line and l.text.strip()]
    other.extend((b.bbox, b.text or str(b.cells[0][0].text if b.cells and b.cells[0] else ""))
                 for b in body if b is not block)
    if not other:
        return None
    gap, neighbour = min((box[1] - bottom if top else y - box[3], s) for box, s in other)
    if gap < (.35 if number is not None else .25) * height:
        return None
    return Edge(line, (left + right) / (2 * page.width), depth, height / page.height, neighbour, number)


def _confirmed(index: int, edges: dict[int, Edge], top: bool) -> bool:
    edge = edges[index]
    numeric = edge.number is not None
    # Compare nearby physical pages, including alternating sides. Never
    # fill a gap or rewrite a number. A restart needs its own witnesses.
    matches = []
    for j in range(index - 6, index + 7):
        peer = edges.get(j)
        if not peer or (peer.number is not None) != numeric:
            continue
        if abs(peer.distance - edge.distance) > (.032 if numeric else .012):
            continue
        if not .55 <= peer.height / edge.height <= 1.8:
            continue
        apart = abs(peer.centre - edge.centre)
        if numeric:
            if peer.number - edge.number != j - index:
                continue
            if (j - index) % 2:
                apart = min(apart, abs(1 - peer.centre - edge.centre))
        elif peer.line.text.split() != edge.line.text.split():
            continue
        if apart <= (.085 if numeric else .025):
            matches.append(j)
    if len(matches) < 4 or len({edges[j].neighbour for j in matches}) < 3:
        return False
    # The first letterhead of a run stays in the body. Require a matching
    # earlier occurrence, including its placement, on this or the opposite side.
    return numeric or not top or any(j in matches for j in (index - 1, index - 2))


def mark(groups: dict[int, list[Block]], pages: dict[int, Page], options: dict) -> None:
    if len(groups) < 4:
        return
    marks = defaultdict(dict)
    for role in ("header", "footer"):
        top = role == "header"
        edges = {i: edge for i, blocks in groups.items()
                 if (edge := _edge(blocks, pages[i], top, options)) is not None}
        for i, edge in edges.items():
            if _confirmed(i, edges, top):
                marks[i][id(edge.line)] = role

    for i, roles in marks.items():
        result = []
        for b in groups[i]:
            if _split_safe(b) and any(id(l) in roles for l in b.lines):
                result.extend(_group(b, [roles.get(id(l), "body") for l in b.lines]))
            else:
                result.append(b)
        if any(b.role == "body" and (b.text.strip() or b.cells) for b in result):
            groups[i] = sorted(result, key=lambda b: {"header": 0, "footnote": 2, "footer": 3}.get(b.role, 1))
            if "document_roles_ordered" not in pages[i].flags:
                pages[i].flags = [*pages[i].flags, "document_roles_ordered"]
