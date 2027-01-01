"""Evidence for continuing a sentence in the Word view of a paginated PDF."""

from __future__ import annotations

from collections import defaultdict
import re

from heocr import paragraphs as prose
from heocr.contract import Block, Document


def _plain(b: Block) -> bool:
    return (b.kind == "text" and b.role == "body" and b.source in ("ocr", "text_layer")
            and not (b.half or b.label or b.fields or b.note_refs or b.note_id or "ocr_rows" in b.flags))


def _context(blocks: list[Block], first: bool):
    if any(b.role not in ("body", "header", "footer") or b.note_refs or b.half for b in blocks):
        return []
    body = [b for b in blocks if b.role == "body" and (b.text.strip() or b.cells)]
    if any(not _plain(b) or not prose._eligible(b) for b in body):
        return []
    if not body:
        return []
    lines = prose._page_lines(body, {id(b): i for i, b in enumerate(body)}, None)
    prose._runs(lines)
    prose._measure(lines)
    return lines[:5] if first else lines[-5:]


def _continues(left, right, height: float) -> bool:
    if min(len(left), len(right)) < 3:
        return False
    a, b = left[-1], right[0]
    if a.bottom < .72 * height or b.top > .24 * height or not prose._carries_on(a, b):
        return False
    if not (a.solid or b.solid) or not re.match("[א-ת]", b.text.strip()):
        return False
    if min(a.letters, b.letters) < prose.LONG or not all(t.plain for t in (a, b)):
        return False
    # Exclude a new indented paragraph, dialogue label, list or note. An
    # ongoing speech continues at the inset of its text, below the name.
    if any(prose._MARKER.match(l.text) or l.rows for l in left + right):
        return False
    if re.search(r"[:׃]", b.text) or re.search(r"[:׃!?.…–—\-\d*]$", a.text.strip()):
        return False
    if abs(b.start - right[1].start) > .55 * b.size:
        return False
    if not prose._unfinished(a, b) and not prose._reads_on(left + right):
        return False
    return True


def continuations(doc: Document, body: list[Block]) -> set[int]:
    """IDs of short opening paragraphs which can move to the preceding sentence."""
    pages = {p.index: p for p in doc.pages if p.width > 0 and p.height > 0 and not prose._turn_read_in(p)}
    groups = defaultdict(list)
    for block in doc.blocks:
        if block.page in pages:
            groups[block.page].append(block)
    found = set()
    for i in range(1, len(body) - 1):
        a, b, after = body[i - 1:i + 2]
        if a.page is None or b.page != a.page + 1 or a.page not in pages or b.page not in pages:
            continue
        if a.source != b.source or not _plain(a) or not _plain(b) or not a.text or not b.text:
            continue
        # Leave a body anchor for the next section and its stories. Never
        # carry a whole leaf, or an opening containing another speaker.
        if after.page != b.page or not _plain(after) or not after.text.strip():
            continue
        if len(b.text) > 500 or ":" in b.text or "\n" in b.text or not prose._finished(b.text):
            continue
        p, q = pages[a.page], pages[b.page]
        if p.signals.get("margin_line_numbers") or q.signals.get("margin_line_numbers"):
            continue
        if abs(p.width - q.width) > .05 * p.width or abs(p.height - q.height) > .05 * p.height:
            continue
        left, right = _context(groups[a.page], False), _context(groups[b.page], True)
        if not _continues(left, right, p.height) or min(left[-1].width, right[0].width) < .5 * p.width:
            continue
        # Existing paragraph joins may have already crossed this turn.
        if a.text.endswith(left[-1].shown) and b.text.startswith(right[0].shown):
            found.add(id(b))
    return found
