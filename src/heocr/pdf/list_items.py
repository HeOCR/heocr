"""Numbered list items in a PDF text layer, as ``list_item`` blocks (opt-in document roles).

A PDF has no list structure: its reader keeps a numbered list as the lines of one text block. This
pass splits such a block where the lines carry an explicit marker, so a reader gets each item with its
``label`` and ``level`` as DOCX lists do. The block text is not changed: the plain-text view keeps the
original blocks (``doc._plain_blocks``), and the Markdown and Word views write the label before the item.

Conservative rules, because a wrong split cannot be seen in the text any more:

- the marker is a dotted number (``1.``, ``1.1.``, ``2.3)``), a number in parentheses, or a Hebrew letter
  with a point (``א.``) at the start of a line, followed by a space and text;
- a block is split only if at least two lines are markers and the markers count on: at one depth each
  marker is the previous one plus one, a deeper marker starts at 1 under it (``1.`` then ``1.1.``), and
  a shallower one continues its own depth. Any other order leaves the block as it is;
- the lines before the first marker stay a text block; a line after a marker joins that item only if its
  start edge is indented from the item's marker (a hanging indent) and it follows closely; anything
  else ends the list and is a text block again.
"""

from dataclasses import replace
import re

from heocr.contract import Block, Document, Line
from heocr.pdf.document_roles import _split_safe

_DOTTED = re.compile(r"^(\d{1,3}(?:\.\d{1,3})*[.)]|\d{1,3}(?:\.\d{1,3})+)\s+(?=\S)")
_PAREN = re.compile(r"^\((\d{1,3})\)\s+(?=\S)")
_ALPHABET = "אבגדהוזחטיכלמנסעפצקרשת"  # no final forms: a final letter is never a list marker
_LETTER = re.compile(rf"^([{_ALPHABET}])[.)]\s+(?=\S)")
_TIGHT = 1.9  # line pitches: the most a continuation line may be below the line before it
_INDENT = 2.5  # points: how far a continuation line must start inside its marker's edge


def _marker(text: str):
    """(label, number path, kind, rest) for a line that starts with a marker, else None."""
    m = _DOTTED.match(text)
    if m:
        return (text[: m.end()].rstrip(), tuple(int(n) for n in m.group(1).rstrip(".)").split(".")), "num",
                text[m.end():])
    m = _PAREN.match(text)
    if m:
        return text[: m.end()].rstrip(), (int(m.group(1)),), "paren", text[m.end():]
    m = _LETTER.match(text)
    if m:
        return text[: m.end()].rstrip(), (_ALPHABET.index(m.group(1)) + 1,), "letter", text[m.end():]
    return None


def _counts_on(paths: list[tuple[int, ...]]) -> bool:
    last: dict[int, tuple[int, ...]] = {}
    for path in paths:
        depth = len(path)
        if depth > 1 and last.get(depth - 1) != path[:-1]:
            return False
        previous = last.get(depth)
        if previous is None:
            if path[-1] != 1 and depth > 1:
                return False
        elif previous[:-1] != path[:-1] or path[-1] != previous[-1] + 1:
            return False
        last[depth] = path
        for deeper in [d for d in last if d > depth]:
            del last[deeper]
    return True


def _edge(line: Line, rtl: bool) -> float:
    return line.bbox[2] if rtl else line.bbox[0]


def _valid(found) -> bool:
    """Whether the markers of a run of blocks are one kind and count on."""
    if len(found) < 2 or len({m[2] for m in found}) != 1:
        return False
    if found[0][2] == "num":
        return _counts_on([m[1] for m in found])
    return all(b[1][0] == a[1][0] + 1 for a, b in zip(found, found[1:]))


def _pieces(block: Block):
    lines = block.lines or []
    rtl = block.direction == "rtl"
    marks = [_marker(line.text) for line in lines]
    found = [m for m in marks if m]
    heights = sorted(line.bbox[3] - line.bbox[1] for line in lines)
    pitch = heights[len(heights) // 2] or 1.0
    out: list[tuple[str, list[Line], tuple | None]] = []
    current = None
    last_bottom = 0.0
    for line, mark in zip(lines, marks, strict=True):
        if mark:
            current = ["item", [line], mark]
            out.append(current)
        elif (current is not None and current[0] == "item"
              and abs(_edge(line, rtl) - _edge(current[1][0], rtl)) >= _INDENT
              and (_edge(line, rtl) < _edge(current[1][0], rtl) if rtl else _edge(line, rtl) > _edge(current[1][0], rtl))
              and line.bbox[1] - last_bottom <= _TIGHT * pitch):
            current[1].append(line)
        else:
            if not out or out[-1][0] != "text":
                out.append(["text", [], None])
            out[-1][1].append(line)
            current = None
        last_bottom = line.bbox[3]
    return out


def _build(block: Block, lines: list[Line], flags: list[str], **kw) -> Block:
    bbox = [fn(line.bbox[i] for line in lines) for i, fn in enumerate((min, min, max, max))]
    return replace(block, text="\n".join(line.text for line in lines), lines=lines, bbox=bbox,
                   flags=[*block.flags, *flags], checks=None, repairs=[], **kw)


def _split(block: Block, depth_rank: list[int]) -> list[Block] | None:
    pieces = _pieces(block)
    if not any(kind == "item" for kind, _, _ in pieces):
        return None
    out: list[Block] = []
    for kind, lines, mark in pieces:
        if kind == "text":
            out.append(_build(block, lines, ["pdf_list_split"]))
            continue
        label, path, style, rest = mark
        item_lines = [replace(lines[0], text=rest), *lines[1:]]
        level = depth_rank.index(len(path)) if style == "num" else 0
        piece = _build(block, item_lines, ["pdf_list_item"], kind="list_item", label=label, level=level)
        out.append(piece)
    # A block-level log has no line offsets: keep it once, on the first piece.
    out[0].checks = block.checks
    out[0].repairs = block.repairs
    return out


def mark(doc: Document) -> bool:
    """Split numbered runs in text-layer blocks into list items. True if any block was split."""
    blocks = doc.blocks
    safe = [b.page is not None and b.source == "text_layer" and _split_safe(b) for b in blocks]
    result: list[Block] = []
    changed = False
    start = 0
    while start < len(blocks):
        end = start + 1
        if safe[start]:
            while end < len(blocks) and safe[end] and blocks[end].page == blocks[start].page:
                end += 1
        run = blocks[start:end]
        found = [m for b in run if safe[start] for line in b.lines if (m := _marker(line.text))]
        if safe[start] and _valid(found):
            ranks = sorted({len(m[1]) for m in found})
            for block in run:
                pieces = _split(block, ranks)
                result.extend(pieces or [block])
                changed = changed or bool(pieces)
        else:
            result.extend(run)
        start = end
    if changed:
        if doc._plain_blocks is None:
            doc._plain_blocks = tuple(doc.blocks)
        doc.blocks[:] = result
    return changed
