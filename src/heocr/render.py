"""Plain-text and Markdown views of a ``Document``.

The body comes first, in reading order. Notes, comments, headers and footers follow
under their own separators: they are never mixed into the body text.
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import replace
from typing import TYPE_CHECKING

from heocr.paragraphs import view_blocks

if TYPE_CHECKING:  # pragma: no cover
    from heocr.contract import Block, Document

# Roles that stay in the body flow, and the order of the separate sections after it.
_INLINE_ROLES = ("body", "textbox")
_SECTIONS = (
    ("footnote", "Footnotes"),
    ("endnote", "Endnotes"),
    ("comment", "Comments"),
    ("header", "Headers"),
    ("footer", "Footers"),
    ("notes", "Speaker notes"),
    ("navigation", "Navigation"),
)
REDACTED = "[redacted]"
_MD_LIST_MARKER = re.compile(r"\A(\d+)([.)])\Z")


def _labelled(block: "Block") -> str:
    if not block.label:
        return block.text
    joiner = "" if "label_suffix_nothing" in block.flags else " "
    return f"{block.label}{joiner}{block.text}"


def _table_text(block: "Block") -> str:
    rows = []
    for row in block.cells or []:
        rows.append(" | ".join(" ".join(cell.text.split("\n")) for cell in row))
    return "\n".join(rows)


def _block_text(block: "Block") -> str:
    if block.kind == "table":
        return _table_text(block)
    if block.kind == "figure":
        return ""
    return _labelled(block)


def _note_line(block: "Block", body: str) -> str:
    return f"[{block.note_id}] {body}" if block.note_id else body


def _without_running_heads(doc, blocks):
    """Match structured heads back to the original plain order, even after a block split or copy."""
    def key(block, line):
        return block.page, block.half, block.source, tuple(line.bbox), line.text

    def safe(block):
        return (block.kind == "text" and block.source in {"ocr", "text_layer"} and block.page is not None
                and block.lines and not (block.label or block.note_id or block.note_refs)
                and block.text == "\n".join(line.text for line in block.lines))

    heads = {key(b, line) for b in doc.blocks
             if b.role == "header" and "page_furniture" in b.flags and safe(b)
             for line in b.lines}
    if not heads:
        return blocks

    # A title can recur verbatim in the body. Only omit an unambiguous match in both views.
    def counts(view):
        return Counter(k for b in view for line in b.lines or () if (k := key(b, line)) in heads)

    structured, plain = counts(doc.blocks), counts(blocks)
    omit = {k for k in heads if structured[k] == plain[k] == 1}
    result = []
    for b in blocks:
        if b.role not in {"body", "header"} or not safe(b):
            result.append(b)
            continue
        kept = [line for line in b.lines if key(b, line) not in omit]
        if len(kept) == len(b.lines):
            result.append(b)
        elif kept:
            result.append(replace(b, text="\n".join(line.text for line in kept), lines=kept))
    return result


def to_text(doc: "Document", *, skip_running_heads: bool = False) -> str:
    parts: list[str] = []
    gaps: list[str] = []  # what comes before each part: a joined paragraph is set apart by an empty line
    previous_page: int | None = None
    previous_joined = False
    blocks = doc._plain_blocks if doc._plain_blocks is not None else doc.blocks
    if skip_running_heads and len(doc.pages) > 1:
        blocks = _without_running_heads(doc, blocks)
    for block, joined in view_blocks(doc, blocks):
        if block.role not in _INLINE_ROLES:
            continue
        where = block.page if block.page is not None else block.slide
        if previous_page is not None and where is not None and where != previous_page:
            parts.append("\f")
            gaps.append("\n")
            previous_joined = False
        previous_page = where if where is not None else previous_page
        text = _block_text(block)
        if text:
            gaps.append("\n\n" if (joined or previous_joined) and parts[-1:] != ["\f"] else "\n")
            parts.append(text)
            previous_joined = joined
    body = "".join(gap + part if i else part for i, (gap, part) in enumerate(zip(gaps, parts))).replace("\n\f\n", "\f")
    sections = []
    for role, title in _SECTIONS:
        items = [_note_line(b, _block_text(b)) for b in blocks if b.role == role and _block_text(b)]
        if items:
            sections.append(f"--- {title} ---\n" + "\n".join(items))
    out = "\n\n".join([body, *sections]) if sections else body
    return out + "\n" if out else ""


def _md_with_refs(text: str, refs) -> str:
    """``text`` with its note references as Markdown footnotes, tied to their place; endnotes keyed "e<id>"."""
    for ref in sorted(refs or [], key=lambda r: -r["offset"]):
        key = ref["id"] if ref["kind"] == "footnote" else f"e{ref['id']}"
        text = text[: ref["offset"]] + f"[^{key}]" + text[ref["offset"] :]
    return text


def _md_escape_cell(text: str) -> str:
    return text.replace("|", "\\|").replace("\n", "<br>")


def with_redactions(block: "Block") -> "Block":
    """The table as Markdown and Word show it: a blacked-out cell with nothing else in it says so, since an empty cell
    there means that nothing was filled in."""
    if "table_cell_redacted" not in block.flags:
        return block
    return replace(block, cells=[[replace(cell, text=REDACTED) if "redaction_box" in cell.flags and not cell.text.strip() else cell
                                  for cell in row] for row in block.cells or []])


def _md_table(block: "Block") -> str:
    # The full grid (heocr.table_export.table_grid): a cell under a row span keeps its own column, and the positions a
    # span covers are empty cells. Markdown has no spans; HTML exports keep them.
    from heocr.table_export import table_grid  # heocr.docx.writer imports this module

    block = with_redactions(block)
    if any(cell.note_refs for row in block.cells or [] for cell in row):
        block = replace(block, cells=[[replace(cell, text=_md_with_refs(cell.text, cell.note_refs)) for cell in row] for row in block.cells])
    grid, _ = table_grid(block)
    if not grid or not grid[0]:
        return ""
    rows = [[_md_escape_cell(text) for text in row] for row in grid]
    width = len(rows[0])
    lines = ["| " + " | ".join(rows[0]) + " |", "|" + "---|" * width]
    lines += ["| " + " | ".join(row) + " |" for row in rows[1:]]
    return "\n".join(lines)


def _md_block(block: "Block") -> str:
    if block.kind == "table":
        return _md_table(block)
    if block.kind == "figure":
        return "<!-- heocr: figure not read -->"
    label = block.label
    text = _md_with_refs(block.text, block.note_refs)
    if label and _MD_LIST_MARKER.match(label):
        # "2." at the start of a line would become a Markdown list and be renumbered.
        label = _MD_LIST_MARKER.sub(r"\1\\\2", label)
    if label:
        joiner = "" if "label_suffix_nothing" in block.flags else " "
        text = f"{label}{joiner}{text}"
    if block.kind == "heading":
        return "#" * min(max(block.level or 1, 1), 6) + " " + text.replace("\n", " ")
    # Hard line breaks inside one block.
    return text.replace("\n", "  \n")


def _md_indent(md: str) -> str:
    """The lines after the first set in by four spaces, as what goes on inside a Markdown footnote is."""
    return md.replace("\n", "\n    ")


def to_markdown(doc: "Document") -> str:
    from heocr.table_export import joined_tables  # heocr.docx.writer imports this module

    parts: list[str] = []
    previous_page: int | None = None
    joined = joined_tables(doc)
    for block, _ in view_blocks(doc, doc.blocks):
        if block.role not in _INLINE_ROLES:
            continue
        if block.page is not None and block.page != previous_page:
            parts.append(f"<!-- page {block.page + 1} -->")
            previous_page = block.page
        elif block.page is None and block.slide is not None and block.slide != previous_page:
            parts.append(f"<!-- slide {block.slide} -->")
            previous_page = block.slide
        block = joined.get(id(block), block)
        if block is None:
            parts.append("<!-- heocr: the table above goes on here; its rows are in it -->")
            continue
        md = _md_block(block)
        if md:
            parts.append(md)
    for role, title in _SECTIONS:
        items = [b for b in doc.blocks if b.role == role]
        if not items:
            continue
        parts.append(f"---\n\n**{title}**")
        previous_note = None
        for b in items:
            md = _md_block(b)
            if role in ("footnote", "endnote") and b.note_id:
                if b.note_id == previous_note:
                    # A note's next paragraph goes on, indented, under the note's one definition: Markdown shows only one
                    # definition of a key, so a second one would be lost.
                    md = _md_indent("    " + md)
                else:
                    key = b.note_id if role == "footnote" else f"e{b.note_id}"
                    md = f"[^{key}]: {_md_indent(md) if b.kind == 'table' else md}"
            previous_note = b.note_id
            parts.append(md)
    for item in doc.unread:
        if item.reason == "number_possibly_missed":  # an opt-in flag on a reading, in the record only: the views do not change
            continue
        where = f" page {item.page + 1}" if item.page is not None else ""
        detail = f": {item.detail}" if item.detail else ""
        parts.append(f"<!-- heocr: unread{where} ({item.reason}){detail} -->")
    return "\n\n".join(parts) + "\n" if parts else ""
