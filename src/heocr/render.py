"""Plain-text and Markdown views of a ``Document``.

The body comes first, in reading order. Notes, comments, headers and footers follow
under their own separators: they are never mixed into the body text.
"""

from __future__ import annotations

from heocr import office_switches

import re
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


def _copy_grid(block: "Block") -> list[list[str]]:
    from heocr.table_export import table_grid

    grid, _ = table_grid(block)
    if not block._xlsx_copy_axes or not grid:
        return grid
    rows, cols = block._xlsx_copy_axes
    # A caller can edit the live record before rendering it.
    if len(grid) != sum(i is not None for i in rows) or len(grid[0]) != sum(j is not None for j in cols):
        return grid
    return [["" if i is None or j is None else grid[i][j] for j in cols] for i in rows]


def _table_text(block: "Block") -> str:
    if block._xlsx_copy_axes:
        return "\n".join(" | ".join(t.replace("\n", " ") for t in row) for row in _copy_grid(block))
    # These readers store vertical continuations explicitly. Only the
    # horizontal positions covered by a span are absent from the row.
    office = block.tool in ("heocr.docx", "heocr.xlsx", "heocr.pptx")
    rows = []
    for row in block.cells or []:
        fields = []
        pending = 0
        for cell in row:
            text = cell.text.replace("\n", " ")
            if text and pending:
                # Delay padding until a value needs it. A merged title alone
                # or a span at the end of a row gets no trailing separators.
                text = " | " * pending + text
                pending = 0
            fields.append(text)
            if office:
                pending += cell.colspan - 1
        rows.append(" | ".join(fields))
    return "\n".join(rows)


def _html_indent(block: "Block", space: str) -> str:
    if block.tool == "heocr.html" and block.kind == "list_item" and block.level:
        return space * block.level
    return ""


def _block_text(block: "Block", word: bool = False) -> str:
    if block.kind == "table":
        if word and any(c.note_refs for row in block.cells or [] for c in row):
            block = replace(block, cells=[[replace(c, text=_plain_with_refs(c.text, c.note_refs))
                                           for c in row] for row in block.cells])
        return _table_text(block)
    if block.kind == "figure":
        return ""
    if word and block.note_refs:
        block = replace(block, text=_plain_with_refs(block.text, block.note_refs))
    return _html_indent(block, "  ") + _labelled(block)


def _note_line(block: "Block", body: str) -> str:
    return f"[{block.note_id}] {body}" if block.note_id else body


def _copy_blocks(doc, blocks):
    if doc.format in ("xlsx", "xls", "ods"):
        from heocr.xlsx_views import copy_blocks

        return copy_blocks(blocks, doc._xlsx_visible_only)
    return blocks


def to_text(doc: "Document") -> str:
    parts: list[str] = []
    gaps: list[str] = []  # what comes before each part: a joined paragraph is set apart by an empty line
    word = office_switches.WORD_VISIBILITY and (doc.format == "docx" or any(b.source == "converted_docx" for b in doc.blocks))
    previous_page: int | None = None
    previous_joined = False
    blocks = doc._plain_blocks if doc._plain_blocks is not None else doc.blocks
    blocks = _copy_blocks(doc, blocks)
    for block, joined in view_blocks(doc, blocks):
        if block.role not in _INLINE_ROLES:
            continue
        where = block.page if block.page is not None else block.slide
        if previous_page is not None and where is not None and where != previous_page:
            parts.append("\f")
            gaps.append("\n")
            previous_joined = False
        previous_page = where if where is not None else previous_page
        text = _block_text(block, word)
        if text:
            gaps.append("\n\n" if (joined or previous_joined) and parts[-1:] != ["\f"] else "\n")
            parts.append(text)
            previous_joined = joined
    body = "".join(gap + part if i else part for i, (gap, part) in enumerate(zip(gaps, parts))).replace("\n\f\n", "\f")
    sections = []
    for role, title in _SECTIONS:
        items = []
        previous_note = None
        for block in blocks:
            if block.role != role:
                continue
            text = _block_text(block, word)
            if not text:
                if word and "empty_note" in block.flags and block.note_id:
                    items.append(f"[{_note_key(role, block.note_id)}]")
                continue
            if word and block.note_id and role in ("footnote", "endnote"):
                key = _note_key(role, block.note_id)
                block = replace(block, note_id=None if key == previous_note else key)
                previous_note = key
            items.append(_note_line(block, text))
        if items:
            sections.append(f"--- {title} ---\n" + "\n".join(items))
    out = "\n\n".join([body, *sections]) if sections else body
    return out + "\n" if out else ""


def _note_key(kind: str, note_id: str) -> str:
    return f"e{note_id}" if kind == "endnote" else note_id


def _plain_with_refs(text: str, refs) -> str:
    # Offsets refer to the unlabelled, unflattened record. Delimit the
    # number even beside another number, and keep co-located calls in order.
    if not refs:
        return text
    parts = []
    start = 0
    for ref in sorted(refs, key=lambda r: r["offset"]):
        parts.append(text[start:ref["offset"]])
        parts.append(f"[{_note_key(ref['kind'], ref['id'])}]")
        start = ref["offset"]
    return "".join(parts) + text[start:]


def _md_with_refs(text: str, refs) -> str:
    """``text`` with its note references as Markdown footnotes, tied to their place; endnotes keyed "e<id>"."""
    for ref in sorted(refs or [], key=lambda r: -r["offset"]):
        key = _note_key(ref["kind"], ref["id"])
        text = text[: ref["offset"]] + f"[^{key}]" + text[ref["offset"] :]
    return text


def _md_inline(owner) -> str:
    if not owner.links:
        return _md_with_refs(owner.text, owner.note_refs)
    notes = {(r["offset"], r["id"]) for r in owner.note_refs or ()}
    pieces = []
    cursor = 0
    for link in owner.links:
        start, end, href = link["start"], link["end"], link["href"]
        if start < cursor:
            continue
        pieces.append(owner.text[cursor:start])
        if (start, href.removeprefix("#")) in notes:
            pieces.append(f"[^{href[1:]}]")
        else:
            label = owner.text[start:end].replace("[", r"\[").replace("]", r"\]")
            pieces.append(f"[{label}]({href})")
        cursor = end
    return "".join(pieces) + owner.text[cursor:]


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

    block = with_redactions(block)
    if any(cell.note_refs or cell.links for row in block.cells or [] for cell in row):
        block = replace(block, cells=[[replace(cell, text=_md_inline(cell)) for cell in row] for row in block.cells])
    grid = _copy_grid(block)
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
    text = _md_inline(block)
    if label and _MD_LIST_MARKER.match(label):
        # "2." at the start of a line would become a Markdown list and be renumbered.
        label = _MD_LIST_MARKER.sub(r"\1\\\2", label)
    if label:
        joiner = "" if "label_suffix_nothing" in block.flags else " "
        # Em spaces preserve the visible nesting without starting a code
        # block or letting Markdown renumber an explicitly numbered item.
        text = _html_indent(block, "\u2003") + f"{label}{joiner}{text}"
    if block.kind == "heading":
        return "#" * min(max(block.level or 1, 1), 6) + " " + text.replace("\n", " ")
    # Hard line breaks inside one block.
    return text.replace("\n", "  \n")


# Only interchangeable bullet glyphs. Check marks, arrows, letters and
# decorated or right-parenthesis numbers keep their printed meaning.
_BULLETS = frozenset("•◦▪●○■‣∙◼-*+")
_DECIMAL = re.compile(r"(?:0|[1-9][0-9]{0,8})\.")
_BLOCK_START = re.compile(r"^ {0,3}(?:[-+*>#`~]|[0-9]{1,9}[.)]\s|<|\[.\]\s)")


def _list_run(run: list["Block"], output: dict[int, str]) -> None:
    """Validate siblings together, then indent by the parent's marker width.

    CommonMark ignores the written numbers after the first, and HTML ordered
    lists use a period. Changing even one label is worse than a literal run.
    """
    parents = []
    siblings = {}
    stack = []
    for i, b in enumerate(run):
        if b._pptx_list_intro and stack:
            parents.append(stack[-1])
            continue
        depth = b.level or 0
        if not 0 <= depth <= 8:
            return
        # A slide can skip a level for an unnumbered introduction.
        # Its children belong under the nearest shallower item.
        while stack and (run[stack[-1]].level or 0) >= depth:
            stack.pop()
        parent = stack[-1] if stack else None
        parents.append(parent)
        siblings.setdefault(parent, []).append(i)
        stack.append(i)

    markers = {}
    for indices in siblings.values():
        numbers = []
        for i in indices:
            b = run[i]
            # A second marker or block opener in the content would change
            # the parse. Keep such labels and unusual separators literal.
            if ("label_suffix_nothing" in b.flags or not b.text.strip()
                    or any(_BLOCK_START.match(line) or line.startswith(("    ", "\t"))
                           for line in b.text.split("\n"))):
                continue
            if b.label in _BULLETS:
                markers[i] = "-"
            elif _DECIMAL.fullmatch(b.label or ""):
                numbers.append(i)
        if len(numbers) == len(indices) and len(numbers) >= 2:
            start = int(run[numbers[0]].label[:-1])
            if all(run[i].label == f"{start + j}." for j, i in enumerate(numbers)):
                for i in numbers:
                    markers[i] = run[i].label

    indents = {}
    for i, b in enumerate(run):
        parent = parents[i]
        if parent is not None and parent not in indents:
            continue
        indent = indents.get(parent, "")
        if i in markers:
            prefix = markers[i] + " "
            indents[i] = indent + " " * len(prefix)
            body = _md_with_refs(b.text, b.note_refs)
            output[id(b)] = indent + prefix + body.replace("\n", "  \n" + indents[i])
        elif indent:
            output[id(b)] = indent + _md_block(b).replace("\n", "\n" + indent)


def _office_lists(doc: "Document") -> dict[int, str]:
    output = {}
    if doc.format not in ("docx", "pptx") or doc._literal_labels:
        return output
    run = []
    for b in doc.blocks:
        if b.role not in _INLINE_ROLES or "off_slide" in b.flags:
            continue
        item = b.source == "office_xml" and (b.kind == "list_item" or b._pptx_list_intro)
        same_page = run and (b.slide, b.page) == (run[-1].slide, run[-1].page)
        if run and (not item or not same_page):
            # After a list, indented text can become another paragraph or
            # sublist of the last item, even across a blank line.
            if not (same_page and b.kind == "text" and re.match(r"^(?: {2}| ?\t)", b.text)):
                _list_run(run, output)
            run = []
        if item:
            run.append(b)
    if run:
        _list_run(run, output)
    return output


def _md_indent(md: str) -> str:
    """The lines after the first set in by four spaces, as what goes on inside a Markdown footnote is."""
    return md.replace("\n", "\n    ")


def to_markdown(doc: "Document") -> str:
    from heocr.table_export import joined_tables  # heocr.docx.writer imports this module

    parts: list[str] = []
    previous_page: int | None = None
    lists = _office_lists(doc)
    joined = joined_tables(doc)
    blocks = _copy_blocks(doc, doc.blocks)
    for block, _ in view_blocks(doc, blocks):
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
        parts.extend(f'<a id="{key}"></a>' for key in block.anchors)
        if doc._literal_labels and "office_visual_title" in block.flags:
            block = replace(block, kind="text")
        md = lists.get(id(block)) or _md_block(block)
        if md:
            parts.append(md)
    for role, title in _SECTIONS:
        items = [b for b in blocks if b.role == role]
        if not items:
            continue
        parts.append(f"---\n\n**{title}**")
        previous_note = None
        for b in items:
            md = _md_block(b)
            if role == "comment" and b.tool == "heocr.xlsx" and b.note_id:
                # A sheet name can itself contain Markdown, including backticks.
                fence = "`" * (1 + max((len(run) for run in re.findall(r"`+", b.note_id)), default=0))
                md = f"{fence}[{b.note_id}]{fence} {md}"
            if role in ("footnote", "endnote") and b.note_id:
                if b.note_id == previous_note:
                    # A note's next paragraph goes on, indented, under the note's one definition: Markdown shows only one
                    # definition of a key, so a second one would be lost.
                    md = _md_indent("    " + md)
                else:
                    key = _note_key(role, b.note_id)
                    md = f"[^{key}]: {_md_indent(md) if b.kind == 'table' else md}"
            previous_note = b.note_id
            parts.append(md)
    for item in doc.unread:
        if item.reason == "number_possibly_missed":  # an opt-in flag on a reading, in the record only: the views do not change
            continue
        where = f" page {item.page + 1}" if item.page is not None else ""
        detail = f": {item.detail}" if item.detail and not (doc._xlsx_visible_only and item._xlsx_hidden_sheet) else ""
        parts.append(f"<!-- heocr: unread{where} ({item.reason}){detail} -->")
    return "\n\n".join(parts) + "\n" if parts else ""
