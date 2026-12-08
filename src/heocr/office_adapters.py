"""Offline adapters from emitted Office reader output to heocr_document.v1."""

from __future__ import annotations

import argparse
from collections import defaultdict
from html.parser import HTMLParser
import json
from pathlib import Path
import re
import sys

from heocr.contract import Block, Cell, Document, Unread, cap_span


FORMATS = ("docx", "pptx", "xlsx")
SUPPORT = {reader: FORMATS for reader in ("docling", "markitdown", "unstructured")}
SUPPORT["pandoc"] = ("docx",)
MAX_GRID_CELLS = 1_000_000
ROLE = {"page_header": "header", "page_footer": "footer", "footnote": "footnote",
        "endnote": "endnote", "notes": "notes", "comment": "comment"}
KIND = {"title": "heading", "section_header": "heading", "list_item": "list_item", "picture": "figure"}
SLIDE_MARKER = re.compile(r"<!-- Slide number: ([1-9][0-9]*) -->")


class _Record:
    def __init__(self, reader, version, fmt, digest, size):
        self.reader = reader
        self.format = fmt
        self.document = Document(digest, size, fmt, "external_office_reader_output",
                                 components={reader: version}, options={"repairs": False, "ocr": False, "convert": False})

    def add(self, kind="text", value="", *, role="body", scope=None, flags=(), **properties):
        if self.format == "pptx" and type(scope) is int and scope > 0:
            properties["slide"] = scope
        elif self.format == "xlsx" and isinstance(scope, str) and scope:
            properties["checks"] = {"office_sheet": scope}
        self.document.blocks.append(Block(kind, text=value, role=role, source="office_xml", tool=self.reader,
                                          flags=list(flags), **properties))

    def table(self, grid, **properties):
        if grid.cells:
            self.add("table", cells=grid.rows(), **properties)

    def unread(self, reason):
        self.document.unread.append(Unread(scope="document", reason=reason))


class _Grid:
    """Keep emitted coordinates and spans, with flagged placeholders for gaps."""

    def __init__(self):
        self.cells = defaultdict(dict)
        self.covered_until = {}
        self.row = -1
        self.col = 0

    def next_row(self):
        self.row += 1
        self.col = 0

    def at(self, row, col, value, height=1, width=1, **metadata):
        if not (type(row) is type(col) is int and min(row, col) >= 0 and min(height, width) > 0):
            raise ValueError("invalid table coordinate or span")
        flags = []
        height, width = cap_span(height, flags), cap_span(width, flags)
        if (row + height) * (col + width) > MAX_GRID_CELLS:
            raise ValueError("Office table exceeds the adapter grid limit")
        for offset in range(height):
            cells = self.cells[row + offset]
            if col in cells:
                raise ValueError("overlapping Office table cells")
            cells[col] = (Cell("", colspan=width, flags=["merged_above"]) if offset else
                          Cell(value, colspan=width, rowspan=height, flags=flags, **metadata))

    def add(self, value, height=1, width=1, **metadata):
        height, width = int(height), int(width)
        while self.covered_until.get(self.col, 0) > self.row:
            self.col += 1
        self.at(self.row, self.col, value, height, width, **metadata)
        cell = self.cells[self.row][self.col]
        end = self.col + cell.colspan
        for col in range(self.col, end):
            self.covered_until[col] = self.row + cell.rowspan
        self.col = end

    def rows(self):
        result = []
        width = max(col + cell.colspan for row in self.cells.values() for col, cell in row.items())
        height = max(self.cells) + 1
        if height * width > MAX_GRID_CELLS:
            raise ValueError("Office table exceeds the adapter grid limit")
        for index in range(height):
            cells, current = [], 0
            for col, cell in sorted(self.cells.get(index, {}).items()):
                if col < current:
                    raise ValueError("overlapping Office table cells")
                cells.extend(Cell("", flags=["external_cell_not_emitted"]) for _ in range(col - current))
                cells.append(cell)
                current = col + cell.colspan
            cells.extend(Cell("", flags=["external_cell_not_emitted"]) for _ in range(width - current))
            result.append(cells)
        return result


def _docling(raw, record):
    active = set()

    def visit(node, role, scope=None):
        pointer = node.get("$ref")
        if pointer is not None:
            if pointer in active or not pointer.startswith("#/"):
                raise ValueError("invalid or cyclic Docling reference")
            node = raw
            for step in pointer[2:].split("/"):
                key = step.replace("~1", "/").replace("~0", "~")
                node = node[int(key)] if isinstance(node, list) else node[key]
            active.add(pointer)
        label = node.get("label")
        group = node.get("name")
        role = {"page header": "header", "page footer": "footer"}.get(group, ROLE.get(label, role))
        layer = node.get("content_layer")
        if layer == "notes":
            role = "notes"
        elif layer in {"furniture", "invisible", "background"} and role == "body":
            role = "navigation"
        if record.format == "pptx" and node.get("prov"):
            scope = node["prov"][0].get("page_no") or scope
        if record.format == "xlsx" and label == "sheet":
            scope = group
        meta = {"role": role, "scope": scope, "flags": ("external_furniture",) if role == "navigation" else ()}
        if label == "table":
            grid = _Grid()
            for cell in node["data"]["table_cells"]:
                row, col = cell["start_row_offset_idx"], cell["start_col_offset_idx"]
                grid.at(row, col, cell["text"], cell["end_row_offset_idx"] - row, cell["end_col_offset_idx"] - col)
            record.table(grid, **meta)
        elif "text" in node:
            level = node.get("level")
            record.add(KIND.get(label, "text"), node["text"], **meta,
                       level=level if type(level) is int else None, label=node.get("marker") or None)
        for child in node.get("children", ()):
            visit(child, role, scope)
        if pointer is not None:
            active.remove(pointer)

    visit(raw["body"], "body")
    if "furniture" in raw:
        visit(raw["furniture"], "navigation")


class _HTMLTables(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.grids = []
        self.grid = None
        self.pending = None

    def handle_starttag(self, tag, attrs):
        if tag == "table":
            if self.grid is not None:
                raise ValueError("nested HTML table")
            self.grid = _Grid()
        if self.grid is None:
            return
        if tag == "tr":
            self.grid.next_row()
        if tag in ("td", "th"):
            if self.grid.row < 0 or self.pending is not None:
                raise ValueError("unexpected HTML cell")
            options = dict(attrs)
            self.pending = ([], options.get("rowspan", 1), options.get("colspan", 1))
        if tag == "br" and self.pending:
            self.pending[0].append("\n")

    def handle_data(self, data):
        if self.pending is not None:
            self.pending[0].append(data)

    def handle_endtag(self, tag):
        if tag in ("td", "th") and self.pending is not None:
            parts, rows, cols = self.pending
            self.grid.add("".join(parts), rows, cols)
            self.pending = None
        if tag == "table" and self.grid is not None:
            if self.pending is not None:
                raise ValueError("unfinished HTML cell")
            self.grids.append(self.grid)
            self.grid = None


def _html_tables(value):
    parser = _HTMLTables()
    parser.feed(value)
    parser.close()
    if parser.grid is not None:
        raise ValueError("unfinished HTML table")
    return parser.grids


def _markitdown(raw, record):
    try:
        from markdown_it import MarkdownIt
    except ImportError as exc:
        raise ValueError("MarkItDown adapters require heocr[office-adapters]") from exc

    tokens = MarkdownIt("commonmark").enable("table").parse(raw)
    depth, grid, in_cell = 0, None, False
    kind, level, scope, role = "text", None, None, "body"
    for token in tokens:
        tag = token.type
        if tag in ("bullet_list_open", "ordered_list_open"):
            depth += 1
        elif tag in ("bullet_list_close", "ordered_list_close"):
            depth -= 1
        elif tag == "heading_open":
            kind, level = "heading", int(token.tag[1:])
        elif tag == "paragraph_open":
            kind, level = ("list_item", depth - 1) if depth else ("text", None)
        elif tag == "table_open":
            grid = _Grid()
        elif tag == "tr_open":
            grid.next_row()
        elif tag in ("td_open", "th_open", "td_close", "th_close"):
            in_cell = tag.endswith("open")
        elif tag == "table_close":
            record.table(grid, role=role, scope=scope)
            grid = None
        elif tag == "inline":
            parts = []
            for child in token.children:
                if child.type in ("text", "code_inline", "image"):
                    parts.append(child.content)
                elif child.type in ("softbreak", "hardbreak") or (
                    child.type == "html_inline" and re.fullmatch(r"<br\s*/?>", child.content, flags=re.I)
                ):
                    parts.append("\n")
            value = "".join(parts)
            if in_cell:
                grid.add(value)
                continue
            if record.format == "pptx" and kind == "heading" and level == 3 and value.strip() == "Notes:":
                role = "notes"
                continue
            if record.format == "xlsx" and kind == "heading":
                scope = value
            record.add(kind, value, level=level, role=role, scope=scope)
        elif tag == "html_block":
            slide = SLIDE_MARKER.fullmatch(token.content.strip()) if record.format == "pptx" else None
            if slide:
                role, scope = "body", int(slide[1])
            else:
                grids = _html_tables(token.content)
                for html_grid in grids:
                    record.table(html_grid, role=role, scope=scope)
                if not grids and not token.content.lstrip().startswith("<!--"):
                    record.add(value=token.content, role=role, scope=scope, flags=("external_html_unparsed",))
        elif tag in ("code_block", "fence"):
            record.add(value=token.content, role=role, scope=scope, flags=("external_code",))


def _unstructured(raw, record):
    roles = {"Header": "header", "Footer": "footer", "Footnote": "footnote"}
    kinds = {"Title": "heading", "ListItem": "list_item", "FigureCaption": "figure", "Image": "figure"}
    for item in raw:
        kind, value = item["type"], item.get("text", "")
        if kind == "PageBreak":
            continue
        meta = item.get("metadata", {})
        scope = meta.get("page_name") if record.format == "xlsx" else meta.get("page_number")
        if kind == "Table":
            grids = _html_tables(meta.get("text_as_html") or "")
            if any(grid.cells for grid in grids):
                for grid in grids:
                    record.table(grid, scope=scope)
            else:
                record.add(value=value, scope=scope, flags=("external_table_cells_unavailable",))
        else:
            record.add(kinds.get(kind, "text"), value, scope=scope, role=roles.get(kind, "body"))


def _pandoc(raw, record):
    notes = []

    def inlines(nodes):
        parts, refs, offset = [], [], 0
        for node in nodes:
            tag, data = node["t"], node.get("c")
            value = ""
            if tag == "Str":
                value = data
            elif tag in ("Space", "SoftBreak", "LineBreak"):
                value = " " if tag == "Space" else "\n"
            elif tag in ("Code", "Math", "RawInline"):
                value = data[1]
            elif tag == "Note":
                note_id = str(len(notes) + 1)
                refs.append({"kind": "footnote", "id": note_id, "offset": offset})
                notes.append((note_id, data))
            elif tag in ("Link", "Image", "Span", "Quoted", "Cite", "Emph", "Underline", "Strong",
                         "Strikeout", "Superscript", "Subscript", "SmallCaps"):
                nested = data[1] if tag in ("Link", "Image", "Span", "Quoted", "Cite") else data
                value, linked = inlines(nested)
                refs.extend(ref | {"offset": offset + ref["offset"]} for ref in linked)
            else:
                record.unread("external_unhandled_inline")
            parts.append(value)
            offset += len(value)
        return "".join(parts), refs

    def cell_text(blocks):
        parts, refs, offset = [], [], 0
        for node in blocks:
            tag, data = node["t"], node.get("c")
            linked = []
            if tag in ("Plain", "Para", "Header"):
                value, linked = inlines(data[2] if tag == "Header" else data)
            elif tag in ("CodeBlock", "RawBlock"):
                value = data[1]
            elif tag in ("Div", "BlockQuote", "BulletList", "OrderedList"):
                nested = data[1] if tag in ("Div", "OrderedList") else data
                if tag.endswith("List"):
                    nested = [block for item in nested for block in item]
                value, linked = cell_text(nested)
            else:
                record.unread("external_unhandled_cell_block")
                continue
            refs.extend(ref | {"offset": offset + ref["offset"]} for ref in linked)
            parts.append(value)
            offset += len(value) + 1
        return "\n".join(parts), refs

    def table(data, meta):
        _, caption, _, head, bodies, foot = data
        walk(caption[1], meta, kind="figure")
        grid = _Grid()
        for section in [head[1], *(part for body in bodies for part in body[2:]), foot[1]]:
            for _, entries in section:
                grid.next_row()
                for _, _, rows, cols, blocks in entries:
                    value, refs = cell_text(blocks)
                    grid.add(value, rows, cols, note_refs=refs)
        record.table(grid, **meta)

    def walk(blocks, meta, kind="text", depth=0, label=None):
        for node in blocks:
            tag, data = node["t"], node.get("c")
            if tag in ("Plain", "Para", "Header"):
                value, refs = inlines(data[2] if tag == "Header" else data)
                record.add("heading" if tag == "Header" else kind, value, **meta, note_refs=refs,
                           level=data[0] if tag == "Header" else (depth - 1 if depth else None), label=label)
            elif tag == "Table":
                table(data, meta)
            elif tag in ("BulletList", "OrderedList"):
                start, items = (data[0][0], data[1]) if tag == "OrderedList" else (None, data)
                for index, item in enumerate(items):
                    walk(item, meta, "list_item", depth + 1, str(start + index) if start is not None else None)
            elif tag in ("Div", "BlockQuote"):
                walk(data[1] if tag == "Div" else data, meta, kind, depth, label)
            elif tag in ("CodeBlock", "RawBlock"):
                record.add(value=data[1], **meta, flags=("external_code",))
            elif tag == "LineBlock":
                for line in data:
                    value, refs = inlines(line)
                    record.add(kind, value, **meta, note_refs=refs)
            elif tag == "Figure":
                walk(data[1][1], meta, kind="figure")
                walk(data[2], meta, kind, depth, label)
            elif tag not in ("HorizontalRule", "Null"):
                record.unread("external_unhandled_block")

    walk(raw["blocks"], {})
    for note_id, blocks in notes:
        walk(blocks, {"role": "footnote", "note_id": note_id})


_ADAPTERS = {"docling": _docling, "markitdown": _markitdown, "unstructured": _unstructured, "pandoc": _pandoc}


def adapt(reader, raw, *, format, sha256, size, reader_version, partial=False):
    """Convert native emitted output using the original Office file's hash and byte count.

    JSON inputs are decoded objects. MarkItDown input is a Markdown string.
    The source Office file is never used to reconstruct missing output.
    """
    if format not in SUPPORT.get(reader, ()):
        raise ValueError(f"unsupported Office adapter: {reader}/{format}")
    if not isinstance(reader_version, str) or not reader_version:
        raise ValueError("reader_version must be a nonempty string")
    if type(size) is not int or size < 0:
        raise ValueError("size must be a non-negative integer")
    record = _Record(reader, reader_version, format, sha256, size)
    _ADAPTERS[reader](raw, record)
    if partial:
        record.unread("external_reader_partial")
    if not record.document.blocks:
        record.unread("external_reader_empty")
    return record.document.to_dict()


def main(argv=None):
    """Convert a JSONL manifest of raw Office reader outputs to record JSONL."""
    parser = argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument("manifest", type=Path)
    args = parser.parse_args(argv)
    with args.manifest.open(encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            try:
                row = json.loads(line)
                raw = (args.manifest.parent / row["output"]).read_text(encoding="utf-8")
                if row["reader"] != "markitdown":
                    raw = json.loads(raw)
                result = adapt(row["reader"], raw, format=row["format"], sha256=row["sha256"], size=row["bytes"],
                               reader_version=row["reader_version"], partial=row.get("partial", False))
            except (IndexError, KeyError, OSError, RecursionError, TypeError, ValueError):
                parser.exit(1, f"cannot adapt Office reader output on manifest line {number}\n")
            sys.stdout.write(json.dumps(result, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
