"""A document's tables as data files: one CSV per table, or one XLSX workbook with a sheet per table (D3g).

Each table is written 1 to 1 as the record holds it:

- **Positions:** the logical grid, column 0 first. That is the start column: the rightmost one in a right-to-left
  table. Rows are padded to the table's width, so every row has the same number of fields.
- **Spans:** a merged cell's text sits at its top-left (start) position. In CSV the positions it covers are empty
  strings. In XLSX they are a real merge (``mergeCells``).
- **Values:** CSV keeps the verbatim field. Excel gets numbers with display formats for unambiguous amounts.
  Other text, including dates, is an inline string, never a formula. Line breaks inside a cell are kept; characters XML cannot hold are dropped (XLSX only).
- **Direction:** a right-to-left table's sheet is shown right to left (``sheetView rightToLeft``), so column A,
  logical column 0, is on the right, as on the page.

Both writers use :mod:`csv` and :mod:`zipfile` with our own XML: no new dependency. The XLSX package is byte-stable:
the same record gives the same file.
"""
from __future__ import annotations

from collections import defaultdict
import csv
from dataclasses import replace
import io
import zipfile
from typing import TYPE_CHECKING
from xml.sax.saxutils import escape, quoteattr

from heocr.docx.writer import _FIXED_TIME, _clean, _grid, _is_rtl
from heocr.xlsx_amount import amount, column_context
from heocr.xlsx_layout import REVIEW, Styles, dimensions, source_prompt

if TYPE_CHECKING:  # pragma: no cover
    from heocr.contract import Block, Document


def joined_tables(doc: "Document") -> dict[int, "Block | None"]:
    """``id(block)`` of each table that a verified join holds: the first part gives the whole table, a later part None.
    Empty without ``join_tables``."""
    if not doc.options.get("join_tables"):
        return {}
    groups = defaultdict(list)
    for block in doc.blocks:
        if block.kind == "table" and block.cells and (link := (block.checks or {}).get("table_continuation")):
            groups[link["group"]].append((link["part"], link["repeated_header_rows"], block))
    out: dict[int, Block | None] = {}
    for parts in groups.values():
        parts.sort(key=lambda part: part[0])
        # A joined table has no single page, so its cells drop their boxes: positions stay on the physical blocks.
        cells = []
        for _, repeated, block in parts:
            rows = [[replace(cell, bbox=None) for cell in row] for row in block.cells[repeated:]]
            if cells and rows and "table_row_continuation" in block.flags:
                # Join in logical column order only. The physical rows and
                # both sets of boxes stay on their respective pages.
                for before, after in zip(cells.pop(), rows[0], strict=True):
                    shift = len(before.text) + 1 if before.text and after.text else 0
                    if before.note_refs:
                        after.note_refs = [*before.note_refs, *({**ref, "offset": ref["offset"] + shift} for ref in after.note_refs or [])]
                    elif shift and after.note_refs:
                        after.note_refs = [{**ref, "offset": ref["offset"] + shift} for ref in after.note_refs]
                    after.text = "\n".join(text for text in (before.text, after.text) if text)
            cells.extend(rows)
            out[id(block)] = None
        out[id(parts[0][2])] = replace(parts[0][2], cells=cells)
    return out


def tables(doc: "Document") -> list["Block"]:
    """Return physical tables or their verified logical joins in reading order."""
    joined = joined_tables(doc)
    blocks = [joined.get(id(b), b) for b in doc.blocks if b.kind == "table" and b.cells]
    return [b for b in blocks if b is not None]


def table_grid(block: "Block") -> tuple[list[list[str]], list[tuple[int, int, int, int]]]:
    """The table as a full grid of strings (logical columns, start first) and its merges as (row, col, rowspan,
    colspan), each covering more than one position."""
    return _expand(_grid(block.cells or []))


def _expand(rows):
    width = max((sum(span for _, _, span in row) for row in rows), default=0)
    grid = [[""] * width for _ in rows]
    merges = []
    for r, row in enumerate(rows):
        col = 0
        for kind, cell, span in row:
            if kind == "cell" and cell is not None:
                grid[r][col] = cell.text
                rowspan = min(max(cell.rowspan, 1), len(rows) - r)
                if span > 1 or rowspan > 1:
                    merges.append((r, col, rowspan, span))
            col += span
    return grid, merges


def to_csv(block: "Block") -> str:
    """One table as CSV (RFC 4180: comma separated, CRLF line ends, quoted where needed)."""
    grid, _ = table_grid(block)
    out = io.StringIO()
    writer = csv.writer(out, lineterminator="\r\n")
    writer.writerows(grid)
    return out.getvalue()


def _column(index: int) -> str:
    name = ""
    index += 1
    while index:
        index, rest = divmod(index - 1, 26)
        name = chr(65 + rest) + name
    return name


def _ref(row: int, col: int) -> str:
    return f"{_column(col)}{row + 1}"


def _sheet(block: "Block", default_rtl: bool, styles, name, heading, outside) -> str:
    layouts = _grid(block.cells or [])
    grid, merges = _expand(layouts)
    rtl = _is_rtl(" ".join(" ".join(row) for row in grid), block.direction, default_rtl)
    widths, heights = dimensions(grid, merges)
    contexts = [column_context(col) for col in zip(*grid)]
    # A recovered accounting amount must not turn an unrelated note into a negative number.
    original = _before_duplicate_amounts(block)
    prior = table_grid(original)[0] if original is not block else grid
    prior_contexts = [column_context(col) for col in zip(*prior)] if prior is not grid else contexts
    cols = "".join(f'<col min="{j}" max="{j}" width="{width}" customWidth="1"/>'
                   for j, width in enumerate(widths, 1))
    cols = f"<cols>{cols}</cols>" if cols else ""
    rows = []
    review = False
    for r, (row, layout) in enumerate(zip(grid, layouts)):
        cells = []
        c = 0
        for kind, cell, span in layout:
            if kind == "cell" and cell is not None:
                text = row[c]
                flagged = not REVIEW.isdisjoint(cell.flags)
                review |= flagged
                value = None
                if not flagged and span == cell.rowspan == 1 and r >= (block.header_rows or 0):
                    value = amount(text, prior_contexts[c] if text == prior[r][c] else contexts[c])
                address = _ref(r, c)
                if value:
                    number, pattern = value
                    cells.append(f'<c r="{address}" s="{styles.number(pattern)}" t="n"><v>{number}</v></c>')
                elif text:
                    # Do not let an initial =, +, - or @ turn an input string into a formula.
                    cells.append(f'<c r="{address}" s="{2 if flagged else 1}" t="inlineStr">'
                                 f'<is><t xml:space="preserve">{escape(_clean(text))}</t></is></c>')
                elif flagged:
                    cells.append(f'<c r="{address}" s="2"/>')
            c += span
        rows.append(f'<row r="{r + 1}" ht="{heights[r]}" customHeight="1">{"".join(cells)}</row>')
    prompt = source_prompt(name, heading, review, outside)
    view = '<sheetView workbookViewId="0"' + (' rightToLeft="1"' if rtl else "") + "/>"
    merged = ""
    if merges:
        refs = "".join(f'<mergeCell ref="{_ref(r, c)}:{_ref(r + rs - 1, c + cs - 1)}"/>' for r, c, rs, cs in merges)
        merged = f'<mergeCells count="{len(merges)}">{refs}</mergeCells>'
    return ('<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n'
            '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
            f"<sheetViews>{view}</sheetViews>{cols}<sheetData>{''.join(rows)}</sheetData>{merged}{prompt}</worksheet>")


def _before_duplicate_amounts(block: "Block") -> "Block":
    """Recover the original column context without mutating the document."""
    changes = {(r["from"], r["to"]) for r in block.repairs if r.get("rule") == "pdf_cell_duplicate_amount"}
    if not changes:
        return block

    def original(cell):
        for reading in cell.readings or ():
            text = reading.get("text")
            if reading.get("model") == "pdf_text_layer" and (text, cell.text) in changes:
                return replace(cell, text=text)
        return cell

    return replace(block, cells=[[original(c) for c in row] for row in block.cells or []], repairs=[])


def _sheet_name(block: "Block", number: int) -> str:
    """'Table 3' or 'Table 3 p12' (page from 1); at most 31 characters, as Excel allows."""
    name = f"Table {number}"
    if block.slide is not None:
        name += f" s{block.slide}"
    elif block.page is not None:
        name += f" p{block.page + 1}"
    return name[:31]


def to_xlsx(doc: "Document") -> bytes:
    """Every table in ``doc`` as a sheet of one workbook (an empty workbook has one empty sheet)."""
    blocks = tables(doc)
    default_rtl = bool(getattr(doc, "_rtl", True))
    styles = Styles()
    # Allocate pre-existing format IDs before a repaired cell can introduce a new one.
    originals = [_before_duplicate_amounts(block) for block in blocks]
    if any(a is not b for a, b in zip(blocks, originals)):
        for original in originals:
            _sheet(original, default_rtl, styles, "", None, False)
    outside = any(b.kind != "table" and b.text.strip() for b in doc.blocks)
    titles = {id(b): prev.text for prev, b in zip(doc.blocks, doc.blocks[1:])
              if prev.kind == "heading" and b.kind == "table" and prev.page == b.page}
    sheets = []
    for i, block in enumerate(blocks, 1):
        name = _sheet_name(block, i)
        sheets.append((name, _sheet(block, default_rtl, styles, name, titles.get(id(block)), outside)))
    if not sheets:
        sheets = [("Table 1", '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n'
                   '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
                   f'<sheetData/>{source_prompt("Table 1", "", False, outside)}</worksheet>')]
    ns = "http://schemas.openxmlformats.org"
    parts = {
        "[Content_Types].xml": (
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n'
            f'<Types xmlns="{ns}/package/2006/content-types">'
            '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
            '<Default Extension="xml" ContentType="application/xml"/>'
            '<Override PartName="/xl/workbook.xml" '
            'ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/>'
            '<Override PartName="/xl/styles.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.styles+xml"/>'
            + "".join(f'<Override PartName="/xl/worksheets/sheet{i + 1}.xml" '
                      'ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>'
                      for i in range(len(sheets)))
            + "</Types>"),
        "_rels/.rels": (
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n'
            f'<Relationships xmlns="{ns}/package/2006/relationships">'
            f'<Relationship Id="rId1" Type="{ns}/officeDocument/2006/relationships/officeDocument" '
            'Target="xl/workbook.xml"/></Relationships>'),
        "xl/workbook.xml": (
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n'
            f'<workbook xmlns="{ns}/spreadsheetml/2006/main" xmlns:r="{ns}/officeDocument/2006/relationships">'
            "<sheets>"
            + "".join(f"<sheet name={quoteattr(name)} sheetId=\"{i + 1}\" r:id=\"rId{i + 1}\"/>"
                      for i, (name, _) in enumerate(sheets))
            + "</sheets></workbook>"),
        "xl/styles.xml": styles.xml(),
        "xl/_rels/workbook.xml.rels": (
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n'
            f'<Relationships xmlns="{ns}/package/2006/relationships">'
            f'<Relationship Id="styles" Type="{ns}/officeDocument/2006/relationships/styles" Target="styles.xml"/>'
            + "".join(f'<Relationship Id="rId{i + 1}" Type="{ns}/officeDocument/2006/relationships/worksheet" '
                      f'Target="worksheets/sheet{i + 1}.xml"/>' for i in range(len(sheets)))
            + "</Relationships>"),
    }
    for i, (_, xml) in enumerate(sheets):
        parts[f"xl/worksheets/sheet{i + 1}.xml"] = xml
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as package:
        for name, xml in parts.items():
            info = zipfile.ZipInfo(name, date_time=_FIXED_TIME)
            info.compress_type = zipfile.ZIP_DEFLATED
            package.writestr(info, xml.encode("utf-8"))
    return out.getvalue()
