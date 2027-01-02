"""Excel visibility in the two copy views. Keep the workbook record intact."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import replace

from heocr.contract import Block, Cell


def _visible_rows(rows: list[list[Cell]], hidden_rows: set[int], hidden_cols: set[int]) -> Iterator[list[Cell]]:
    # Each XLSX row already has placeholders below vertical spans. Project
    # positions, never a hidden anchor's text, onto the visible columns.
    for i, row in enumerate(rows):
        if i in hidden_rows:
            continue
        visible = []
        column = 0
        for cell in row:
            if column not in hidden_cols:
                visible.append(cell if cell.colspan == cell.rowspan == 1 else Cell(cell.text))
            for j in range(column + 1, column + cell.colspan):
                if j not in hidden_cols:
                    visible.append(Cell(""))
            column += cell.colspan
        if visible:
            yield visible


def _notice(text: str) -> Block:
    return Block(kind="text", text=text)


def copy_blocks(blocks: list[Block], visible_only: bool) -> list[Block]:
    """Follow sheet boundaries so headers, comments and drawings stay with their sheet."""
    out = []
    hidden = False
    sheets = values = comments = 0
    for block in blocks:
        if "sheet_name" in block.flags:
            hidden = "hidden_sheet" in block.flags
            if hidden:
                if visible_only:
                    sheets += 1
                else:
                    out.append(replace(block, text=block.text + " (גיליון מוסתר / Hidden sheet)"))
                continue
        if visible_only and (hidden or block._xlsx_hidden_comment):
            comments += int(block.role == "comment")
            values += sum(bool(c.text) for row in block.cells or [] for c in row)
            continue
        if block._xlsx_hidden_axes:
            rows, cols = block._xlsx_hidden_axes
            counts = f"שורות מוסתרות / Hidden rows {len(rows)}, עמודות מוסתרות / Hidden columns {len(cols)}"
            if visible_only:
                cells = block.cells or []
                omitted = sum(bool(c.text) and ("hidden_row" in c.flags or "hidden_column" in c.flags)
                              for row in cells for c in row)
                out.append(_notice(f"הושמטו / Omitted — {counts}, ערכים / Values {omitted}"))
                remaining = list(_visible_rows(cells, rows, cols))
                if not remaining:
                    continue
                block = replace(block, cells=remaining)
            else:
                out.append(_notice(counts))
        out.append(block)
    if sheets:
        out.append(_notice(f"גיליונות מוסתרים שהושמטו / Hidden sheets omitted {sheets}, ערכים / Values {values}"))
    if comments:
        out.append(_notice(f"הערות מוסתרות שהושמטו / Hidden comments omitted {comments}"))
    return out
