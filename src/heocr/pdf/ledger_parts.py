"""Join consecutive ruled account rows only when the printed subtotal proves the group."""

import re

from heocr.contract import Block, Cell

# Compare integer cents. Never interpret a debit as a credit or a missing value as zero.
_AMOUNT = re.compile(r'([חז]) ([0-9]{1,3}(?:,[0-9]{3}){0,4}|[0-9]{1,15})\.([0-9]{2})')
_ACCOUNT = re.compile(r'([0-9]{6,14})\s+[א-ת]')


def _amount(cell: Cell) -> int | None:
    if cell.text == '0.00':
        return 0
    match = _AMOUNT.fullmatch(cell.text)
    if not match:
        return None
    side, units, cents = match.groups()
    value = int(units.replace(',', '') + cents)
    return -value if side == 'ח' else value


def _aligned(row: list[Cell], template: list[Cell]) -> bool:
    return len(row) == len(template) and all(
        c.bbox and c.colspan == c.rowspan == 1 and not c.flags
        and all(abs(c.bbox[i] - ref.bbox[i]) <= 1 for i in (0, 2))
        for c, ref in zip(row, template)
    )


def _labelled(total: Block, label: Block) -> bool:
    if not label.bbox or label.bbox[0] < total.bbox[2] - 1:
        return False
    if not (total.bbox[1] - 2 <= label.bbox[1] <= total.cells[0][0].bbox[3]):
        return False
    text = label.cells[0][0].text if label.cells and label.cells[0] else label.text
    return bool(re.match(r'^סה["״]כ(?:\s|$)', text))


def _proved(parts: list[Block], subtotal: list[Cell]) -> bool:
    """Require one column of labelled account codes and two independently checked totals."""
    rows = [row for part in parts for row in part.cells]
    first = rows[0]
    if not all(c.bbox for c in first) or not _aligned(subtotal, first[1:]):
        return False
    totals = [_amount(c) for c in subtotal]
    if not all(totals):
        return False
    sums = [0, 0]
    previous = None
    for i, row in enumerate(rows):
        if not _aligned(row, first):
            return False
        code = _ACCOUNT.match(row[0].text)
        if not code:
            return False
        number = code[1]
        if previous is not None:
            if len(previous) != len(number) or number <= previous:
                return False
            # The blank strip between fragments is also present between the rows inside them.
            gap = row[0].bbox[1] - rows[i - 1][0].bbox[3]
            if gap < 0 or gap > 1.5 * (row[0].bbox[3] - row[0].bbox[1]):
                return False
        previous = number
        for j, cell in enumerate(row[1:]):
            value = _amount(cell)
            if value is None or value * totals[j] < 0:
                return False
            sums[j] += value
    # A fragment of zeros alone could be moved without affecting either sum.
    return sums == totals and all(
        any(_amount(c) for row in part.cells for c in row[1:]) for part in parts
    )


def join_account_parts(blocks: list[Block], first: int, tables: list[Block]) -> None:
    """Within one placed native region. Keep the narrower subtotal and its label separate."""
    parts: list[Block] = []
    removed = set()
    for i in range(first, len(blocks)):
        block = blocks[i]
        if (block.kind != "table" or block.source != "text_layer" or block.direction != "rtl"
                or not block.cells or not block.bbox or block.repairs or block.header_rows or "ruled_table" not in block.flags
                or set(block.flags) - {"ruled_table", "table_rows_unruled"}):
            parts.clear()
            continue
        row = block.cells[0]
        if len(row) == 3 and _ACCOUNT.match(row[0].text):
            parts.append(block)
            continue
        if (len(parts) >= 2 and 0 <= block.bbox[1] - parts[-1].bbox[3] <= 5
                and i + 1 < len(blocks) and _proved(parts, row) and _labelled(block, blocks[i + 1])):
            head = parts[0]
            for part in parts[1:]:
                head.cells.extend(part.cells)
                removed.add(id(part))
            head.bbox = [min(p.bbox[0] for p in parts), head.bbox[1],
                         max(p.bbox[2] for p in parts), parts[-1].bbox[3]]
            head.flags = sorted({f for p in parts for f in p.flags} | {"table_account_rows_joined"})
        parts.clear()
    if removed:
        blocks[first:] = [b for b in blocks[first:] if id(b) not in removed]
        tables[:] = [b for b in tables if id(b) not in removed]
