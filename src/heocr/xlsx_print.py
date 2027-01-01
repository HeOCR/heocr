"""Print titles for large Excel sheets. Never change a cell to infer a title."""

from __future__ import annotations

import re

# A second column needs independent evidence that it identifies a row.
_KEY = re.compile(r"^(?:id|code|number|no\.?|מס['׳״\"]?|מספר|קוד|מזהה|סימול)(?:\s|$)", re.I)
_NUMBER = re.compile(r"[-+−(₪$€\s]*\d[\d.,/%\s₪$€)-]*")
_CODE = re.compile(r"[^\W\d_]+[ -]?\d+")


def repeated_headers(blocks):
    """The reader saw the same heading on both sides of this page break."""
    headers = {}
    for block in blocks:
        link = (block.checks or {}).get("table_continuation")
        if link and link["repeated_header_rows"]:
            for part in (link["part"] - 1, link["part"]):
                headers[link["group"], part] = link["repeated_header_rows"]
    return headers


def _header(grid, merges, declared):
    """Return a half-open band. A source declaration takes precedence over inference."""
    if declared is not None:
        return (0, declared) if 0 < declared < len(grid) else (0, 0)
    # Skip a short preamble of single-cell captions. Allow one level of
    # merged group names immediately above a complete row of column names.
    start = 0
    while start < min(3, len(grid)) and sum(bool(s.strip()) for s in grid[start]) == 1:
        start += 1
    grouped = sum(r == start and cs > 1 for r, _, _, cs in merges) >= 2
    end = start + (2 if grouped else 1)
    if len(grid) < end + 3:
        return 0, 0
    labels = [s.strip() for s in grid[end - 1]]
    if (len(labels) < 2 or len(set(labels)) != len(labels)
            or all(_CODE.fullmatch(s) for s in labels)
            or not all(0 < len(s) <= 60 and s[0].isalpha() for s in labels)):
        return 0, 0
    # Require a serial starting at one or an immediate change to numbers.
    # A repeated unit must agree with the entire column heading.
    sample = grid[end:end + 5]
    serial = all(row[0].strip() == str(i) for i, row in enumerate(sample, 1))
    if serial:
        return start, end
    for j, label in enumerate(labels[1:], 1):
        values = [row[j].strip() for row in sample if row[j].strip()]
        if len(values) >= 3 and all(_NUMBER.fullmatch(s.removesuffix(" " + label)) for s in values):
            return start, end
    return 0, 0


def _keys(grid, end, widths, merges):
    """Repeat a small, dense identifier, never a sparse grouping or an amount."""
    body = grid[end:]
    if len(body) < 3:
        return 0
    count = 0
    for j in range(min(2, len(widths) - 1)):
        if sum(widths[:j + 1]) > 40:
            break
        values = [row[j].strip() for row in body]
        filled = [s for s in values if s]
        if len(filled) * 20 < len(body) * 19 or len(set(filled)) * 10 < len(filled) * 9:
            break
        named = end and _KEY.match(grid[end - 1][j].strip())
        serial = not j and all(s == str(i) for i, s in enumerate(values, 1))
        if not serial and not named and not all(_CODE.fullmatch(s) for s in filled):
            if j or not end or not all(s[0].isalpha() for s in filled):
                break
        # Two columns together can contain a merge that A alone would cut.
        if not any(c <= j < c + cs - 1 for _, c, _, cs in merges):
            count = j + 1
    return count


def print_titles(grid, merges, widths, heights, declared, name: str) -> str:
    """Excel sheet-local formula, without an equals sign."""
    start, end = _header(grid, merges, declared)
    prefix = "'" + name.replace("'", "''") + "'!"
    ranges = []
    # About 120 column units fit across a landscape sheet. Reserve at
    # most one third for keys and a quarter of the page height for labels.
    if sum(widths) > 120:
        count = _keys(grid, end, widths, merges)
        if count:
            ranges.append(prefix + "$A:$" + "AB"[count - 1])
    if (end and sum(heights[start:end]) <= 108
            and not any(r < start < r + rs or r < end < r + rs for r, _, rs, _ in merges)):
        ranges.append(f"{prefix}${start + 1}:${end}")
    return ",".join(ranges)
