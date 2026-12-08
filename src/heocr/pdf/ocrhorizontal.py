"""Recover table rows from horizontal rules and columns from words already read."""

from bisect import bisect_right
from itertools import pairwise
from statistics import median

from heocr.pdf.ocrrows import Piece, TableRows
from heocr.pdf.ocrtables import image_rulings


def _rule_runs(horizontal):
    """Find sustained runs of rulings with common left and right edges."""
    groups = []
    for rule in sorted(horizontal, key=lambda h: h.pos):
        if rule.end - rule.start < 120:
            continue
        for group in groups:
            if abs(rule.start - group[0].start) <= 4 and abs(rule.end - group[0].end) <= 4:
                group.append(rule)
                break
        else:
            groups.append([rule])
    for group in groups:
        run = []
        for rule in group:
            if run and rule.pos - run[-1].pos > 65:
                if len(run) >= 5:
                    yield run
                run = []
            if not run or rule.pos - run[-1].pos >= 7:
                run.append(rule)
        if len(run) >= 5:
            yield run


def _seams(words, min_gap):
    """Separators have room for all the words from the ruled body."""
    spans = sorted((word.bbox[0], word.bbox[2]) for word in words)
    reach = spans[0][1]
    cuts = []
    for left, right in spans[1:]:
        if left - reach >= min_gap:
            cuts.append((reach + left) / 2)
        reach = max(right, reach)
    return cuts


def _cells(rows, seams):
    grid = []
    for row in rows:
        cells = [{} for _ in range(len(seams) + 1)]
        for line, word in row:
            left, _, right, _ = word.bbox
            col = bisect_right(seams, (left + right) / 2)
            if (col and left < seams[col - 1]) or (col < len(seams) and right > seams[col]):
                return None
            cells[col].setdefault(id(line), Piece(line, [])).words.append(word)
        grid.append([sorted(cell.values(), key=lambda piece: piece.bbox[1]) for cell in cells])
    return grid


def _build(lines, boundaries, left, right, scale, rtl):
    rows = [[] for _ in range(len(boundaries) - 1)]
    head = []
    body_lines, head_lines = [], []
    header_depth = median(b - a for a, b in zip(boundaries, boundaries[1:]))
    for line in lines:
        band = []
        for word in line.words:
            x0, y0, x1, y1 = word.bbox
            y = (y0 + y1) / 2
            if left <= (x0 + x1) / 2 <= right and boundaries[0] - header_depth <= y < boundaries[-1]:
                band.append((bisect_right(boundaries, y) - 1, word))
        body = [(i, word) for i, word in band if i >= 0]
        if body:
            # Leave mixed lines alone rather than dropping text outside the table.
            if len(body) != len(line.words):
                return None
            body_lines.append(line)
            for i, word in body:
                rows[i].append((line, word))
        elif band and len(band) == len(line.words):
            head_lines.append(line)
            head.extend((line, word) for _, word in band)

    words = [word for row in rows for _, word in row]
    if not words:
        return None
    height = median(word.bbox[3] - word.bbox[1] for word in words)
    gap = max(13 * scale, 1.25 * height)
    seams = _seams(words, gap)
    if not 1 <= len(seams) <= 5:
        return None
    grid = _cells(rows, seams)
    if grid is None or sum(sum(bool(cell) for cell in row) >= 2 for row in grid) < .75 * len(rows):
        return None
    if any(sum(bool(cell) for cell in col) < .6 * len(rows) for col in zip(*grid)):
        return None

    # A first rule can be the underline of a heading. Include only one
    # line of headings that supplies text for every established column.
    if head and max(word.bbox[1] for _, word in head) < min(word.bbox[3] for _, word in head):
        # A centred heading can cross the narrower gutter inferred from
        # right- or left-aligned body text. Match the heading groups by
        # their centres, without splitting them at the body seams.
        heading_seams = _seams([word for _, word in head], gap)
        if len(heading_seams) == len(seams):
            heading = _cells([head], heading_seams)
            if heading and all(bisect_right(seams, (min(p.bbox[0] for p in cell)
                                                    + max(p.bbox[2] for p in cell)) / 2) == c
                               for c, cell in enumerate(heading[0])):
                grid = heading + grid
                body_lines = head_lines + body_lines
    return TableRows([row[::-1] for row in grid] if rtl else grid, body_lines, horizontal_rules=True)


def _wrapped_row(lines, top, bottom, left, right, scale, rtl):
    """One complete band followed by continuations in only some columns."""
    body, heading = [], []
    body_lines, heading_lines = [], []
    for line in lines:
        band = []
        for word in line.words:
            x0, y0, x1, y1 = word.bbox
            y = (y0 + y1) / 2
            if left <= (x0 + x1) / 2 <= right and top - 28 * scale <= y < bottom:
                band.append((y, word))
        if not band:
            continue
        is_body = band[0][0] >= top
        if len(band) != len(line.words) or any((y >= top) != is_body for y, _ in band):
            return None
        (body_lines if is_body else heading_lines).append(line)
        (body if is_body else heading).extend((line, word) for _, word in band)
    if len(body_lines) < 5 or not heading:
        return None

    height = median(word.bbox[3] - word.bbox[1] for _, word in body)
    gap = max(10 * scale, 1.25 * height)
    seams = _seams([word for _, word in body], gap)
    head_seams = _seams([word for _, word in heading], gap)
    if not 3 <= len(seams) <= 6 or len(head_seams) != len(seams):
        return None
    grid = _cells([body], seams)
    heads = _cells([heading], head_seams)
    if grid is None or heads is None or not all(heads[0]):
        return None

    for column, cell in enumerate(heads[0]):
        center = (min(piece.bbox[0] for piece in cell) + max(piece.bbox[2] for piece in cell)) / 2
        if bisect_right(seams, center) != column or not any("א" <= ch <= "ת" for p in cell for ch in p.text):
            return None
    first_band_end = min(word.bbox[1] for _, word in body) + 1.5 * height
    if not all(any(piece.bbox[1] < first_band_end for piece in cell) for cell in grid[0]):
        return None
    if sum(any(piece.bbox[1] >= first_band_end for piece in cell) for cell in grid[0]) > 3:
        return None
    rows = heads + grid
    return TableRows([row[::-1] for row in rows] if rtl else rows, heading_lines + body_lines,
                     horizontal_rules=True, header_rows=1, wrapped_body=True)


def _blocked_band(vertical, boxes, left, top, right, bottom, scale):
    return (any(left - 4 <= rule.pos <= right + 4 and min(bottom, rule.end) - max(top, rule.start) >= 15
                for rule in vertical)
            or any(left <= (box[0] + box[2]) / (2 * scale) <= right
                   and top <= (box[1] + box[3]) / (2 * scale) <= bottom for box in boxes))


def horizontal_tables(image, lines, scale, rtl, boxes=(), *, wrapped_rows=False):
    """Return disjoint tables supported by rules, with the original OCR words."""
    if len(lines) < 8:
        return []
    horizontal, vertical = image_rulings(image, scale)
    tables = []
    taken = set()
    for rules in _rule_runs(horizontal):
        top, bottom = rules[0].pos, rules[-1].pos
        left, right = median(rule.start for rule in rules), median(rule.end for rule in rules)
        # Form marks painted out of the OCR image are put back in the
        # running text. Keep their existing path if they are in this band.
        if _blocked_band(vertical, boxes, left, top, right, bottom, scale):
            continue
        table = _build([line for line in lines if id(line) not in taken], [rule.pos * scale for rule in rules],
                       left * scale, right * scale, scale, rtl)
        if table is not None:
            tables.append(table)
            taken.update(id(line) for line in table.lines)
    if wrapped_rows:
        for upper, lower in pairwise(sorted(horizontal, key=lambda rule: rule.pos)):
            top, bottom, left, right = upper.pos, lower.pos, upper.start, upper.end
            if (not 60 < bottom - top < 190 or right - left < 120 or abs(left - lower.start) > 4
                    or abs(right - lower.end) > 4 or _blocked_band(vertical, boxes, left, top, right, bottom, scale)):
                continue
            available = [line for line in lines if id(line) not in taken]
            table = _wrapped_row(available, top * scale, bottom * scale, left * scale, right * scale, scale, rtl)
            if table is not None:
                tables.append(table)
                taken.update(id(line) for line in table.lines)
    return tables
