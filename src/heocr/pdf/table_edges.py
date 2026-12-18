"""Recover ruled forms and their open rows at a page break.

A closed grid supplies the columns. Two matching horizontal rules enclose the
bottom row. At the next page's head, a matching closing rule and the previous
fragment corroborate the first row. A lone rule can also bound an open row
when all four vertical strokes match a known form and end together.
"""

from heocr.ocr.regions import INK_LEVEL, paper_level
from heocr.pdf.ocrtables import FAINT_DARK_SHARE, FAINT_INNER_DELTA, image_rulings, short_verticals
from heocr.pdf.tables import SNAP, Rule, Table

ROW_MIN, ROW_MAX = 10., 42.


def _paired_top(lines, xs, top, bottom, rtl) -> float | None:
    """A simultaneous question and short answer in the form's first two columns."""
    pair = [line for line in lines if top <= (line.bbox[1] + line.bbox[3]) / 2 <= bottom]
    if len(pair) != 2:
        return None
    question, answer = sorted(pair, key=lambda line: line.bbox[0], reverse=rtl)
    slots = list(zip(xs, xs[1:]))
    if rtl:
        slots.reverse()
    if not all(x0 < line.bbox[0] and line.bbox[2] < x1 and top <= line.bbox[1] and line.bbox[3] <= bottom
               for line, (x0, x1) in zip((question, answer), slots)):
        return None
    if (abs(question.bbox[1] - answer.bbox[1]) <= .5 * (answer.bbox[3] - answer.bbox[1])
            and len(question.text.split()) >= 2 and any(c.isalpha() for c in question.text)
            and len(answer.text.split()) <= 2 and 1 <= len(answer.text.strip()) <= 12
            and any(c.isalnum() for c in answer.text)):
        return min(question.bbox[1], answer.bbox[1])
    return None


def _fragment(xs, top, bottom, end):
    cells = [{"box": [left, top, right, bottom], "col": col, "colspan": 1, "rowspan": 1, "placeholder": False}
             for col, (left, right) in enumerate(zip(xs, xs[1:]))]
    return Table([xs[0], top, xs[-1], bottom], [cells], ["table_page_edge_fragment", f"table_page_edge_{end}"], list(xs))


def _open_band(gray, scale, level, xs, rails, head):
    """A single open row: all four verticals meet one rail and stop together.

    Search only around a wide rule near the margin. A crop ending at the
    search limit cannot establish where an open row ends.
    """
    height = gray.height / scale
    margin = 2 * SNAP
    reach = 2 * ROW_MAX
    start, end = (.06, .23) if head else (.80, .94)
    for y in rails:
        if not start * height <= y <= end * height:
            continue
        lo, hi = (y - reach, y + margin) if head else (y - margin, y + reach)
        window = (max(0, round((xs[0] - margin) * scale)), max(0, round(lo * scale)),
                  min(gray.width, round((xs[-1] + margin) * scale)), min(gray.height, round(hi * scale)))
        tracks = short_verticals(gray, scale, level, window)
        tracks = sorted((r for r in tracks if abs((r.end if head else r.start) - y) <= SNAP),
                        key=lambda r: r.pos)
        if len(tracks) != 4 or any(abs(r.pos - x) > SNAP for r, x in zip(tracks, xs)):
            continue
        ends = [r.start if head else r.end for r in tracks]
        if max(ends) - min(ends) > SNAP:
            continue
        top, bottom = (min(ends), y) if head else (y, max(ends))
        if (not ROW_MIN <= bottom - top < reach - SNAP
                or top <= SNAP or bottom >= height - SNAP
                or any(top - SNAP <= other <= bottom + SNAP and abs(other - y) > SNAP for other in rails)):
            continue
        row = _fragment([r.pos for r in tracks], top, bottom, "head" if head else "tail")
        row.flags.append("table_open_top_matched" if head else "table_open_bottom")
        yield row


def recover(gray, scale, tables, lines, doc, index, width, height):
    candidates = [t.xs for t in tables if len(t.rows) >= 2 and 3 <= len(t.xs) <= 4]
    previous_open = _prior_columns(doc, index, width, open_only=True)
    if not candidates and not previous_open:
        return []
    level = paper_level(gray) - FAINT_INNER_DELTA
    counts = gray.histogram()
    if level <= INK_LEVEL or sum(counts[:level]) > FAINT_DARK_SHARE * sum(counts):
        return []
    horizontal, _ = image_rulings(gray, scale, level)
    prior = next((b for b in reversed(doc.blocks) if b.page == index - 1
                  and "table_page_edge_tail" in b.flags), None) if index > 0 else None
    previous = None
    if prior is not None and doc.pages:
        old_width = doc.pages[-1].width
        if abs(old_width - width) <= .04 * width:
            previous = sorted({x * width / old_width for cell in prior.cells[0] for x in (cell.bbox[0], cell.bbox[2])})

    out = {}
    templates = [(xs, False) for xs in dict.fromkeys(tuple(xs) for xs in candidates if len(xs) == 4)]
    if previous_open and len(previous_open) == 4:
        templates.append((previous_open, True))
    for xs, head in templates:
        rails = sorted({r.pos for r in horizontal
                        if max(abs(r.start - xs[0]), abs(r.end - xs[-1])) <= SNAP})
        for row in _open_band(gray, scale, level, xs, rails, head):
            if any(row.bbox[1] < (line.bbox[1] + line.bbox[3]) / 2 < row.bbox[3]
                   and any(left <= line.bbox[0] < line.bbox[2] <= right for left, right in zip(xs, xs[1:]))
                   for line in lines):
                out.setdefault("head" if head else "tail", []).append(row)
    for xs in candidates:
        # A faded horizontal can lose a little ink at each end.
        rails = sorted({r.pos for r in horizontal
                        if max(abs(r.start - xs[0]), abs(r.end - xs[-1])) <= .013 * width})
        for top, bottom in zip(rails, rails[1:]):
            if (.80 * height <= top < bottom <= .95 * height and ROW_MIN <= bottom - top <= ROW_MAX
                    and _paired_top(lines, xs, top, bottom, doc._rtl) is not None):
                out.setdefault("tail", []).append(_fragment(xs, top, bottom, "tail"))
        if previous is None or len(previous) != len(xs) or any(abs(a - b) > SNAP for a, b in zip(previous, xs)):
            continue
        for bottom in rails:
            if not .06 * height <= bottom <= .20 * height:
                continue
            top = max(.045 * height, bottom - ROW_MAX)
            if (ink_top := _paired_top(lines, xs, top, bottom, doc._rtl)) is not None:
                out.setdefault("head", []).append(_fragment(xs, max(top, ink_top - SNAP), bottom, "head"))

    recovered = []
    for fragments in out.values():
        # The same template can occur several times elsewhere on the page.
        unique = {tuple(table.bbox): table for table in fragments}
        if len(unique) != 1:
            continue
        candidate = next(iter(unique.values()))
        a = candidate.bbox
        if any(a[0] < b[2] and a[2] > b[0] and a[1] < b[3] and a[3] > b[1] for b in (t.bbox for t in tables)):
            continue
        recovered.append(candidate)
    return recovered


def _prior_columns(doc, index, width, *, open_only=False):
    """A single grid at the preceding page's foot can corroborate an open first row."""
    if index <= 0:
        return None
    page = next((p for p in reversed(doc.pages) if p.index == index - 1), None)
    if not page or not page.width or abs(page.width - width) > .04 * width:
        return None
    prior = [b for b in doc.blocks if b.page == index - 1 and b.bbox and b.bbox[3] >= .8 * page.height
             and "ruled_table" in b.flags and len(b.cells or ()) >= 2]
    if len(prior) != 1 or (open_only and "table_open_bottom" not in prior[0].flags):
        return None
    row = prior[0].cells[-1]
    if len(row) < 3 or any(c.colspan != 1 or not c.bbox for c in row):
        return None
    return sorted({x * width / page.width for cell in row for x in (cell.bbox[0], cell.bbox[2])})


def _open_head(horizontal, vertical, xs, height):
    """Complete only the missing top rail, with every column independently visible."""
    tracks = []
    for x in xs:
        matches = [r for r in vertical if abs(r.pos - x) <= SNAP and r.start <= .2 * height]
        if len(matches) != 1:
            return None
        tracks.append(matches[0])
    top, bottom = min(r.start for r in tracks), max(r.end for r in tracks)
    if any(r.start - top > SNAP or bottom - r.end > SNAP for r in tracks):
        return None
    margin = .013 * (xs[-1] - xs[0])
    rails = [r.pos for r in horizontal if top - SNAP <= r.pos <= bottom + SNAP
             and max(abs(r.start - xs[0]), abs(r.end - xs[-1])) <= margin]
    if (len(rails) < 2 or min(rails) - top < ROW_MIN or abs(max(rails) - bottom) > SNAP):
        return None
    return Rule(top, tracks[0].pos, tracks[-1].pos)


def faint_forms(image, scale, doc, index, width, height):
    """Recover pale form grids only within independently visible, darker borders."""
    from heocr.pdf.ocrtables import _tables_at

    gray = image.convert("L")
    paper = paper_level(gray)
    level = paper - FAINT_INNER_DELTA
    if level <= INK_LEVEL or sum(gray.histogram()[:level]) > FAINT_DARK_SHARE * gray.width * gray.height:
        return []
    # Look slightly below the existing frame threshold before examining pale
    # interior rules. The independent border must span most of the page.
    borders, dark_columns = image_rulings(gray, scale, paper - 20)
    borders = [r for r in borders if r.end - r.start >= .5 * width]
    if not borders:
        return []
    horizontal, vertical = image_rulings(gray, scale, level)
    xs = _prior_columns(doc, index, width)
    head = _open_head(horizontal, vertical, xs, height) if xs else None
    if head:
        horizontal = sorted([*horizontal, head], key=lambda r: r.pos)
    found = []
    for table in _tables_at(gray, scale, level, (horizontal, vertical)):
        left, top, right, bottom = table.bbox
        if len(table.xs) < 4 or any(left < x1 and right > x0 and top < y1 and bottom > y0
                                    for x0, y0, x1, y1 in (other.bbox for other in found)):
            continue
        if any(left + SNAP < r.pos < right - SNAP and r.start <= top + SNAP and r.end >= bottom - SNAP
               for r in dark_columns):
            continue  # ordinary dark grids already have their own route
        matching = [r for r in borders if abs(r.start - left) <= SNAP and abs(r.end - right) <= SNAP]
        upper, lower = (any(abs(r.pos - y) <= SNAP for r in matching) for y in (top, bottom))
        if head and abs(top - head.pos) <= SNAP:
            if (not lower or len(table.rows) < 2 or len(xs) != len(table.xs)
                    or any(abs(x - y) > SNAP for x, y in zip(xs, table.xs))):
                continue
            table.flags.append("table_open_top_matched")
        elif not (upper and (lower or "table_open_bottom" in table.flags and bottom >= .8 * height)):
            continue
        table.flags.append("table_faint_frame")
        found.append(table)
    return found


def sparse_form(forms, image, scale):
    """Skip speculative numeric orientation reads on sparse three-field forms."""
    from heocr.pdf.numeric_grid import MIN_NUMBERS
    from heocr.pdf.ocrtables import cell_crop, cell_has_ink

    if not forms or any(len(t.xs) != 4 for t in forms):
        return False
    occupied = 0
    for table in forms:
        for row in table.rows:
            for cell in row:
                if cell["box"] is None:
                    return False
                crop = cell_crop(image, cell["box"], scale)
                if crop is not None and cell_has_ink(crop):
                    occupied += 1
                    if occupied >= MIN_NUMBERS:
                        return False
    return True
