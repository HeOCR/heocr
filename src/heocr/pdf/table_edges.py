"""Recover one-row fragments of a raster form at a page break.

A closed grid supplies the columns. Two matching horizontal rules enclose the
bottom row. At the next page's head, a matching closing rule and the previous
fragment corroborate the first row. Without this evidence the text stays in
the ordinary page flow.
"""

from heocr.ocr.regions import INK_LEVEL, paper_level
from heocr.pdf.ocrtables import FAINT_DARK_SHARE, FAINT_INNER_DELTA, image_rulings
from heocr.pdf.tables import SNAP, Table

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


def recover(gray, scale, tables, lines, doc, index, width, height):
    candidates = [t.xs for t in tables if len(t.rows) >= 2 and 3 <= len(t.xs) <= 4]
    if not candidates:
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
