"""Attach ruled raster grids to the page OCR already accepted."""

from dataclasses import replace

from heocr.contract import Block, Cell
from heocr.pdf.perspective import RectifiedGrid, _source_quad

FLAG = "ocr_ruled_table_region"


def _bounds(boxes):
    return [min(b[0] for b in boxes), min(b[1] for b in boxes),
            max(b[2] for b in boxes), max(b[3] for b in boxes)]


def _overlaps(a, b):
    return min(a[2], b[2]) > max(a[0], b[0]) and min(a[3], b[3]) > max(a[1], b[1])


def _within(point, polygon):
    x, y = point
    return all((bx - ax) * (y - ay) > (by - ay) * (x - ax)
               for (ax, ay), (bx, by) in zip(polygon, (*polygon[1:], polygon[0])))


def _centre(box, scale=1):
    return ((box[0] + box[2]) * scale / 2, (box[1] + box[3]) * scale / 2)


def _place(line, slots, scale):
    """Use whole accepted lines, or exact accepted tokens with original word boxes."""
    if not line._table_words:
        left, top, right, bottom = line.bbox
        y = (top + bottom) * scale / 2
        hits = [i for i, polygon in enumerate(slots)
                if _within((left * scale, y), polygon) and _within((right * scale, y), polygon)]
        return [(hits[0], line.text)] if len(hits) == 1 else None
    hits = [[i for i, polygon in enumerate(slots) if _within(_centre(box, scale), polygon)]
            for _, box in line._table_words]
    if any(len(hit) != 1 for hit in hits):
        return None
    if all(hit == hits[0] for hit in hits):
        return [(hits[0][0], line.text)]
    words = [text for text, _ in line._table_words]
    if line.text.split() != words:
        return None
    return [(hit[0], word) for hit, word in zip(hits, words)]


def _propose(image, scale, photo):
    from heocr.pdf import ocrtables, phone_tables

    if photo:
        grids = phone_tables.grids_from_phone(image, geometry_only=True)
        if grids:
            return grids
        from math import dist
        from heocr.pdf.perspective import _candidates, _projection, OUTLINE_PAD
        from heocr.pdf.tables import find_tables
        # Many captures fill the frame and have no visible paper edges. Look
        # for closed, near-axis-aligned grids in source coordinates as well.
        # This deliberately does not treat a curved sheet as a flat one.
        from PIL import Image

        factor = min(1, 1440 / max(image.size))
        preview = image.resize((round(image.width * factor), round(image.height * factor)),
                               Image.Resampling.BICUBIC)
        cell_scale = image.width / 420
        grids = phone_tables._narrow_grids(preview, cell_scale * factor)
        if not grids:
            # Rectify the rule network itself when the sheet edges are not
            # visible or its perspective is too weak for the paper detector.
            # The slightly lighter threshold recovers thin, antialiased rules.
            recovered = []
            for corners in _candidates(preview, cell_scale * factor):
                tl, tr, br, bl = corners
                width = round((dist(tl, tr) + dist(bl, br)) / 2)
                height = round((dist(tl, bl) + dist(tr, br)) / 2)
                pad = OUTLINE_PAD
                inverse = _projection(corners, width, height, pad)
                if inverse is None:
                    continue
                patch = preview.transform((width + 2 * pad, height + 2 * pad),
                                          Image.Transform.PERSPECTIVE, inverse,
                                          Image.Resampling.BICUBIC, fillcolor=255)
                horizontal, vertical = ocrtables.image_rulings(patch, cell_scale * factor, 185)
                found = [grid for grid in find_tables(horizontal, vertical, require_closed=True)
                         if len(grid.rows) >= 2 and len(grid.xs) >= 3]
                if len(found) == 1:
                    source_map = tuple(v / factor if i < 6 else v for i, v in enumerate(inverse))
                    recovered.append(RectifiedGrid(None, found[0], (), source_map, cell_scale * factor))
            return recovered if len(recovered) <= phone_tables._MAX_GRIDS else []
        if len(grids) > phone_tables._MAX_GRIDS:
            return []
        return [RectifiedGrid(None, grid, (), (1, 0, 0, 0, 1, 0, 0, 0), cell_scale)
                for grid in grids]
    return [RectifiedGrid(None, grid, (), (1, 0, 0, 0, 1, 0, 0, 0), scale)
            for grid in ocrtables.tables_in(image, scale)
            if "table_open_sides_inferred" not in grid.flags]


def _attach(blocks, proposal, scale, rtl):
    grid = proposal.grid
    box = proposal.source_box(grid.bbox, scale)
    if any(block.kind == "table" and block.bbox and _overlaps(box, block.bbox) for block in blocks):
        return None
    rows = [sorted(row, key=lambda cell: cell["col"], reverse=rtl) for row in grid.rows]
    cells = [cell for row in rows for cell in row if not cell["placeholder"]]
    factor = proposal.cell_scale or scale
    polygon = _source_quad(proposal.inverse, [v * factor for v in grid.bbox])
    slots = [_source_quad(proposal.inverse, [v * factor for v in cell["box"]]) for cell in cells]
    contents = [[] for _ in slots]
    moved = set()
    used_blocks = []
    for block in blocks:
        if block.kind != "text" or not block.lines or not block.bbox or not _overlaps(box, block.bbox):
            continue
        inside = [line for line in block.lines if _within(_centre(line.bbox, scale), polygon)]
        if not inside:
            continue
        # Keep labelled prose, note links and number/repair audit data in its original carrier.
        if (block.label or block.note_refs or block.checks or block.repairs
                or block.text != "\n".join(line.text for line in block.lines)):
            return None
        for line in inside:
            placements = _place(line, slots, scale)
            if placements is None or line.number_boxes or line.flags:
                return None
            by_cell = {}
            for slot, text in placements:
                by_cell.setdefault(slot, []).append(text)
            for slot, pieces in by_cell.items():
                contents[slot].append(" ".join(pieces))
            moved.add(id(line))
        used_blocks.append(block)
    positions = ((r, cell["col"]) for r, row in enumerate(rows) for cell in row if not cell["placeholder"])
    occupied = [position for position, text in zip(positions, contents) if text]
    if len({r for r, _ in occupied}) < 2 or len({c for _, c in occupied}) < 2:
        return None
    source = used_blocks[0]
    if any(block.role != source.role or block.half != source.half for block in used_blocks):
        return None
    output_cells = iter(Cell("\n".join(text), colspan=cell["colspan"], rowspan=cell["rowspan"],
                             bbox=proposal.source_box(cell["box"], scale))
                        for cell, text in zip(cells, contents))
    table = Block("table", page=source.page, role=source.role, half=source.half, bbox=box,
                  source="ocr", tool=source.tool, direction="rtl" if rtl else "ltr", ocr=source.ocr,
                  cells=[[Cell("", colspan=cell["colspan"], flags=["merged_above"]) if cell["placeholder"]
                          else next(output_cells) for cell in row] for row in rows],
                  flags=[FLAG, *dict.fromkeys(flag for block in used_blocks for flag in block.flags)])
    output = []
    placed = False
    for block in blocks:
        if not any(id(line) in moved for line in block.lines or ()):
            output.append(block)
            continue
        kept = []
        for line in block.lines:
            if id(line) not in moved:
                kept.append(line)
                continue
            if kept:
                output.append(replace(block, lines=kept, bbox=_bounds([line.bbox for line in kept]),
                                      text="\n".join(line.text for line in kept)))
                kept = []
            if not placed:
                output.append(table)
                placed = True
        if kept:
            output.append(replace(block, lines=kept, bbox=_bounds([line.bbox for line in kept]),
                                  text="\n".join(line.text for line in kept)))
    return output


def reuse_page_text(blocks, image, scale, *, photo, rtl):
    """Use visible grid rules without masking the page or running cell OCR."""
    for proposal in _propose(image, scale, photo):
        replacement = _attach(blocks, proposal, scale, rtl)
        if replacement is not None:
            blocks[:] = replacement
