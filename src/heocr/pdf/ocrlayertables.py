"""Ruled tables on a page whose text layer is someone's OCR over a full-page image.

Such a page's rulings are in the image, not in the PDF's vector paths, so the layer route found no table and gave a
form's questions, answers and comments as loose lines. When the page has no vector table, its rendering is searched
for ruled grids as a scan's is (``ocrtables.tables_in``, faint rulings included), and the layer's characters fill
their cells as they fill a vector grid's."""

from heocr.ocr.regions import INK_LEVEL, paper_level
from heocr.pdf.ocrtables import FAINT_DARK_SHARE, FAINT_INNER_DELTA, _tables_at, cell_crop, cell_has_faint_ink, cell_has_ink, tables_in
from heocr.pdf.tables import SNAP, Table


def _faint_siblings(gray, scale: float, known: list[Table]) -> list[Table]:
    """A second, faint closed grid can repeat the columns of a grid the first pass read."""
    level = paper_level(gray) - FAINT_INNER_DELTA
    if level <= INK_LEVEL or not any(len(t.xs) >= 3 for t in known):
        return []
    counts = gray.histogram()
    if sum(counts[:level]) > FAINT_DARK_SHARE * sum(counts):
        return []
    found = []
    for table in _tables_at(gray, scale, level):
        if len(table.rows) < 2 or not any(
            len(grid.xs) >= 3 and len(table.xs) == len(grid.xs)
            and all(abs(a - b) <= SNAP for a, b in zip(table.xs, grid.xs)) for grid in known
        ):
            continue
        a = table.bbox
        if any(a[0] < b[2] and a[2] > b[0] and a[1] < b[3] and a[3] > b[1]
               for b in (other.bbox for other in known + found)):
            continue
        table.flags.append("table_faint_sibling")
        found.append(table)
    return found


def image_tables(page, render) -> tuple[list[Table], list[str]]:
    """The ruled grids in the page's image, in points, and the flag that says where they came from.
    ``render(page)`` gives the page as displayed, as a PIL image, and its scale in pixels per point."""
    image, scale = render(page)
    found = tables_in(image, scale)
    gray = image.convert("L")
    found.extend(_faint_siblings(gray, scale, found))
    for table in found:
        for row in table.rows:
            for cell in row:
                if not cell["placeholder"]:
                    # Whether the image has ink in the cell: an empty layer cell is then told from a blank one.
                    crop = cell_crop(gray, cell["box"], scale)
                    cell["ink"] = crop is not None and (cell_has_ink(crop) or cell_has_faint_ink(crop))
    return found, (["ocr_layer_image_tables"] if found else [])
