"""Ruled tables on a page whose text layer is someone's OCR over a full-page image.

Such a page's rulings are in the image, not in the PDF's vector paths, so the layer route found no table and gave a
form's questions, answers and comments as loose lines. When the page has no vector table, its rendering is searched
for ruled grids as a scan's is (``ocrtables.tables_in``, faint rulings included), and the layer's characters fill
their cells as they fill a vector grid's."""

from heocr.pdf.ocrtables import cell_crop, cell_has_faint_ink, cell_has_ink, tables_in
from heocr.pdf.tables import Table


def image_tables(page, render) -> tuple[list[Table], list[str]]:
    """The ruled grids in the page's image, in points, and the flag that says where they came from.
    ``render(page)`` gives the page as displayed, as a PIL image, and its scale in pixels per point."""
    image, scale = render(page)
    found = tables_in(image, scale)
    gray = image.convert("L")
    for table in found:
        for row in table.rows:
            for cell in row:
                if not cell["placeholder"]:
                    # Whether the image has ink in the cell: an empty layer cell is then told from a blank one.
                    crop = cell_crop(gray, cell["box"], scale)
                    cell["ink"] = crop is not None and (cell_has_ink(crop) or cell_has_faint_ink(crop))
    return found, (["ocr_layer_image_tables"] if found else [])
