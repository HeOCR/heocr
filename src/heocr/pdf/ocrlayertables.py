"""Ruled tables on a page whose text layer is someone's OCR over a full-page image.

Such a page's rulings are in the image, not in the PDF's vector paths, so the layer route found no table and gave a
form's questions, answers and comments as loose lines. When the page has no vector table, its rendering is searched
for ruled grids as a scan's is (``ocrtables.tables_in``, faint rulings included), and the layer's characters fill
their cells as they fill a vector grid's."""

from heocr.pdf.ocrtables import tables_in
from heocr.pdf.tables import Table


def image_tables(page, render) -> tuple[list[Table], list[str]]:
    """The ruled grids in the page's image, in points, and the flag that says where they came from.
    ``render(page)`` gives the page as displayed, as a PIL image, and its scale in pixels per point."""
    image, scale = render(page)
    found = tables_in(image, scale)
    return found, (["ocr_layer_image_tables"] if found else [])
