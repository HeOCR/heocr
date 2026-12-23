"""Lines and images inside a form that the page draws moved and scaled stand where the page shows them (invented text)."""

import io
import unittest

import pypdfium2 as pdfium
from PIL import Image

import heocr
from heocr.pdf.classify import object_stats
from heocr.pdf.forms import form_matrix, placed
from heocr.pdf.tables import rulings
from tests.synth.pdf import PdfPage, TextLine, make_pdf

XS, TOP, STEP = [100.0, 220.0, 340.0, 460.0], 700.0, 24.0
ROWS = [["12", "קדרות", "א"], ["34", "אריגה", "ב"], ["56", "נגרות", "ג"], ["78", "צורפות", "ד"]]


def table_page() -> bytes:
    bottom = TOP - STEP * len(ROWS)
    rules = [(XS[0], TOP - STEP * k, XS[-1], TOP - STEP * k) for k in range(len(ROWS) + 1)] + [(x, TOP, x, bottom) for x in XS]
    lines = [TextLine(t, XS[c + 1] - 8, TOP - STEP * k - 16, size=10) for k, row in enumerate(ROWS) for c, t in enumerate(row)]
    return make_pdf([PdfPage(lines=lines, rules=rules)])


def as_form(data: bytes, *matrices) -> bytes:
    """The first page of a PDF drawn as a form with a matrix, that page again as a form, and so on."""
    for matrix in matrices:
        source, out = pdfium.PdfDocument(data), pdfium.PdfDocument.new()
        page = out.new_page(595, 842)
        form = source.page_as_xobject(0, out).as_pageobject()
        form.set_matrix(pdfium.PdfMatrix(*matrix))
        page.insert_obj(form)
        page.gen_content()
        buffer = io.BytesIO()
        out.save(buffer)
        data = buffer.getvalue()
    return data


class Forms(unittest.TestCase):
    def cells(self, data):
        tables = [b for b in heocr.extract(data, ocr=False).blocks if b.kind == "table"]
        return [[c.text for c in row] for table in tables for row in table.cells]

    def test_a_table_in_a_moved_and_scaled_form_is_read_as_on_the_page_itself(self):
        whole = self.cells(table_page())
        self.assertEqual(whole, [list(reversed(row)) for row in ROWS])
        for matrices in ([(0.8, 0, 0, 0.8, 60, 90)], [(0.9, 0, 0, 0.9, 30, 40), (0.8, 0, 0, 0.9, 50, 20)]):
            self.assertEqual(self.cells(as_form(table_page(), *matrices)), whole)

    def test_the_lines_of_a_form_in_a_form_take_both_matrices(self):
        document = pdfium.PdfDocument(as_form(table_page(), (0.5, 0, 0, 0.5, 30, 40), (0.8, 0, 0, 0.9, 50, 20)))
        horizontal, vertical = rulings(document[0])
        self.assertEqual([round(r.pos) for r in vertical], [round((x * 0.5 + 30) * 0.8 + 50) for x in XS])
        self.assertAlmostEqual(min(r.pos for r in horizontal), 842 - ((TOP * 0.5 + 40) * 0.9 + 20), places=1)

    def test_an_image_in_a_form_covers_what_the_page_shows(self):
        data = make_pdf([PdfPage(rasters=[(0, 0, 595, 842, Image.new("L", (595, 842), 200))])])
        self.assertAlmostEqual(object_stats(pdfium.PdfDocument(data)[0]).image_coverage, 1.0, places=2)
        half = as_form(data, (0.5, 0, 0, 0.5, 30, 40))
        self.assertAlmostEqual(object_stats(pdfium.PdfDocument(half)[0]).image_coverage, 0.25, places=2)

    def test_a_box_turned_by_its_form_is_the_box_around_it(self):
        self.assertEqual(placed((0, 1, -1, 0, 100, 0), (10, 20, 30, 60)), (40, 10, 80, 30))

    def test_a_page_with_no_form_keeps_its_places(self):
        page = pdfium.PdfDocument(table_page())[0]
        self.assertEqual({form_matrix(o) for o in page.get_objects()}, {(1.0, 0.0, 0.0, 1.0, 0.0, 0.0)})
