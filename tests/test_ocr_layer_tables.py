"""Ruled tables on a page whose text layer is someone's OCR over a scan (an outside retest's inspection forms).

The rulings are in the image, so before only the PDF's vector paths were searched and the form came out as loose
lines. The page is the light-ruled form of ``test_faint_rulings`` with an invisible layer of its cells' text."""

import unittest

import heocr
from tests.synth.pdf import PdfPage, TextLine, make_pdf
from tests.test_faint_rulings import ROW, ROWS, TEXTS, TOP, XS, form


def layered(image, *, rows=ROWS):
    lines = [TextLine(TEXTS[grey], XS[3 - c] - 12, 842 - (TOP + r * ROW + 30), size=10)
             for r, row in enumerate(rows) for c, grey in enumerate(row) if grey is not None]
    return make_pdf([PdfPage(lines=lines, invisible=True, rasters=[(0, 0, 595, 842, image)])])


class OcrLayerTablesTest(unittest.TestCase):
    def test_a_light_ruled_form_under_an_ocr_layer_is_a_table(self) -> None:
        doc = heocr.extract(layered(form()), ocr=False)
        page = doc.pages[0]
        self.assertIn("text_layer_is_ocr", page.flags)
        self.assertIn("ocr_layer_image_tables", page.flags)
        (table,) = [b for b in doc.blocks if b.kind == "table"]
        self.assertEqual(table.source, "text_layer")
        expected = [[TEXTS[g] if g is not None else "" for g in row] for row in ROWS]
        self.assertEqual([[c.text for c in row] for row in table.cells], expected)
        self.assertEqual(table.cells[4][1].text, "0")
        self.assertEqual(table.cells[3][1].text, "")
        self.assertIn("ruled_table", table.flags)
        for actual, wanted in zip(table.cells[0][0].bbox, [XS[2], TOP, XS[3], TOP + ROW], strict=True):
            self.assertAlmostEqual(actual, wanted, delta=1.5)  # the question cell's grid box, for joins and exports
        self.assertEqual(heocr.validate(doc.to_dict()), [])

    def test_a_blank_cell_a_cell_of_unread_ink_and_a_zero_are_three_things(self) -> None:
        # The layer has no text for row 3's answer (12), though the image has ink there: a mark its OCR missed.
        missed = [list(row) for row in ROWS]
        missed[2][1] = None
        doc = heocr.extract(layered(form(), rows=missed), ocr=False)
        (table,) = [b for b in doc.blocks if b.kind == "table"]
        self.assertEqual((table.cells[2][1].text, table.cells[2][1].flags), ("", ["layer_empty_with_ink"]))
        self.assertEqual((table.cells[3][1].text, table.cells[3][1].flags), ("", ["empty_no_ink"]))  # a blank answer
        self.assertEqual((table.cells[4][1].text, table.cells[4][1].flags), ("0", []))  # a printed 0 is a value
        self.assertEqual(table.cells[0][2].flags, ["empty_no_ink"])  # a blank comment
        self.assertIn("table_cell_ink_unread", table.flags)
        self.assertEqual(heocr.validate(doc.to_dict()), [])

    def test_an_omitted_zero_is_unread_ink_with_its_cell_box(self) -> None:
        missed = [list(row) for row in ROWS]
        missed[4][1] = None
        doc = heocr.extract(layered(form(), rows=missed), ocr=False)
        (table,) = [b for b in doc.blocks if b.kind == "table"]
        answer = table.cells[4][1]
        self.assertEqual((answer.text, answer.flags), ("", ["layer_empty_with_ink"]))
        for actual, wanted in zip(answer.bbox, [XS[1], TOP + 4 * ROW, XS[2], TOP + 5 * ROW], strict=True):
            self.assertAlmostEqual(actual, wanted, delta=1.5)

    def test_vector_tables_do_not_carry_the_ink_flags(self) -> None:
        from tests.test_table_continuations import fragment

        doc = heocr.extract(make_pdf([fragment(400, [("2", "", "סגול"), ("", "צל", "ירוק")])]), ocr=False)
        (table,) = [b for b in doc.blocks if b.kind == "table"]
        self.assertEqual(table.cells[1][1].text, "")
        self.assertTrue(all(not c.flags for row in table.cells for c in row))

    def test_a_dark_ruled_form_under_an_ocr_layer_is_a_table_too(self) -> None:
        doc = heocr.extract(layered(form(ruling=0)), ocr=False)
        self.assertEqual(len([b for b in doc.blocks if b.kind == "table"]), 1)

    def test_an_ocr_layer_over_a_scan_without_rulings_has_no_table(self) -> None:
        from PIL import Image

        doc = heocr.extract(layered(Image.new("L", form().size, 255)), ocr=False)
        self.assertEqual([b for b in doc.blocks if "ruled_table" in b.flags], [])  # aligned text may still be an unruled table
        self.assertNotIn("ocr_layer_image_tables", doc.pages[0].flags)


if __name__ == "__main__":
    unittest.main()
