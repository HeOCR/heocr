"""Searchable copies of pages that hold both lettering and a scan. Invented text only."""

import hashlib
import unittest
from contextlib import closing

import pypdfium2 as pdfium

from heocr.contract import Block, Document, Line, Page
from heocr.pdf.searchable import searchable_pdf
from tests.synth.pdf import PdfPage, lines_block, make_pdf


def block(text, box, source):
    return Block("text", text, page=0, bbox=box, lines=[Line(text, box)], source=source)


def words(data):
    with closing(pdfium.PdfDocument(data)) as pdf:
        return pdf[0].get_textpage().get_text_range()


class SearchableMixedTest(unittest.TestCase):
    def page(self, **kw):
        data = make_pdf([PdfPage(lines=lines_block(["ABC 000123"], top=30), images=[(0, 0, 595, 842)], **kw)])
        doc = Document(hashlib.sha256(data).hexdigest(), len(data), "pdf", "synthetic", 1,
                       [Page(0, 595, 842, "T6", "text_layer+ocr_regions")],
                       [block("האסיפה תתקיים ביום שלישי", [60, 100, 400, 116], "ocr"),
                        block("ABC 000123", [400, 800, 545, 815], "text_layer")])
        doc.blocks[0].flags.append("from_image_region")
        return data, doc

    def test_a_stamped_scan_is_searchable_and_the_stamp_is_not_doubled(self):
        for invisible in (False, True):
            with self.subTest(invisible=invisible):
                data, doc = self.page(invisible=invisible)
                out = searchable_pdf(doc, data)
                self.assertTrue(out.startswith(data))
                self.assertIn("האסיפה תתקיים ביום שלישי", words(out))
                self.assertEqual(words(out).count("000123"), 1)
                with closing(pdfium.PdfDocument(data)) as a, closing(pdfium.PdfDocument(out)) as b:
                    self.assertEqual(a[0].render().to_pil().tobytes(), b[0].render().to_pil().tobytes())

    def test_a_font_reread_is_not_printed_over_existing_letters(self):
        data, doc = self.page()
        doc.blocks[0].flags = ["from_font_code_line"]
        self.assertEqual(searchable_pdf(doc, data), data)
        doc.blocks[0].flags = []
        self.assertEqual(searchable_pdf(doc, data), data)

    def test_lettering_with_no_reading_beside_it_is_left_as_it_was(self):
        data, doc = self.page()
        del doc.blocks[0]
        self.assertEqual(searchable_pdf(doc, data), data)


if __name__ == "__main__":
    unittest.main()
