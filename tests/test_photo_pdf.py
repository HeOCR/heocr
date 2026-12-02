"""A photo placed on a PDF page (what a phone scanning app writes) is read piece by piece like the same photo as an image file
(heocr.ocr.pieces, heocr.pdf.reader): made-up detector and reader, drawn pages, invented text only."""

import unittest
from unittest import mock

from PIL import Image, ImageDraw

import heocr
from heocr.ocr import pieces
from heocr.ocr.pieces import Piece
from heocr.pdf import reader
from tests.synth.pdf import PdfPage, TextLine, make_pdf
from tests.test_photo_pieces import Reader, shadow


def photo(width=1500, height=2000):
    """A page as a camera sees it: uneven light, a dark bar where each line is."""
    page = Image.new("L", (width, height), 250)
    for y in range(300, 1000, 150):
        ImageDraw.Draw(page).rectangle((200, y, 1300, y + 40), fill=30)
    return shadow(page)


LINES = [Piece((750, 320 + 150 * k), 1100, 40, 0.0) for k in range(5)]
TEXTS = ["שורה ראשונה", "שורה שנייה", "שורה שלישית", "שורה רביעית", "שורה חמישית"]


class PhotoInPdfTest(unittest.TestCase):
    def extract(self, page: PdfPage, *, texts=TEXTS, engine=None, **options):
        engine = engine or Reader(list(texts))
        detector = mock.Mock()
        detector.find.side_effect = lambda image: [Piece((p.centre[0] * image.width / 1500, p.centre[1] * image.height / 2000), p.width * image.width / 1500, p.height * image.width / 1500, 0.0) for p in LINES]
        options.setdefault("ocr_try_turns", False)
        with mock.patch.object(reader, "engine_for", return_value=engine), mock.patch.object(reader, "number_engine_for", return_value=None), \
                mock.patch.object(pieces, "detector_for", return_value=detector):
            doc = heocr.extract(make_pdf([page]), check_numbers=False, **options)
        self.engine = engine
        return doc

    def test_one_photo_on_a_page_is_read_piece_by_piece_at_its_own_resolution(self):
        doc = self.extract(PdfPage(rasters=[(0, 0, 595, 794, photo())]))
        self.assertIn("ocr_photo_pieces", doc.pages[0].flags)
        self.assertEqual([line.text for block in doc.blocks for line in block.lines], TEXTS)
        self.assertAlmostEqual(doc.pages[0].signals["photo_in_pdf_dpi"], 1500 / 595 * 72, delta=1.0)
        for block in doc.blocks:  # boxes are in points of the page
            self.assertTrue(0 <= block.bbox[0] < block.bbox[2] <= 595 and 0 <= block.bbox[1] < block.bbox[3] <= 842)
        self.assertEqual(heocr.validate(doc.to_dict()), [])

    def test_a_page_turned_by_its_rotate_entry_is_read_as_it_is_shown(self):
        flat = self.extract(PdfPage(rasters=[(0, 0, 595, 794, photo())]))
        turned = self.extract(PdfPage(rasters=[(0, 0, 595, 794, photo())], turn=90))
        self.assertEqual([b.text for b in turned.blocks], [b.text for b in flat.blocks])
        self.assertIn("ocr_photo_pieces", turned.pages[0].flags)

    def test_a_scan_with_clean_paper_is_read_as_before(self):
        clean = Image.new("L", (1500, 2000), 255)
        ImageDraw.Draw(clean).rectangle((200, 300, 1300, 340), fill=0)
        doc = self.extract(PdfPage(rasters=[(0, 0, 595, 794, clean)]), engine=Reader([]))
        self.assertNotIn("ocr_photo_pieces", doc.pages[0].flags)
        self.assertNotIn("photo_in_pdf_dpi", doc.pages[0].signals)
        self.assertEqual(self.engine.batches, 0)

    def test_two_pictures_or_a_text_layer_leave_the_page_alone(self):
        two = PdfPage(rasters=[(0, 0, 595, 400, photo()), (0, 400, 595, 400, photo())])
        self.assertNotIn("ocr_photo_pieces", self.extract(two, engine=Reader([])).pages[0].flags)
        layered = PdfPage(lines=[TextLine("טקסט של שכבה מלאה", 545, 700, 12)] * 12, rasters=[(0, 0, 595, 794, photo())])
        self.assertNotIn("ocr_photo_pieces", self.extract(layered, engine=Reader([])).pages[0].flags)

    def test_the_option_that_switches_the_photo_reader_off_covers_pdf_pages(self):
        doc = self.extract(PdfPage(rasters=[(0, 0, 595, 794, photo())]), engine=Reader([]), ocr_photo_pieces=False)
        self.assertNotIn("ocr_photo_pieces", doc.pages[0].flags)
        self.assertEqual(self.engine.batches, 0)


if __name__ == "__main__":
    unittest.main()
