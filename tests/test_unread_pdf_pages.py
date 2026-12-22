"""A PDF page with no text layer that the ordinary OCR leaves unread is read piece by piece too (heocr.pdf.reader): a scripted
ordinary reading, made-up detector and reader, drawn pages, invented text only."""

from io import BytesIO
import unittest
from unittest import mock

from PIL import Image, ImageDraw

import heocr
from heocr.contract import Block, Page, Unread
from heocr.ocr import pieces
from heocr.ocr.pieces import Piece
from heocr.pdf import reader
from tests.synth.pdf import PdfPage, make_pdf
from tests.test_photo_pieces import Reader

TEXTS = ["הילדים יצאו אל הגינה בבוקר", "ושתלו בה עגבניות וגזר", "בערב השקו את הערוגות"]
LINES = [Piece((1200, 1200 + 90 * k), 900, 40, 0.0) for k in range(3)]


def picture() -> Image.Image:
    page = Image.new("L", (800, 600), 170)
    for y in (150, 250, 350):
        ImageDraw.Draw(page).rectangle((100, y, 700, y + 25), fill=20)
    return page


def ordinary(text="", flag=None, confidence=90.0):
    """What the ordinary reading leaves on the record: ``text``, and ``flag`` when it says that it fell short."""
    def read(doc, index, page, width, height, page_class, signals, page_text, flags, rendered=None, **options):
        if text:
            doc.blocks.append(Block(kind="text", text=text, page=index, bbox=[10.0, 10.0, 90.0, 40.0], source="ocr",
                                    ocr={"status": "unverified", "mean_confidence": confidence}))
        if flag:
            doc.unread.append(Unread(scope="page", reason=flag, page=index))
        doc.pages.append(Page(index, width, height, page_class, "ocr", dict(signals), {"chars_total": 0, "chars_ocr": len(text)},
                              [*flags, *([flag] if flag else [])]))

    return read


class UnreadPdfPagesTest(unittest.TestCase):
    def extract(self, once, *, found=LINES, body=None, **options):
        self.engine, detector = Reader(list(TEXTS)), mock.Mock()
        detector.find.side_effect = lambda image: list(found)
        body = body or make_pdf([PdfPage(rasters=[(60, 300, 400, 300, picture())])])
        with mock.patch.object(reader, "engine_for", return_value=self.engine), mock.patch.object(reader, "number_engine_for", return_value=None), \
                mock.patch.object(reader, "_ocr_page_once", once), mock.patch.object(reader, "_plain_reread", return_value=False), \
                mock.patch.object(pieces, "detector_for", return_value=detector):
            doc = heocr.extract(body, check_numbers=False, ocr_try_turns=False, **options)
        self.assertEqual(heocr.validate(doc.to_dict()), [])
        self.assertEqual(len(doc.pages), 1)
        return doc

    def lines(self, doc):
        return [line.text for block in doc.blocks for line in block.lines or ()]

    def test_an_unread_page_is_read_piece_by_piece(self):
        for flag, text in (("ocr_found_no_text", ""), ("ocr_short_for_ink", "הילדים יצאו")):
            with self.subTest(flag):
                doc = self.extract(ordinary(text, flag))
                self.assertEqual(self.lines(doc), TEXTS)
                self.assertIn("ocr_pieces_for_unread_page", doc.pages[0].flags)
                self.assertNotIn(flag, doc.pages[0].flags)
                self.assertEqual(doc.unread, [])

    def test_a_page_that_gives_nothing_either_way_keeps_its_unread_record(self):
        doc = self.extract(ordinary("", "ocr_found_no_text"), found=[])
        self.assertEqual(doc.blocks, [])
        self.assertEqual([u.reason for u in doc.unread], ["ocr_found_no_text"])
        self.assertNotIn("ocr_pieces_for_unread_page", doc.pages[0].flags)

    def test_the_ordinary_reading_stays_unless_the_pieces_read_clearly_more(self):
        kept = " ".join(TEXTS)
        doc = self.extract(ordinary(kept, "ocr_short_for_ink"))
        self.assertGreater(self.engine.batches, 0)
        self.assertEqual([block.text for block in doc.blocks], [kept])
        self.assertEqual([u.reason for u in doc.unread], ["ocr_short_for_ink"])

    def test_a_page_that_reads_well_is_not_read_again(self):
        doc = self.extract(ordinary("שורה אחת בלבד"))
        self.assertEqual(self.engine.batches, 0)
        self.assertEqual([block.text for block in doc.blocks], ["שורה אחת בלבד"])

    def test_an_image_file_and_the_switched_off_reader_are_left_alone(self):
        body = BytesIO()
        picture().save(body, "PNG", dpi=(150, 150))
        for options in ({"body": body.getvalue()}, {"ocr_photo_pieces": False}):
            with self.subTest(list(options)):
                doc = self.extract(ordinary("שורה", "ocr_short_for_ink"), **options)
                self.assertEqual(self.engine.batches, 0)
                self.assertEqual([block.text for block in doc.blocks], ["שורה"])


if __name__ == "__main__":
    unittest.main()
