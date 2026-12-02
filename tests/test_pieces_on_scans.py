"""A scan whose tables the ordinary reading reports as misread is read piece by piece too (heocr.pdf.reader): a scripted
ordinary reading, made-up detector and reader, invented text only."""

import unittest
from io import BytesIO
from unittest import mock

from PIL import Image, ImageDraw

import heocr
from heocr.contract import Block, Page, Unread
from heocr.ocr import pieces
from heocr.ocr.pieces import Piece
from heocr.pdf import reader
from tests.test_photo_pieces import Reader

LINES = [Piece((600, 250 + 60 * k), 900, 30, 0.0) for k in range(3)]
READ = ["ראשונה אחת", "שנייה שתיים", "שלישית שלוש"]


def scan() -> Image.Image:
    """A flat scan: one level of paper everywhere."""
    page = Image.new("L", (1200, 1600), 255)
    ImageDraw.Draw(page).rectangle((150, 235, 1050, 265), fill=0)
    return page


def ordinary(text: str, reasons=(), confidence=90.0):
    def read(doc, index, page, width, height, page_class, signals, page_text, flags, rendered=None, **options):
        doc.blocks.append(Block(kind="text", text=text, page=index, bbox=[10.0, 10.0, 90.0, 40.0], source="ocr",
                                ocr={"status": "unverified", "mean_confidence": confidence}))
        doc.unread.extend(Unread(scope="block", reason=reason, page=index) for reason in reasons)
        doc.pages.append(Page(index, width, height, page_class, "ocr", dict(signals), {"chars_total": 0, "chars_read": len(text)}, list(flags)))

    return read


class PiecesOnScansTest(unittest.TestCase):
    def extract(self, once, engine, image=None, **options):
        body = BytesIO()
        (image or scan()).save(body, "PNG", dpi=(200, 200))
        detector = mock.Mock()
        detector.find.side_effect = lambda image: LINES
        options.setdefault("ocr_try_turns", False)
        with mock.patch.object(reader, "engine_for", return_value=engine), mock.patch.object(reader, "number_engine_for", return_value=None), \
                mock.patch.object(reader, "_ocr_page_once", once), mock.patch.object(pieces, "detector_for", return_value=detector):
            doc = heocr.extract(body.getvalue(), check_numbers=False, **options)
        self.assertEqual(heocr.validate(doc.to_dict()), [])
        return doc

    def test_misread_table_cells_send_the_page_to_the_piece_reader(self):
        for reason in ("table_cell_garbled", "table_cell_not_a_number"):
            with self.subTest(reason=reason):
                engine = Reader(list(READ))
                doc = self.extract(ordinary("טקסט", [reason]), engine)
                self.assertEqual([line.text for block in doc.blocks for line in block.lines], READ)
                self.assertIn("ocr_pieces_for_misread_tables", doc.pages[0].flags)
                self.assertEqual(len(doc.pages), 1)
                self.assertEqual([u.reason for u in doc.unread], [])  # what the replaced reading reported goes with it

    def test_a_page_that_reads_well_is_not_touched(self):
        engine = Reader([])
        doc = self.extract(ordinary("טקסט", ["ocr_short_for_ink"]), engine)
        self.assertEqual(engine.batches, 0)
        self.assertEqual([block.text for block in doc.blocks], ["טקסט"])
        self.assertNotIn("ocr_photo_pieces", doc.pages[0].flags)

    def test_the_ordinary_reading_stays_when_it_has_far_more_sure_letters(self):
        engine = Reader(list(READ))
        doc = self.extract(ordinary("מילה " * 40, ["table_cell_garbled"]), engine)
        self.assertEqual(engine.batches, 1)  # the pieces were read ...
        self.assertEqual([block.text for block in doc.blocks], ["מילה " * 40])  # ... and not kept
        self.assertEqual([u.reason for u in doc.unread], ["table_cell_garbled"])
        self.assertNotIn("ocr_pieces_for_misread_tables", doc.pages[0].flags)

    def test_unreadable_pieces_leave_the_ordinary_reading(self):
        engine = Reader(["א", "ב", "ג"], confidence=20.0)
        doc = self.extract(ordinary("טקסט", ["table_cell_garbled"]), engine)
        self.assertEqual([block.text for block in doc.blocks], ["טקסט"])
        self.assertEqual(len(doc.pages), 1)
        self.assertEqual([u.reason for u in doc.unread], ["table_cell_garbled"])

    def test_the_switch_that_turns_the_photo_reader_off_covers_scans_too(self):
        engine = Reader([])
        doc = self.extract(ordinary("טקסט", ["table_cell_garbled"]), engine, ocr_photo_pieces=False)
        self.assertEqual(engine.batches, 0)
        self.assertEqual([block.text for block in doc.blocks], ["טקסט"])


if __name__ == "__main__":
    unittest.main()
