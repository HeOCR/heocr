"""``ocr_scan_pieces``: every scan is read piece by piece too, not only one whose table cells came out misread, and the rule
of ``tests/test_pieces_on_scans.py`` keeps the better reading (scripted ordinary reading, made-up detector and reader)."""

import unittest
from unittest import mock

import heocr
from heocr.pdf import reader
from tests.test_photo_pieces import Reader
from tests import test_pieces_on_scans as base
from tests.test_pieces_on_scans import READ, ordinary, scan


class ScanPiecesTest(unittest.TestCase):
    extract = base.PiecesOnScansTest.extract
    found = base.PiecesOnScansTest.found

    def test_by_default_a_page_without_misread_cells_is_read_once(self):
        engine = Reader(list(READ))
        doc = self.extract(ordinary("טקסט"), engine)
        self.assertEqual(engine.batches, 0)
        self.assertEqual([block.text for block in doc.blocks], ["טקסט"])
        self.assertNotIn("scan_pieces", doc.options["ocr"])

    def test_with_the_option_it_is_read_piece_by_piece_and_the_surer_reading_stays(self):
        engine = Reader(list(READ))
        doc = self.extract(ordinary("טקסט"), engine, ocr_scan_pieces=True)
        self.assertEqual(engine.batches, 1)
        self.assertEqual([line.text for block in doc.blocks for line in block.lines], READ)
        self.assertIn("ocr_pieces_for_misread_tables", doc.pages[0].flags)
        self.assertEqual(len(doc.pages), 1)
        self.assertIs(doc.options["ocr"]["scan_pieces"], True)

    def test_with_the_option_an_ordinary_reading_with_far_more_sure_letters_stays(self):
        engine = Reader(list(READ))
        doc = self.extract(ordinary("מילה " * 40), engine, ocr_scan_pieces=True)
        self.assertEqual(engine.batches, 1)
        self.assertEqual([block.text for block in doc.blocks], ["מילה " * 40])
        self.assertNotIn("ocr_pieces_for_misread_tables", doc.pages[0].flags)

    def test_the_photo_reader_switch_still_turns_it_off(self):
        engine = Reader([])
        doc = self.extract(ordinary("טקסט"), engine, ocr_scan_pieces=True, ocr_photo_pieces=False)
        self.assertEqual(engine.batches, 0)
        self.assertEqual([block.text for block in doc.blocks], ["טקסט"])

    def test_the_option_keeps_the_ordinary_reading_and_its_line_reader(self):
        seen = []

        def once(doc, *args, **kwargs):
            seen.append(reader._ordinary_reading(doc))
            ordinary("טקסט")(doc, *args, **kwargs)

        self.extract(once, Reader(list(READ)), ocr_scan_pieces=True)
        self.assertEqual(seen, [True])

    def test_the_option_needs_ocr_and_a_fixed_profile_refuses_it(self):
        from io import BytesIO

        body = BytesIO()
        scan().save(body, "PNG", dpi=(200, 200))
        with self.assertRaisesRegex(ValueError, "needs OCR"):
            heocr.extract(body.getvalue(), ocr=False, ocr_scan_pieces=True)
        with self.assertRaisesRegex(ValueError, "fixes"):
            heocr.extract(body.getvalue(), profile="fast-mix-v3", ocr_capture_type="phone", ocr_scan_pieces=True)

    def test_the_cli_passes_it(self):
        from heocr import cli

        with mock.patch("heocr.cli.extract", side_effect=SystemExit(0)) as extract, \
             mock.patch("heocr.cli._input_source", return_value=b""):
            with self.assertRaises(SystemExit):
                cli.main(["--ocr-scan-pieces", "page.png"])
        self.assertIs(extract.call_args.kwargs["ocr_scan_pieces"], True)


if __name__ == "__main__":
    unittest.main()
