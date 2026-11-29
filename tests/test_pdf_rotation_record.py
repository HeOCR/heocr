"""The record reports PDF boxes and page dimensions in the same frame."""

import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

import heocr
from pypdfium2 import PdfDocument

from tests.synth.pdf import PdfPage, lines_block, make_pdf


def fixture(**orientation):
    return make_pdf([PdfPage(
        width=320, height=460, origin=(-30, 60),
        lines=lines_block(["אלון סידר שני ספרים על המדף", "ציפור קטנה עפה ליד החלון"],
                          right=240, top=305),
        **orientation,
    )])


def boxes(record):
    return [(block["bbox"], [line["bbox"] for line in block["lines"]])
            for block in record["blocks"]]


class RotationRecordTest(unittest.TestCase):
    def test_rotated_text_layer_reports_boxes_in_its_reading_frame(self):
        plain = heocr.extract(fixture(), ocr=False).to_dict()
        expected_boxes = boxes(plain)
        self.assertTrue(expected_boxes and all(lines for _, lines in expected_boxes))
        for rotation in (90, 180, 270):
            for mode in ("turn", "rotate"):
                with self.subTest(rotation=rotation, mode=mode):
                    data = fixture(**{mode: rotation})
                    pdf = PdfDocument(data)
                    try:
                        shown_size = pdf.get_page_size(0)
                    finally:
                        pdf.close()
                    record = heocr.extract(data, ocr=False).to_dict()
                    self.assertEqual(heocr.validate(record), [])
                    page = record["pages"][0]
                    self.assertEqual((page["width"], page["height"]), (320, 460))
                    self.assertEqual(boxes(record), expected_boxes)
                    self.assertIn("page_rotated", page["flags"])
                    if mode == "turn":
                        self.assertNotIn("text_sideways_on_screen", page["flags"])
                        self.assertEqual(shown_size, (320, 460))
                    else:
                        self.assertIn("text_sideways_on_screen", page["flags"])
                        self.assertEqual(shown_size, (320, 460) if rotation == 180 else (460, 320))

    def test_forced_ocr_of_a_sideways_layer_uses_the_displayed_frame(self):
        command = [sys.executable, str(Path(__file__).parent / "synth" / "fake_tesseract.py")]
        with tempfile.TemporaryDirectory() as folder, mock.patch.dict(os.environ, {"FAKE_TESSDATA": folder}):
            os.environ.pop("TESSDATA_PREFIX", None)
            tessdata = Path(folder)
            (tessdata / "configs").mkdir()
            (tessdata / "configs/tsv").write_text("tessedit_create_tsv 1\n", encoding="utf-8")
            (tessdata / "heb.traineddata").write_bytes(b"invented stock fixture")
            tsv = tessdata / "page.tsv"
            tsv.write_text(
                "level\tpage_num\tblock_num\tpar_num\tline_num\tword_num\tleft\ttop\twidth\theight\tconf\ttext\n"
                "5\t1\t1\t1\t1\t1\t1500\t200\t200\t60\t95\tחלון\n",
                encoding="utf-8",
            )
            with mock.patch.dict(os.environ, {"FAKE_TSV": str(tsv)}):
                record = heocr.extract(fixture(rotate=90), force_ocr=True, tesseract=command,
                                       ocr_model="stock", check_numbers=False).to_dict()
        self.assertEqual(heocr.validate(record), [])
        page = record["pages"][0]
        self.assertEqual((page["width"], page["height"]), (460, 320))
        self.assertEqual(page["route"], "ocr")
        self.assertNotIn("text_sideways_on_screen", page["flags"])
        self.assertTrue(boxes(record))
        for block, lines in boxes(record):
            self.assertTrue(lines)
            for x0, y0, x1, y1 in [block, *lines]:
                self.assertTrue(320 < x0 < x1 <= page["width"])
                self.assertTrue(0 <= y0 < y1 <= page["height"])
