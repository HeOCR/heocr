"""Quarter-turn probes operate on real image patches with scripted OCR."""

from io import BytesIO
import unittest
from unittest.mock import Mock, patch

from PIL import Image, ImageDraw

import heocr
from heocr.cli import _parser
from heocr.ocr import orientation, table_turns
from heocr.ocr.tesseract import OcrLine, OcrResult, OcrUnavailable, OcrWord
from tests.synth.numeric_scan import numeric_sheet


def result(text="1234", confidence=95, count=16):
    words = [OcrWord(text, [20 + i * 35, 20, 48 + i * 35, 36], confidence) for i in range(count)]
    return OcrResult([OcrLine(" ".join([text] * count), [20, 20, 580, 36], [confidence] * count, ("1", "1"), words)])


class TableTurnTest(unittest.TestCase):
    def test_sideways_scans_and_half_turn(self):
        for incoming in (90, 180, 270):
            with self.subTest(incoming=incoming):
                image = orientation.turned(numeric_sheet(), incoming)
                angle, horizontal, vertical = table_turns.projection(image)
                patch_image = table_turns._patch(image, angle)
                expected = orientation.turned(patch_image, 360 - incoming)
                engine = Mock(hebrew_page=True)

                def recognize(sample, dpi, psm):
                    self.assertEqual((dpi, psm), (300, 6))
                    self.assertIsNone(engine.hebrew_page)
                    engine.hebrew_page = False
                    return result(confidence=95 if sample.tobytes() == expected.tobytes() else 10)

                engine.recognize.side_effect = recognize
                self.assertEqual(table_turns.table_turn(engine, image, 300, lambda: False), 360 - incoming)
                self.assertTrue(engine.hebrew_page)
                self.assertEqual(engine.recognize.call_count, 4)

    def test_weak_tied_prose_and_missing_reads_never_force_a_turn(self):
        image = numeric_sheet()
        engine = Mock(hebrew_page=None)
        for readings in ([result()] * 4, [result(confidence=10)] * 3 + [result(count=7)],
                         [result(confidence=10)] * 3 + [result("words")], [OcrUnavailable("offline")]):
            engine.recognize.side_effect = readings
            self.assertEqual(table_turns.table_turn(engine, image, 300, lambda: False), 0)

    def test_few_numbers_keep_a_page_that_reads_far_better_as_it_stands(self):
        engine = Mock(hebrew_page=None)
        image = numeric_sheet()
        weak = [result(count=5, confidence=60)] * 3
        for first, expected in ((result(count=4), 0), (result(count=3), None)):
            engine.recognize.side_effect = [first] + [result(count=1, confidence=46)] * 3
            self.assertEqual(table_turns.numeric_turn(engine, image, 300, lambda: False, sparse=True), expected)
        engine.recognize.side_effect = [result(count=5)] + weak  # better, but not twice as good
        self.assertIsNone(table_turns.numeric_turn(engine, image, 300, lambda: False, sparse=True))
        engine.recognize.side_effect = [result(count=4)] + [result(count=1, confidence=46)] * 3
        self.assertIsNone(table_turns.numeric_turn(engine, image, 300, lambda: False))  # not asked to

    def test_the_sample_is_taken_beside_a_painted_band(self):
        image = Image.new("L", (1600, 1600), 255)
        draw = ImageDraw.Draw(image)
        draw.rectangle((100, 100, 1500, 400), fill=20)
        for y in range(900, 1400, 50):
            for x in range(200, 1400, 60):
                draw.rectangle((x, y, x + 24, y + 26), outline=0, width=4)
        patch_image = table_turns._patch(image, 0, 200)
        self.assertLess(sum(patch_image.histogram()[:128]), .3 * patch_image.width * patch_image.height)
        self.assertGreater(sum(patch_image.histogram()[:128]), 0)

    def test_automatic_probe_distinguishes_upright_from_abstention(self):
        engine = Mock(hebrew_page=None)
        engine.recognize.side_effect = [result()] + [result(confidence=10)] * 3 + [result()] * 4
        image = numeric_sheet()
        self.assertEqual(table_turns.numeric_turn(engine, image, 300, lambda: False), 0)
        self.assertIsNone(table_turns.numeric_turn(engine, image, 300, lambda: False))

    def test_blank_or_stopped_does_not_probe(self):
        engine = Mock()
        self.assertEqual(table_turns.table_turn(engine, Image.new("L", (800, 600), 255), 300, lambda: False), 0)
        self.assertEqual(table_turns.table_turn(engine, numeric_sheet(), 300, lambda: True), 0)
        engine.recognize.assert_not_called()

    def test_opt_in_precedes_detection_and_preserves_original_frame(self):
        body = BytesIO()
        orientation.turned(numeric_sheet(), 90).save(body, "PNG", dpi=(300, 300))
        for enabled in (False, True):
            engine = Mock(lang="heb", psm=3, version="invented", route=None, failures=0)
            engine.recognize.return_value = result()
            with patch("heocr.pdf.reader.engine_for", return_value=engine), \
                 patch("heocr.ocr.table_turns.table_turn", return_value=270) as probe, \
                 patch("heocr.pdf.reader.tables_in", return_value=[]) as detect:
                doc = heocr.extract(body.getvalue(), ocr_table_turns=enabled, ocr_try_turns=False,
                                    ocr_scan_tables=False, ocr_photo_pieces=False, check_numbers=False)
            self.assertEqual(probe.called, enabled)
            self.assertEqual(detect.call_args_list[0].args[0].size, (960, 640) if enabled else (640, 960))
            self.assertEqual(doc.pages[0].signals.get("ocr_page_turn_degrees"), 270 if enabled else None)
            self.assertAlmostEqual(doc.pages[0].width, 640 * .24, delta=.1)
            self.assertEqual(heocr.validate(doc.to_dict()), [])

    def test_a_sure_quarter_turn_needs_no_numbers(self):
        image, engine = numeric_sheet(), Mock(hebrew_page=None)
        weak = result(confidence=10)
        for readings, turn, sure in (([weak, weak, result("words"), weak], None, [90]),
                                     ([weak, weak, result("words", count=8), weak], None, []),
                                     ([result("words", count=12), weak, result("words"), weak], None, []),
                                     ([weak, result("words"), weak, weak], None, []),
                                     ([weak, weak, weak, result()], 270, [270])):
            engine.recognize.side_effect = readings
            found = []
            self.assertEqual(table_turns.numeric_turn(engine, image, 300, lambda: False, found), turn)
            self.assertEqual(found, sure)

    def test_numbers_stand(self):
        def table(*texts):
            return Mock(kind="table", cells=[[Mock(text=text) for text in texts]])

        self.assertTrue(table_turns.numbers_stand([table("1,234", "5.6%", "", "שם")]))
        self.assertTrue(table_turns.numbers_stand([table(*["7"] * 8, *["שם"] * 40)]))
        self.assertFalse(table_turns.numbers_stand([table("0 יש", ":", "12", "שם", "ג")]))
        self.assertFalse(table_turns.numbers_stand([Mock(kind="text", cells=[])]))

    def test_a_sure_turn_is_read_again_unless_the_page_stands(self):
        def probe(engine, image, dpi, stop, sure=None, sparse=False):
            sure.append(270)

        body = BytesIO()
        orientation.turned(numeric_sheet(), 90).save(body, "PNG", dpi=(300, 300))
        for stands, options, expected in ((False, {}, 270), (True, {}, None), (False, {"ocr_try_turns": False}, None)):
            engine = Mock(lang="heb", psm=3, version="invented", route=None, failures=0)
            engine.recognize.return_value = result()
            with patch("heocr.pdf.reader.engine_for", return_value=engine), \
                 patch("heocr.pdf.numeric_grid.candidate", return_value=True), \
                 patch("heocr.pdf.numeric_grid.reconstruct", return_value=None), \
                 patch("heocr.pdf.scantables.page_boxes", return_value=[]), \
                 patch("heocr.ocr.table_turns.numbers_stand", return_value=stands), \
                 patch("heocr.ocr.table_turns.numeric_turn", side_effect=probe):
                doc = heocr.extract(body.getvalue(), check_numbers=False, **options)
            self.assertEqual(doc.pages[0].signals.get("ocr_page_turn_degrees"), expected)
            self.assertEqual("ocr_page_turned" in doc.pages[0].flags, expected is not None)
            self.assertAlmostEqual(doc.pages[0].width, 640 * .24, delta=.1)
            self.assertEqual(heocr.validate(doc.to_dict()), [])

    def test_options(self):
        self.assertTrue(_parser().parse_args(["--ocr-table-turns", "scan.pdf"]).ocr_table_turns)
        with self.assertRaisesRegex(ValueError, "ocr_table_turns needs OCR"):
            heocr.extract(b"", ocr=False, ocr_table_turns=True)
