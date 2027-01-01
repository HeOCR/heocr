"""Opt-in guarded routing on invented strokes. No external OCR or weights."""

import contextlib
from importlib.util import find_spec
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import heocr
from heocr.cli import main
from heocr.contract import Block
from heocr.handwriting_page import HandwritingPageConfig, _contains_code, _guarded_print, _guarded_votes
from tests.test_handwriting_page import FakeSegmenter, PIN, box_line, invented_page, png, print_engine, tiff


class GuardedRouteTest(unittest.TestCase):
    def route(self, *, score=2.5, code=False, printed=24, lines=5, path="heocr"):
        config = (HandwritingPageConfig(path, "guarded", "fixture.onnx", PIN) if path == "heocr"
                  else HandwritingPageConfig(path, "guarded"))
        seg = FakeSegmenter([box_line(50, y, 370, y + 18) for y in range(10, 210, 40)])
        reader = Mock()
        reader.read.side_effect = [("שורת דוגמה", .94 if i < lines else .4) for i in range(5)]
        with (patch("heocr.handwriting_page._gate_score", return_value=(score, 1.7)),
              patch("heocr.handwriting_page._contains_code", side_effect=[code]) as scan,
              patch("heocr.handwriting_page.load_segmenter", return_value=seg) as load,
              patch("heocr.handwriting_page.load_line_reader", return_value=reader),
              patch("heocr.handwriting_page.can_be_handwriting", return_value=True),  # the strokes are placeholders
              patch("heocr.pdf.reader.engine_for", return_value=print_engine(printed)),
              patch("heocr.pdf.reader.number_engine_for", return_value=None)):
            doc = heocr.extract(png(invented_page()), handwriting=config, check_numbers=False)
        self.assertEqual(heocr.validate(doc.to_dict()), [])
        return doc, scan, load

    def test_veto_precedes_handwriting_load(self):
        for args, reason in [
            (dict(score=1.9), "geometry"), (dict(score=None), "geometry"), (dict(score=float("nan")), "geometry"),
            (dict(score=1.74, path="ruled"), "geometry"),
            (dict(code=True), "code"), (dict(code=ImportError("private")), "code_check_unavailable"),
            (dict(code=RuntimeError("private")), "code_check_unavailable"), (dict(printed=95), "print"),
        ]:
            with self.subTest(reason=reason):
                doc, scan, load = self.route(**args)
                self.assertEqual(doc.text.strip(), "הטקסט הרגיל")
                decision = doc.pages[0].signals["hw_page_auto"]
                self.assertFalse(decision["routed"])
                self.assertEqual(decision["veto"], reason)
                self.assertNotIn("private", str(doc.to_dict()))
                self.assertEqual(scan.called, reason != "geometry")
                load.assert_not_called()

    def test_print_dominance_even_when_coverage_is_poor(self):
        def text(n, confidence):
            return Block("text", "א" * n, ocr={"mean_confidence": confidence})

        page = SimpleNamespace(signals={})
        for blocks in ([Block("table", "דוגמה")], [Block("text", "דוגמה")], [text(100, 76)],
                       [text(60, 90), text(40, 5)]):
            self.assertTrue(_guarded_print(page, blocks, ruled=True))
        self.assertTrue(_guarded_print(page, [text(100, 51)], ruled=False))
        self.assertFalse(_guarded_print(page, [text(10, 95), text(90, 20)], ruled=True))

    def test_geometry_and_lines_are_both_required(self):
        doc, _, _ = self.route(score=2.0)
        self.assertTrue(doc.pages[0].signals["hw_page_auto"]["routed"])
        self.assertEqual(doc.text.count("שורת דוגמה"), 5)
        doc, _, _ = self.route(lines=4)
        self.assertEqual(doc.pages[0].signals["hw_page_auto"]["veto"], "line_confidence")
        self.assertEqual(doc.text.strip(), "הטקסט הרגיל")
        doc, _, _ = self.route(path="ruled", score=1.75)
        self.assertIn("handwriting_responses_only", doc.pages[0].flags)
        self.assertFalse(_guarded_votes(8, 89, 100, ruled=True))
        self.assertTrue(_guarded_votes(8, 90, 100, ruled=True))
        self.assertFalse(_guarded_votes(11, 60, 100, ruled=False))
        self.assertTrue(_guarded_votes(12, 60, 100, ruled=False))

    @unittest.skipUnless(find_spec("scipy"), "optional handwriting-guard extra")
    def test_code_veto_is_per_frame_and_does_not_record_payloads(self):
        from heocr.handwriting_geometry import has_finder_pattern

        self.assertFalse(has_finder_pattern(invented_page()))
        scanner = Mock()
        scanner.read_barcodes.side_effect = [[], [SimpleNamespace(valid=True, text="private payload", format=SimpleNamespace(name="QRCode"))]]
        with (patch.dict("sys.modules", zxingcpp=scanner),
              patch("heocr.handwriting_page._gate_score", return_value=(3, 1.7)),
              patch("heocr.handwriting_page.load_segmenter", return_value=FakeSegmenter([])) as load,
              patch("heocr.handwriting_page.load_line_reader", return_value=Mock()),
              patch("heocr.pdf.reader.engine_for", return_value=print_engine(23, 23)),
              patch("heocr.pdf.reader.number_engine_for", return_value=None)):
            doc = heocr.extract(tiff(invented_page(), invented_page()),
                                handwriting=HandwritingPageConfig("ruled", "guarded"), check_numbers=False)
        self.assertEqual(scanner.read_barcodes.call_count, 2)
        load.assert_called_once()
        self.assertEqual(doc.pages[1].signals["hw_page_auto"]["veto"], "code")
        self.assertNotIn("private payload", str(doc.to_dict()))

    def test_cli_never_selects_probe_automatically(self):
        with (TemporaryDirectory() as folder, contextlib.redirect_stdout(StringIO()) as out,
              patch("heocr.handwriting_page.load_segmenter") as load,
              patch("heocr.pdf.reader.engine_for", return_value=print_engine(90)),
              patch("heocr.pdf.reader.number_engine_for", return_value=None)):
            path = Path(folder) / "ink.png"
            path.write_bytes(png(invented_page()))
            main([str(path), "-f", "json", "--hw-page-path", "kraken-blla", "--hw-page-mode", "guarded"])
            self.assertIn("hw_page_auto_needs_own_segmenter", out.getvalue())
            load.assert_not_called()

    @unittest.skipUnless(find_spec("scipy"), "optional handwriting-guard extra")
    def test_single_surviving_finder_on_a_damaged_code(self):
        from PIL import ImageDraw
        from heocr.handwriting_geometry import has_finder_pattern

        image = invented_page()
        draw = ImageDraw.Draw(image)
        draw.rectangle((0, 0, 34, 34), outline=0, width=5)
        self.assertFalse(has_finder_pattern(image))
        draw.rectangle((10, 10, 24, 24), fill=0)
        self.assertTrue(has_finder_pattern(image))

    @unittest.skipUnless(find_spec("zxingcpp") and find_spec("scipy"), "optional handwriting-guard extra")
    def test_real_scanner_on_invented_qr_and_linear_barcode(self):
        import numpy as np
        from PIL import Image
        import zxingcpp

        for fmt in (zxingcpp.BarcodeFormat.QRCode, zxingcpp.BarcodeFormat.Code128):
            page = invented_page(1000, 800)
            symbol = zxingcpp.write_barcode(fmt, "HEOCR123", width=280, height=160)
            page.paste(Image.fromarray(np.asarray(symbol)), (500, 320))
            self.assertTrue(_contains_code(page))

    def test_a_databar_seen_in_writing_is_no_code_and_other_codes_are(self):
        import heocr.handwriting_geometry  # noqa: F401  (before the scanner is replaced)

        def symbol(name):
            return SimpleNamespace(valid=True, format=SimpleNamespace(name=name, value=1))

        for found, code in ((["DataBar"], False), (["DataBarLimited", "DataBar"], False), (["DataBar", "Code128"], True)):
            scanner = SimpleNamespace(read_barcodes=lambda gray, return_errors: [symbol(name) for name in found],
                                      BarcodeFormat=SimpleNamespace(LinearCodes=SimpleNamespace(value=1)))
            with self.subTest(found=found), patch.dict("sys.modules", zxingcpp=scanner), \
                    patch("heocr.handwriting_geometry.has_finder_pattern", return_value=False):
                self.assertIs(_contains_code(invented_page()), code)
