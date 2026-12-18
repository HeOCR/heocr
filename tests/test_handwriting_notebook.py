"""Notebook geometry and the normal PDF/image entry points, offline."""

from contextlib import redirect_stderr
from dataclasses import replace
from hashlib import sha256
from io import BytesIO, StringIO
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import heocr
from heocr.handwriting_notebook import NotebookSegmenter, notebook_lines
from tests.synth.notebook import faint_notebook, layered_notebook, notebook, partial_guides
from tests.test_handwriting_page import png, tiff


class NotebookTest(unittest.TestCase):
    def test_project_along_rules_and_skip_blanks(self):
        for slope in (.04, -.035):
            image = notebook(slope=slope, skip=(2, 7))
            lines = notebook_lines(image)
            self.assertEqual(len(lines), 18)
            self.assertGreater(lines[1].bbox[1] - lines[0].bbox[1], 120)
            self.assertGreater(lines[0].bbox[2] - lines[0].bbox[0], 850)
            crop = NotebookSegmenter.crop(image.convert("L"), lines[0])
            self.assertLess(crop.height, 55)
            self.assertLess(crop.getextrema()[0], 100)

    def test_faint_short_rules_and_crossing_ink(self):
        for phone in (False, True):
            with self.subTest(phone=phone):
                stats = {}
                lines = notebook_lines(faint_notebook(phone=phone), stats)
                self.assertEqual(len(lines), 20)
                self.assertGreater(stats["shifted"], 0)
                self.assertTrue(all(a.bbox[1] < b.bbox[1] for a, b in zip(lines, lines[1:])))
                if not phone:
                    # The third row descends below the guide. It belongs
                    # in this crop, not the start of the following one.
                    self.assertGreater(lines[2].bbox[3], 80 + 3 * 66 + 8)
                    self.assertEqual(stats["margin"], 1)
                self.assertEqual(notebook_lines(faint_notebook(phone=phone, divider=True)), [])
                self.assertEqual(notebook_lines(faint_notebook(phone=phone, printed=True)), [])

    def test_bridge_only_isolated_missing_guides(self):
        stats = {}
        self.assertEqual(len(notebook_lines(faint_notebook(missing=(4, 13)), stats)), 20)
        self.assertEqual(stats["interpolated"], 2)
        for missing in ((6, 7), (6, 8), (2, 6, 10, 14)):
            with self.subTest(missing=missing):
                self.assertEqual(notebook_lines(faint_notebook(missing=missing)), [])

    def test_layered_scan_with_partial_guides_precedes_table_inference(self):
        from heocr.ocr.tesseract import OcrLine, OcrWord
        from heocr.pdf.ocrrows import table_rows

        # The 17 aligned body rows of the phone fixture, supplied as
        # column-major print OCR words, really do produce a false grid.
        words = []
        for x in reversed(range(90, 1000, 120)):
            for i in range(2, 19):
                y = 150 + 70 * i
                box = [v * 2004 / 1100 for v in (x, y - 32, x + 65, y)]
                word = OcrWord("דוגמה", box, 90)
                words.append(OcrLine(word.text, box, [90], (str(x), "1"), [word]))
        grid, = table_rows(words, 300 / 72, rtl=True)
        self.assertEqual((len(grid.rows), len(grid.rows[0])), (17, 8))

        pdf = layered_notebook()
        for nc in (False, True):
            reader = Mock()
            reader.read.return_value = ("כתב יד על שורה", .98)
            bundle = reader, "test-nc", {"backbone.fp16.onnx": "sha256:" + "a" * 64}
            with (self.subTest(nc=nc), patch.dict(os.environ, HEOCR_NOTEBOOK_DIAGNOSTICS="1"),
                  patch("heocr.handwriting_page._gate_score", side_effect=ImportError("optional extra")),
                  patch("heocr.handwriting_page.load_line_reader", return_value=reader),
                  patch("heocr.ocr.handwriting_nc.load", return_value=bundle),
                  patch("heocr.pdf.reader._ocr_page_print", side_effect=AssertionError("table route")),
                  redirect_stderr(StringIO()) as err):
                doc = heocr.extract(pdf, handwriting_nc=nc or None)
                self.assertFalse(heocr.validate(doc.to_dict()))
                self.assertEqual([p.page_class for p in doc.pages], ["T4", "T4"])
                self.assertTrue(all("text_layer_ignored" in p.flags for p in doc.pages))
                self.assertEqual([b.page for b in doc.blocks], [0] * 20 + [1] * 20)
                stats = [json.loads(s.removeprefix("HEOCR_NOTEBOOK ")) for s in err.getvalue().splitlines()]
                self.assertEqual([(s["anchors"], s["guides"]) for s in stats], [(12, 10), (9, 6)])
                self.assertAlmostEqual(stats[0]["span"], .426, delta=.005)
                self.assertEqual([(s["horizontal_rules"], s["vertical_rules"]) for s in stats], [(2, 0), (1, 0)])
                for s in stats:
                    self.assertEqual((s["image_only"], s["geometry"], s["scan_layer"]), (0, -1, 1))
                    self.assertEqual((s["tried"], s["projection"], s["notebook"], s["nc"]), (1, 1, 1, int(nc)))
                    self.assertEqual((s["ink_rows"], s["read"], s["tables"]), (20, 20, 0))

    def test_faint_flatbed_after_phone_with_ten_confident_lines(self):
        # Page two has 140 confident characters and 101 less certain ones.
        # All 18 rows are present, but the ordinary 70% support rule fails.
        pdf = layered_notebook(faint=True)
        for diagnostics in ("0", "1"):
            reader = Mock()
            reader.read.side_effect = ([("א" * 14, .94)] * 30 + [("ב" * 13, .78)] * 5 + [("ג" * 12, .71)] * 3)
            with (self.subTest(diagnostics=diagnostics), patch.dict(os.environ, HEOCR_NOTEBOOK_DIAGNOSTICS=diagnostics),
                  patch("heocr.handwriting_page.load_line_reader", return_value=reader),
                  patch("heocr.pdf.reader._ocr_page_print", side_effect=AssertionError("print fallback")),
                  redirect_stderr(StringIO()) as err):
                doc = heocr.extract(pdf)
                self.assertEqual([b.page for b in doc.blocks], [0] * 20 + [1] * 18)
                page = doc.pages[1]
                self.assertIn("handwriting_notebook", page.flags)
                self.assertEqual(page.signals["hw_page_auto"]["confident_lines"], 10)
                self.assertEqual(page.signals["handwriting_page"]["lines_unread"], 0)
                if diagnostics == "1":
                    stats = json.loads(err.getvalue().splitlines()[1].removeprefix("HEOCR_NOTEBOOK "))
                    self.assertEqual((stats["guides"], stats["ink_rows"], stats["read"]), (6, 18, 18))
                    self.assertEqual((stats["support"], stats["support_min"], stats["routed"]), (.5809, .55, 1))

    def test_smaller_majority_requires_complete_strong_projection(self):
        from heocr.handwriting_page import _notebook_support_percent

        good = dict(projection=1, blue_share=.98, agreement=1., score=1., ink_rows=18)
        self.assertEqual(_notebook_support_percent(good, 10, 18), 55)
        for key, value in (("projection", 0), ("blue_share", .6), ("agreement", .7),
                           ("score", .7), ("ink_rows", 19)):
            with self.subTest(key=key):
                self.assertEqual(_notebook_support_percent({**good, key: value}, 10, 18), 70)
        self.assertEqual(_notebook_support_percent(good, 9, 18), 70)
        self.assertEqual(_notebook_support_percent({**good, "ink_rows": 20}, 10, 20), 70)
        self.assertEqual(_notebook_support_percent({"projection": 0}, 12, 18), 60)

    def test_checkout_can_read_pinned_weights_from_shadowed_wheel(self):
        from heocr import models
        from heocr.handwriting_page import load_line_reader

        data = b"synthetic reader"
        pin = replace(models.HANDWRITING_READER, sha256=sha256(data).hexdigest(), size=len(data))
        with TemporaryDirectory() as tmp:
            wheel = Path(tmp) / "site-packages"
            path = wheel / "heocr" / "models_data" / (pin.name + pin.suffix)
            path.parent.mkdir(parents=True)
            dist = Mock()
            dist.locate_file.side_effect = wheel.joinpath
            with (patch.object(models, "HANDWRITING_READER", pin),
                  patch.object(models, "cache_dir", return_value=Path(tmp) / "empty"),
                  patch.object(models, "bundled_dir", return_value=Path(tmp) / "checkout"),
                  patch("importlib.metadata.distributions", return_value=[dist]),
                  patch("heocr.ocr.handwriting_reader.HandwritingLineReader") as init):
                with self.assertRaises(models.ModelError):
                    load_line_reader()
                path.write_bytes(b"wrong version")
                with self.assertRaises(models.ModelError):
                    load_line_reader()
                init.assert_not_called()
                path.write_bytes(data)
                load_line_reader()
                self.assertEqual(init.call_args.args[0], path)
                self.assertEqual(init.call_args.kwargs["model_sha256"], pin.sha256)

    def test_missing_reader_keeps_print_and_reports_numeric_failure_once_per_page(self):
        from heocr import models
        from heocr.contract import Page

        def capture(doc, index, page, w, h, kind, signals, text, flags, *args, **kwargs):
            doc.pages.append(Page(index, w, h, kind, "ocr", signals, {"status": "ocr"}, flags))

        with (patch.dict(os.environ, HEOCR_NOTEBOOK_DIAGNOSTICS="1"),
              patch("heocr.handwriting_page._contains_code", return_value=False),
              patch("heocr.handwriting_page.load_line_reader", side_effect=models.ModelError("secret")) as load,
              patch("heocr.pdf.reader._ocr_page_print", side_effect=capture) as fallback,
              redirect_stderr(StringIO()) as err):
            doc = heocr.extract(layered_notebook())
        load.assert_called_once()
        self.assertEqual(fallback.call_count, 2)
        self.assertEqual(doc.flags.count("handwriting_reader_unavailable"), 1)
        evidence = [json.loads(s.removeprefix("HEOCR_NOTEBOOK ")) for s in err.getvalue().splitlines()]
        self.assertEqual([(s["model_loaded"], s["load_error"]) for s in evidence], [(0, 1), (0, 1)])
        self.assertNotIn("secret", err.getvalue() + doc.to_json())

    def test_partial_guides_protect_print_and_codes(self):
        for phone in (False, True):
            self.assertFalse(notebook_lines(partial_guides(phone=phone, level=True)))
        self.assertFalse(notebook_lines(partial_guides(phone=False).convert("L")))
        pdf = layered_notebook()
        for nc in (False, True):
            with (self.subTest(nc=nc), patch("heocr.handwriting_page._contains_code", return_value=True) as veto,
                  patch("heocr.pdf.reader._ocr_page_print", side_effect=AssertionError("print retained")),
                  self.assertRaisesRegex(AssertionError, "print retained")):
                heocr.extract(pdf, handwriting_nc=nc or None)
            veto.assert_called_once()

    def test_keep_grids_printed_rows_and_empty_paper_out(self):
        for opts in (dict(vertical=True), dict(vertical=True, slope=.04), dict(printed=True),
                     dict(printed=True, slope=-.035), dict(blank=True)):
            with self.subTest(**opts):
                self.assertEqual(len(notebook_lines(notebook(**opts))), 0)

    def test_pdf_uses_selected_reader_before_table_recovery(self):
        pdf = BytesIO()
        notebook().save(pdf, format="PDF", resolution=300)
        for nc in (False, True):
            reader = Mock()
            reader.read.side_effect = [(f"שורה בכתב יד {i}", .95) for i in range(20)]
            bundle = reader, "test-nc", {"backbone.fp16.onnx": "sha256:" + "a" * 64}
            with (patch("heocr.handwriting_page._contains_code", return_value=False),
                  patch("heocr.handwriting_page.load_line_reader", return_value=reader) as ordinary,
                  patch("heocr.ocr.handwriting_nc.load", return_value=bundle) as opt_in,
                  patch("heocr.pdf.reader._ocr_page_print", side_effect=AssertionError("table route"))):
                doc = heocr.extract(pdf.getvalue(), handwriting_nc=nc or None)
            self.assertFalse(heocr.validate(doc.to_dict()))
            self.assertEqual(opt_in.called, nc)
            self.assertEqual(ordinary.called, not nc)
            self.assertEqual("handwriting_reader_licence" in doc.components, nc)
            self.assertEqual([b.text for b in doc.blocks], [f"שורה בכתב יד {i}" for i in range(20)])
            self.assertEqual(doc.pages[0].signals["handwriting_page"]["lines_read"], 20)
            self.assertIn("handwriting_notebook", doc.pages[0].flags)
            self.assertNotIn("handwriting_responses_only", doc.pages[0].flags)
            self.assertTrue(all(b.kind == "text" and b.direction == "rtl" for b in doc.blocks))

    def test_opt_in_diagnostic_is_numeric_even_with_private_text(self):
        reader = Mock()
        reader.read.return_value = ("מילים פרטיות", .98)
        image = png(notebook())
        for enabled in ("0", "1"):
            with (patch.dict(os.environ, HEOCR_NOTEBOOK_DIAGNOSTICS=enabled),
                  patch("heocr.handwriting_page._contains_code", return_value=False),
                  patch("heocr.handwriting_page.load_line_reader", return_value=reader),
                  redirect_stderr(StringIO()) as err):
                doc = heocr.extract(image)
            self.assertIn("פרטיות", doc.text)
            if enabled == "0":
                self.assertEqual(err.getvalue(), "")
                continue
            stats = json.loads(err.getvalue().removeprefix("HEOCR_NOTEBOOK "))
            self.assertTrue(all(type(v) in (int, float) for v in stats.values()))
            self.assertEqual((stats["page"], stats["read"], stats["tables"]), (1, 20, 0))
            self.assertGreaterEqual(stats["score"], stats["score_min"])
            self.assertNotIn("diagnostic", doc.to_json())

    def test_guides_are_per_page_and_failed_lines_are_counted(self):
        data = tiff(notebook(), notebook(slope=.035, skip=(2, 7)))
        reader = Mock()
        reader.read.side_effect = [("שורה בכתב יד", .98)] * 37 + [ValueError("private")]
        with (patch("heocr.handwriting_page._contains_code", return_value=False),
              patch("heocr.handwriting_page.load_line_reader", return_value=reader) as load,
              patch("heocr.pdf.reader._ocr_page_print", side_effect=AssertionError("print route"))):
            doc = heocr.extract(data)
        load.assert_called_once()
        self.assertEqual([p.signals["handwriting_page"]["lines_detected"] for p in doc.pages], [20, 18])
        self.assertEqual([p.signals["handwriting_page"]["lines_read"] for p in doc.pages], [20, 17])
        self.assertIn("handwriting_lines_unread", doc.pages[1].flags)
        self.assertNotIn("private", str(doc.to_dict()))
        self.assertFalse(heocr.validate(doc.to_dict()))

    def test_code_opt_out_and_uncertain_read_keep_print(self):
        class PrintChosen(Exception):
            pass

        image = png(notebook())
        for code, auto, nc in [(True, True, True), (True, True, False), (False, False, False), (False, True, False)]:
            reader = Mock()
            reader.read.return_value = ("מעט מאד", .2)
            with (patch("heocr.handwriting_page._contains_code", return_value=code),
                  patch("heocr.handwriting_page.load_line_reader", return_value=reader),
                  patch("heocr.ocr.handwriting_nc.load") as nc_load,
                  patch("heocr.pdf.reader._ocr_page_print", side_effect=PrintChosen),
                  self.assertRaises(PrintChosen)):
                heocr.extract(image, handwriting_auto_page=auto, handwriting_nc=nc or None)
            nc_load.assert_not_called()
            self.assertEqual(reader.read.called, auto and not code)
