"""Invented worksheets and confidence routing. No downloaded models or personal data."""

import contextlib
from importlib.util import find_spec
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image, ImageDraw

import heocr
from heocr.cli import main
from heocr.handwriting_page import HandwritingPageConfig, LineReading, PageReading, _confidence_votes
from tests.test_handwriting_page import FakeReader, FakeSegmenter, PIN, invented_page, png, print_engine


def worksheet(*, compact=False, slope=0.04, rows=7):
    paper = Image.new("L", (1100, 780), 240)
    draw = ImageDraw.Draw(paper)
    end = 600 if compact else 1080
    for i in range(rows):
        y = 120 + i * (37 if compact else 80)
        dy = slope + .002 * i
        draw.line((16, y, end, y + round((end - 16) * dy)), fill=125, width=2)
        for x in range(240, end - 50, 22):
            base = y + round((x - 16) * dy) - 2
            draw.line([(x, base), (x + 5, base - 12), (x + 10, base)], fill=20, width=3)
        if compact:
            draw.rectangle((750, y, 1000, y + 10), fill=0)
    return paper


@unittest.skipUnless(find_spec("scipy"), "optional handwriting extra")
class WorksheetTest(unittest.TestCase):
    def setUp(self):
        from heocr.handwriting_ruled import RuledSegmenter

        self.segmenter = RuledSegmenter()

    def test_tilted_guides_keep_source_coordinates_and_level_the_writing(self):
        for tilt in (-.055, .04):
            image = worksheet(slope=tilt)
            lines = self.segmenter.segment(image)
            self.assertEqual(len(lines), 7)
            self.assertEqual(lines, sorted(lines, key=lambda line: line.bbox[1]))
            self.assertGreater(abs(lines[0].baseline[-1][1] - lines[0].baseline[0][1]), 30)
            for line in lines:
                crop = np.asarray(self.segmenter.crop(image, line))
                ys, xs = np.where(crop < 70)
                self.assertGreater(len(xs), 100)
                self.assertLess(abs(np.median(ys[xs < 500]) - np.median(ys[xs > 750])), 4)

    def test_side_by_side_prompts_stay_out_of_response_crops(self):
        image = worksheet(compact=True, rows=11)
        lines = self.segmenter.segment(image)
        self.assertEqual(len(lines), 11)
        for line in lines:
            self.assertLess(line.bbox[2], 750)
            self.assertLess(self.segmenter.crop(image, line).width, 750)

    def test_declines_noise_blank_and_sparse_pages(self):
        empty = Image.new("L", (1100, 780), 255)
        draw = ImageDraw.Draw(empty)
        for y in range(110, 700, 35):
            draw.line((20, y, 600, y), fill=100, width=2)
        for image in (empty, Image.new("L", (900, 750), 255), invented_page(), worksheet(rows=2),
                      Image.new("L", (50, 800), 255)):
            self.assertEqual(self.segmenter.segment(image), [])

    def test_force_flags_scope_and_partial_coverage(self):
        with patch("heocr.handwriting_page.load_line_reader", return_value=FakeReader(["משפט"] * 7)):
            doc = heocr.extract(png(worksheet()), handwriting=HandwritingPageConfig("ruled"))
        self.assertEqual(heocr.validate(doc.to_dict()), [])
        self.assertEqual(len(doc.blocks), 7)
        self.assertEqual(doc.pages[0].coverage["status"], "partial")
        self.assertIn("handwriting_responses_only", doc.pages[0].flags)
        self.assertIn("handwriting_responses_only", [entry.reason for entry in doc.unread])
        self.assertNotIn("handwriting_segmenter:ruled", doc.components)
        self.assertTrue(all(0 <= b.bbox[0] < b.bbox[2] <= doc.pages[0].width for b in doc.blocks))


@patch("heocr.handwriting_page.can_be_handwriting", new=lambda crop: True)  # the strokes are placeholders
class ConfidentTest(unittest.TestCase):
    def route(self, scores, segmenter=None):
        reader = Mock()
        reader.read.side_effect = [("שורה בכתב יד", s) for s in scores]
        config = HandwritingPageConfig("kraken-own", mode="confident",
                                       segmenter_model="segmenter.safetensors", segmenter_sha256=PIN)
        with (patch("heocr.handwriting_page.load_segmenter", return_value=segmenter or FakeSegmenter()),
              patch("heocr.handwriting_page.load_line_reader", return_value=reader),
              patch("heocr.handwriting_page._gate_score", side_effect=AssertionError("geometry gate")),
              patch("heocr.pdf.reader.engine_for", return_value=print_engine(96)),
              patch("heocr.pdf.reader.number_engine_for", return_value=None)):
            doc = heocr.extract(png(invented_page()), handwriting=config, check_numbers=False)
        self.assertEqual(heocr.validate(doc.to_dict()), [])
        return doc

    def test_vote_bounds_include_failed_skipped_and_empty_lines(self):
        line = FakeSegmenter().lines[0]
        result = PageReading(lines_detected=6, lines_failed=[line], lines_skipped=[line])
        result.lines = [LineReading(line, text, score) for text, score in
                        [("א" * 1000, .91), ("אב", .95), ("", .99), ("שורה ארוכה", .42)]]
        self.assertEqual(_confidence_votes(result), (1, 64, 64 + 4 * 4 + len("שורה ארוכה")))

    def test_fragment_votes_do_not_outweigh_three_long_responses(self):
        seg = FakeSegmenter(FakeSegmenter().lines * 2)
        reader = Mock()
        reader.read.side_effect = [("שורה בכתב יד ארוכה מספיק", .9)] * 3 + [("א", .99)] * 3
        with (patch("heocr.handwriting_page.load_segmenter", return_value=seg),
              patch("heocr.handwriting_page.load_line_reader", return_value=reader),
              patch("heocr.pdf.reader.engine_for", return_value=print_engine(96)),
              patch("heocr.pdf.reader.number_engine_for", return_value=None)):
            config = HandwritingPageConfig("heocr", "confident", "fake.onnx", PIN)
            doc = heocr.extract(png(invented_page()), handwriting=config, check_numbers=False)
        decision = doc.pages[0].signals["hw_page_auto"]
        self.assertTrue(decision["routed"])
        self.assertEqual(decision["total_weight"] - decision["confident_weight"], 12)

    def test_confident_overrides_even_strong_print(self):
        doc = self.route([.91, .99, .87])
        self.assertEqual(doc.text.count("שורה בכתב יד"), 3)
        decision = doc.pages[0].signals["hw_page_auto"]
        self.assertTrue(decision["routed"])
        self.assertFalse(decision["print_weak"])
        self.assertEqual(decision["confident_lines"], 3)

    def test_uncertain_or_no_detections_preserve_print(self):
        for doc in (self.route([.92, .96, .2]), self.route([], FakeSegmenter([]))):
            self.assertEqual(doc.text.strip(), "הטקסט הרגיל")
            self.assertFalse(doc.pages[0].signals["hw_page_auto"]["routed"])

    def test_ruled_needs_no_weights_and_blla_stays_probe_only(self):
        with self.assertRaises(ValueError):
            HandwritingPageConfig("ruled", segmenter_model="weights")
        with (patch("heocr.handwriting_page.load_segmenter") as load,
              patch("heocr.pdf.reader.engine_for", return_value=print_engine(96)),
              patch("heocr.pdf.reader.number_engine_for", return_value=None)):
            doc = heocr.extract(png(invented_page()), handwriting=HandwritingPageConfig("kraken-blla", "confident"),
                                check_numbers=False)
        self.assertIn("hw_page_auto_needs_own_segmenter", doc.flags)
        load.assert_not_called()

    def test_cli_accepts_new_options(self):
        with (TemporaryDirectory() as folder, contextlib.redirect_stdout(StringIO()),
              patch("heocr.handwriting_page.load_segmenter", return_value=FakeSegmenter()) as load,
              patch("heocr.handwriting_page.load_line_reader", return_value=FakeReader()),
              patch("heocr.pdf.reader.engine_for", return_value=print_engine(96)),
              patch("heocr.pdf.reader.number_engine_for", return_value=None)):
            path = Path(folder) / "invented.png"
            path.write_bytes(png(invented_page()))
            main([str(path), "-f", "json", "--hw-page-path", "ruled", "--hw-page-mode", "confident"])
            self.assertEqual(load.call_args.args[0], HandwritingPageConfig("ruled", "confident"))
