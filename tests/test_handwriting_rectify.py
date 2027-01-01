"""Offline geometry and routing checks using invented ink and a fixed page mesh."""

import contextlib
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import heocr
from heocr.cli import main
from heocr.handwriting_page import HandwritingPageConfig, HandwritingPageReader
from tests.test_flat_sheet import flattener
from tests.test_handwriting_page import FakeReader, FakeSegmenter, invented_page, patched, png, print_engine


class RectifyTest(unittest.TestCase):
    def setUp(self):
        self.image = invented_page()
        self.doc = SimpleNamespace(_deadline=None)
        self.backend = flattener(self.image.size, lambda u, v: (.1 + .8 * u, .1 + .65 * v + .22 * u**2))
        self.config = HandwritingPageConfig("ruled", rectify=True)
        self.lookup = self.enterContext(patch("heocr.ocr.flatsheet.flattener_for", return_value=self.backend))

    def test_off_by_default(self):
        config = HandwritingPageConfig("ruled")
        reader = HandwritingPageReader(config, FakeSegmenter(), FakeReader())
        self.assertEqual(reader.read(self.doc, self.image)[0], "hw_page_lines")
        self.lookup.assert_not_called()
        self.assertNotIn("rectify", config.provenance())
        self.assertIsNone(reader.rectification)

    def test_detect_on_flat_return_source_boxes(self):
        segmenter = FakeSegmenter()
        segmenter.segment = Mock(wraps=segmenter.segment)
        reader = HandwritingPageReader(self.config, segmenter, FakeReader())
        status, lines = reader.read(self.doc, self.image)
        self.assertEqual(status, "hw_page_lines")
        flat = self.backend.flat(self.image)
        self.assertNotEqual(flat.image.size, self.image.size)
        self.assertEqual(segmenter.segment.call_args.args[0].size, flat.image.size)
        self.assertEqual(reader.rectification, "applied")
        self.assertEqual(len(lines), 3)
        for line, source in zip(lines, segmenter.lines, strict=True):
            x0, y0, x1, y1 = source.bbox
            self.assertEqual(line.bbox, flat.box_back([x0, y0, x1 + 1, y1 + 1]))

    def test_original_retained_when_not_needed_unavailable_or_failed(self):
        reader = HandwritingPageReader(self.config, FakeSegmenter(), FakeReader(["אבג"] * 9))
        for model, signal in [(None, "unavailable"), (flattener(self.image.size, lambda u, v: (u, v)), "flat_enough"),
                              (Mock(), "fallback")]:
            if isinstance(model, Mock):
                model.flat.side_effect = RuntimeError("/private/file")
            self.lookup.return_value = model
            status, out = reader.read(self.doc, self.image)
            self.assertEqual((status, reader.rectification), ("hw_page_lines", signal))
            self.assertEqual(out[0].bbox, [50, 34, 371, 59])

    def test_zero_detections_or_bad_mapping_retry_entire_page(self):
        for box in (None, [9, 2, float("nan"), 5], [-99, 1, -2, 50]):
            segmenter = FakeSegmenter()
            sheet = self.backend.flat(self.image)
            self.lookup.return_value = Mock()
            self.lookup.return_value.flat.return_value = sheet
            sheet.box_back = Mock(side_effect=[[1, 1, 21, 21], box])
            segmenter.segment = Mock(side_effect=[segmenter.lines if box else [], segmenter.lines])
            reader = HandwritingPageReader(self.config, segmenter, FakeReader(["טקסט"] * 6))
            status, lines = reader.read(self.doc, self.image)
            self.assertEqual((status, reader.rectification), ("hw_page_lines", "fallback"))
            self.assertEqual(len(lines), 3)
            self.assertEqual(segmenter.segment.call_count, 2)
            self.assertEqual(lines[0].bbox, [50, 34, 371, 59])

    def test_no_oversize_transform_or_read_after_timeout(self):
        with patch.object(self.image, "transform", side_effect=AssertionError("allocated")):
            with self.assertRaisesRegex(ValueError, "pixel limit"):
                self.backend.flat(self.image, max_pixels=self.image.width * self.image.height)
        segmenter = Mock()
        reader = HandwritingPageReader(self.config, segmenter, FakeReader())

        def timeout(*args, **kwargs):
            self.doc._deadline = 0
            return None

        self.lookup.return_value = Mock()
        self.lookup.return_value.flat.side_effect = timeout
        self.assertEqual(reader.read(self.doc, self.image), ("hw_page_time_limit", []))
        segmenter.segment.assert_not_called()

    @patch("heocr.handwriting_page.can_be_handwriting", new=lambda crop: True)  # the strokes are placeholders
    def test_extract_records_choice_including_when_print_stays(self):
        for mode, score in (("force", .98), ("confident", .98), ("confident", .2)):
            reader = Mock()
            reader.read.return_value = ("קריאה בכתב יד", score)
            seg, line = patched(reader=reader)
            with (seg, line, patch("heocr.pdf.reader.engine_for", return_value=print_engine(96)),
                  patch("heocr.pdf.reader.number_engine_for", return_value=None)):
                doc = heocr.extract(png(self.image), handwriting=HandwritingPageConfig("ruled", mode, rectify=True),
                                    check_numbers=False)
            self.assertEqual(heocr.validate(doc.to_dict()), [])
            self.assertTrue(doc.options["handwriting"]["rectify"])
            page = doc.pages[0]
            self.assertEqual(page.signals["hw_page_rectification"], "applied")
            if mode == "confident":
                self.assertEqual(page.signals["hw_page_auto"]["routed"], score > .85)
            if score > .85:
                self.assertIn("handwriting_responses_only", [u.reason for u in doc.unread])
                self.assertTrue(all(0 <= b.bbox[0] < b.bbox[2] <= page.width and
                                    0 <= b.bbox[1] < b.bbox[3] <= page.height for b in doc.blocks))

    def test_cli_opt_in_requires_a_page_path(self):
        with TemporaryDirectory() as folder, contextlib.redirect_stdout(StringIO()), contextlib.redirect_stderr(StringIO()):
            path = Path(folder) / "invented.png"
            path.write_bytes(png(self.image))
            seg, line = patched()
            with seg as load, line:
                main([str(path), "-f", "json", "--hw-page-path", "ruled", "--hw-page-rectify"])
                self.assertEqual(load.call_args.args[0], self.config)
            self.assertEqual(main([str(path), "--hw-page-rectify"]), 1)
