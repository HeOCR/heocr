import unittest
from unittest.mock import patch

from heocr.handwriting_page import HandwritingPageConfig, load_segmenter
from heocr.handwriting_seg_onnx import HEIGHT, OnnxBllaSegmenter, _wide_ruled_photo
from tests.synth.ruled_photo import sheet


class RuledPhotoScale(unittest.TestCase):
    def test_switch_is_opt_in(self):
        from heocr.cli import _parser

        parser = _parser()
        self.assertFalse(parser.parse_args([]).hw_page_ruled_photo)
        self.assertTrue(parser.parse_args(["--hw-page-ruled-photo"]).hw_page_ruled_photo)

    def test_wide_guides_need_uneven_paper_and_repetition(self):
        self.assertTrue(_wide_ruled_photo(sheet()))
        for option in ({"shade": False}, {"ruled": False}, {"pitch": 24}, {"pitch": 340}):
            with self.subTest(option=option):
                self.assertFalse(_wide_ruled_photo(sheet(**option)))

    def test_option_is_specific_to_our_local_onnx_path(self):
        for kind in ("ruled", "kraken-blla"):
            with self.assertRaisesRegex(ValueError, "ruled photo"):
                HandwritingPageConfig(kind, ruled_photo=True)
        with self.assertRaisesRegex(ValueError, "ruled photo"):
            HandwritingPageConfig("kraken-own", segmenter_model="local.safetensors",
                                  segmenter_sha256="a" * 64, ruled_photo=True)
        for enabled in (False, True):
            config = HandwritingPageConfig("kraken-own", segmenter_model="local.onnx",
                                           segmenter_sha256="a" * 64, ruled_photo=enabled)
            self.assertEqual(config.provenance().get("ruled_photo", False), enabled)
            with patch("heocr.handwriting_seg_onnx.OnnxBllaSegmenter") as ctor:
                load_segmenter(config)
                self.assertEqual(ctor.call_args.kwargs, {"ruled_photo": True} if enabled else {})

    def test_only_network_input_changes_and_scale_does_not_leak(self):
        import numpy as np

        detector = object.__new__(OnnxBllaSegmenter)
        detector.height = HEIGHT
        calls = []

        def maps(view, target=HEIGHT):
            calls.append(target)
            h = 100 if target == HEIGHT else 50
            return np.zeros((4, h, 80)), np.zeros((h, 80))

        detector._maps = maps
        photo = sheet()
        # Stand in for a network that returns a baseline halfway across its view.
        def baseline(heat, **kwargs):
            y = heat.shape[1] // 2
            return [[(8, y), (72, y)]]

        def polygon(line, *args):
            y = line[0][1]
            return [(8, .8*y), (72, .8*y), (72, 1.08*y), (8, 1.08*y)]

        with patch("heocr.handwriting_blla.vectorize_lines", side_effect=baseline), \
             patch("heocr.handwriting_blla.vectorize_regions", return_value=[]), \
             patch("heocr.handwriting_blla.line_polygon", side_effect=polygon):
            detector.ruled_photo = False
            normal = detector.segment(photo)
            detector.ruled_photo = True
            smaller = detector.segment(photo)
            detector.segment(sheet(shade=False))
        self.assertEqual(calls, [HEIGHT, HEIGHT // 2, HEIGHT])
        self.assertEqual(smaller, normal)
        self.assertEqual(smaller[0].baseline, ((110, 725), (990, 725)))
