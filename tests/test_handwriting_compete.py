"""Competing page readings on invented strokes and scores. No OCR weights."""
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

import heocr
from heocr.handwriting_compete import Evidence, choose, handwriting_share, layout, quality, _guided
from heocr.handwriting_page import HandwritingPageConfig
from tests.test_handwriting_page import FakeSegmenter, PIN, box_line, invented_page, png, print_engine


class CompetingTest(unittest.TestCase):
    def run_page(self, *, code=False, print_score=40, geometry=.2, conf=.97, flatten=False, failure=False, automatic=False):
        cfg = HandwritingPageConfig("ruled", mode="competing", rectify=flatten)
        seg = FakeSegmenter([box_line(45, y, 375, y + 25) for y in (15, 55, 95, 135, 175)])
        image = invented_page()

        def read(crop, *, observe_ctc):
            observe_ctc(np.log([[.99, .01], [.01, .99]]))
            if failure:
                raise ValueError("private")
            return "מילים בכתב יד", conf

        sheet = SimpleNamespace(image=image, box_back=lambda b: b)
        with (patch("heocr.handwriting_page._gate_score", return_value=(geometry, 1.7)) as score,
              patch("heocr.api.manuscript_config", return_value=None),  # these tests are about the ruled route alone
              patch("heocr.handwriting_page._contains_code", side_effect=[code]),
              patch("heocr.handwriting_page.load_segmenter", return_value=seg) as load,
              patch("heocr.handwriting_page.load_line_reader", return_value=SimpleNamespace(read=read)),
              patch("heocr.ocr.flatsheet.flattener_for", return_value=Mock(flat=Mock(return_value=sheet))),
              patch("heocr.pdf.reader.engine_for", return_value=print_engine(print_score)),
              patch("heocr.pdf.reader.number_engine_for", return_value=None)):
            options = {} if automatic else {"handwriting": cfg}
            doc = heocr.extract(png(image), check_numbers=False, **options)
        score.assert_not_called()  # Ruled evidence works without the manuscript geometry extra.
        self.assertEqual(heocr.validate(doc.to_dict()), [])
        self.assertNotIn("private", str(doc.to_dict()))
        return doc, doc.pages[0].signals["hw_page_auto"], load

    def test_default_uses_bundled_ruled_competition(self):
        doc, signal, _ = self.run_page(automatic=True)
        self.assertTrue(signal["routed"])
        config = doc.options["handwriting"]
        self.assertEqual((config["mode"], config["segmenter"], config["rectify"]),
                         ("competing", "ruled", True))
        self.assertEqual(config, HandwritingPageConfig("ruled", mode="competing", rectify=True).provenance())
        self.assertIn("handwriting_responses_only", [x.reason for x in doc.unread])
        for kwargs in ({"code": True}, {"print_score": 92}, {"code": ImportError("private")}):
            doc, decision, load = self.run_page(automatic=True, **kwargs)
            self.assertFalse(decision["routed"])
            load.assert_not_called()

    def test_cli_and_python_opt_out(self):
        from heocr.cli import _parser
        self.assertTrue(_parser().parse_args(["scan.png"]).hw_auto_page)
        self.assertFalse(_parser().parse_args(["scan.png", "--no-hw-auto-page"]).hw_auto_page)
        with (patch("heocr.pdf.reader.engine_for", return_value=print_engine(40, 40, 40, 40)),
              patch("heocr.pdf.reader.number_engine_for", return_value=None),
              patch("heocr.handwriting_page.gate") as gate):
            for opts in ({"handwriting_auto_page": False}, {"handwriting_lines": False},
                         {"ocr_lang": "eng"}, {"ocr_model": "heocr-tess-modern-v1.0"}):
                doc = heocr.extract(png(invented_page()), check_numbers=False, **opts)
                self.assertNotIn("handwriting", doc.options)
            gate.assert_not_called()

    def test_print_and_codes_protected_before_loading(self):
        for kwargs, reason in [({"code": True}, "code"), ({"code": ImportError("private")}, "code_check_unavailable"),
                               ({"print_score": 92}, "print")]:
            with self.subTest(reason=reason):
                doc, signal, loader = self.run_page(**kwargs)
                self.assertFalse(signal["routed"])
                self.assertEqual(signal["veto"], reason)
                self.assertEqual(doc.text.strip(), "הטקסט הרגיל")
                loader.assert_not_called()

    def test_guides_can_rescue_low_geometry_without_claiming_the_prompts(self):
        doc, signal, _ = self.run_page()
        self.assertTrue(signal["routed"], signal)
        self.assertEqual(signal["hypothesis"], "forced")
        self.assertEqual(doc.text.count("מילים בכתב יד"), 5)
        self.assertIn("handwriting_responses_only", [x.reason for x in doc.unread])

    def test_low_confidence_or_failed_reader_preserves_print(self):
        for kwargs in ({"conf": .2}, {"failure": True}):
            doc, signal, _ = self.run_page(**kwargs)
            self.assertFalse(signal["routed"])
            self.assertEqual(doc.text.strip(), "הטקסט הרגיל")

    def test_rectified_tie_keeps_original(self):
        _, signal, _ = self.run_page(flatten=True)
        self.assertEqual(set(signal["scores"]), {"default", "forced", "rectified"})
        self.assertEqual(signal["hypothesis"], "forced")

    def test_print_without_line_geometry(self):
        from heocr.handwriting_compete import compete

        block = SimpleNamespace(kind="text", cells=None, text="כותרת", lines=None)
        decision = dict(gate=.4, print_confidence=41)
        reader = SimpleNamespace(config=SimpleNamespace(segmenter="ruled"))
        with patch("heocr.handwriting_compete.hypotheses", return_value=[]):
            result = compete(SimpleNamespace(_deadline=None), invented_page(), reader,
                             SimpleNamespace(width=420, height=220, flags=[]), [block], decision)
        self.assertIsNone(result)
        self.assertEqual(decision["hypothesis"], "default")

    def test_a_turned_page_scores_print_as_the_same_page_upright(self):
        """The hypotheses see the page turned the way print read it, while print's boxes are those of the page as stored."""
        from heocr.handwriting_compete import compete
        from heocr.ocr.orientation import box_before_turn, turned

        upright, upright_boxes = invented_page(), [[45, y, 375, y + 25] for y in (15, 55, 95)]
        reader = SimpleNamespace(config=SimpleNamespace(segmenter="ruled"))
        scores = {}
        for degrees in (0, 90, 180, 270):
            stored = turned(upright, 360 - degrees) if degrees else upright
            boxes = [box_before_turn(b, degrees, stored.size) if degrees else b for b in upright_boxes]
            block = SimpleNamespace(kind="text", cells=None, text="כותרת", lines=[SimpleNamespace(bbox=b) for b in boxes])
            page = SimpleNamespace(width=stored.width, height=stored.height, flags=["ocr_page_turned"] if degrees else [])
            decision = dict(gate=.4, print_confidence=41)
            with patch("heocr.handwriting_compete.hypotheses", return_value=[]):
                compete(SimpleNamespace(_deadline=None), upright, reader, page, [block], decision, degrees)
            scores[degrees] = decision["scores"]["default"]
        self.assertGreater(scores[0], .35)  # with no ink in the boxes it is .30
        self.assertEqual(set(scores.values()), {scores[0]}, scores)

    def test_what_still_keeps_a_turned_page_print(self):
        from heocr.handwriting_compete import print_confidence, print_stands

        def stands(confidence, ocr=None, turned=90, **block):
            blocks = [SimpleNamespace(**{"kind": "text", "cells": None, "text": "כותרת", "ocr": ocr, **block})]
            page = SimpleNamespace(flags=["ocr_page_turned"])
            return print_stands(page, blocks, print_confidence(blocks, confidence, turned), turned)

        self.assertFalse(stands(41))
        self.assertTrue(stands(41, turned=0))  # judged as stored: on its side
        self.assertTrue(stands(78))
        self.assertTrue(stands(41, kind="table"))
        self.assertTrue(stands(None))  # nothing says how sure print is
        self.assertFalse(stands(None, {"layout_confidence": 41.0}))  # lines the print line reader read
        self.assertTrue(stands(None, {"layout_confidence": 90.0}))
        self.assertTrue(stands(None, {"layout_confidence": 41.0}, turned=0))

    def test_entropy_and_box_penalties(self):
        e = Evidence(None)
        e.observe(np.log([[.5, .5]]))
        self.assertAlmostEqual(e.entropy[0], 1.)
        ink = np.zeros((100, 100), bool)
        ink[10:22, 20:80] = True
        a = layout(ink, [[20, 10, 80, 22]], (100, 100))
        b = layout(ink, [[20, 10, 80, 22], [0, 9, 99, 22]], (100, 100))
        self.assertEqual(a["coverage"], 1)
        self.assertEqual(b["overlap"], 1)
        self.assertGreater(b["clipping"], a["clipping"])
        self.assertGreater(quality(dict(a, confidence=.95, entropy=0)), quality(dict(b, confidence=.95, entropy=1)))

    def test_manuscript_and_completion_guards(self):
        good = dict(complete=True, coverage=.75, height=1., count=8, ruled=False, support=.95, score=.72)
        base = {"score": .5}
        self.assertEqual(choose(base, {"forced": good}, 1.9), "default")
        self.assertEqual(choose(base, {"forced": dict(good, complete=False)}, 2.), "default")
        self.assertEqual(choose(base, {"forced": good, "rectified": dict(good, score=.75)}, 2.), "rectified")
        self.assertEqual(choose(base, {"forced": dict(good, support=float("nan"))}, 2.), "default")

    def test_router_names_ruled_handwriting_the_reader_is_unsure_of(self):
        base = {"score": .55}
        weak = dict(complete=True, coverage=.5, height=1., count=3, ruled=True, support=.1, score=.66,
                    confidence=.7, guides=1., router_share=.7, router_crops=30)
        self.assertEqual(choose(base, {"forced": weak}, None), "forced")
        for change in (dict(router_share=.4), dict(router_crops=9), dict(guides=.6), dict(score=.56),
                       dict(complete=False), dict(coverage=.05), dict(ruled=False)):
            self.assertEqual(choose(base, {"forced": dict(weak, **change)}, 2.), "default", change)

    def test_handwriting_share_counts_router_crops(self):
        lines = [SimpleNamespace(bbox=[0, y, 200, y + 30]) for y in (0, 40, 80, 120)]
        lines += [SimpleNamespace(bbox=None), SimpleNamespace(bbox=[0, 0, 4, 30])]
        answers = iter([(.95, 0.), (.99, .9), (.2, 0.), (.91, 0.)])
        with patch("heocr.ocr.line_router.scores", side_effect=lambda crop: next(answers)):
            self.assertEqual(handwriting_share(invented_page(), lines), (.75, 4))
        with patch("heocr.ocr.line_router.scores", return_value=None):
            self.assertEqual(handwriting_share(invented_page(), lines), (0., 0))

    def test_skewed_guides_need_both_spacing_and_reader_support(self):
        base = {"score": .45}
        good = dict(complete=True, coverage=.6, height=.4, count=8, ruled=True, support=.94,
                    score=.68, confidence=.92, guides=.83)
        self.assertEqual(choose(base, {"rectified": good}, .5), "rectified")
        for change in (dict(confidence=.82), dict(guides=.7), dict(support=.8), dict(ruled=False)):
            self.assertEqual(choose(base, {"rectified": dict(good, **change)}, 2.), "default")

    def test_document_local_guide_reader(self):
        doc = SimpleNamespace(_ocr_engines={})
        reader = SimpleNamespace(config=HandwritingPageConfig("heocr", "competing", "local.onnx", PIN))
        guided = _guided(doc, reader)
        self.assertIs(_guided(doc, reader), guided)
        self.assertIsNone(guided.config.segmenter_model)
        self.assertIsNone(guided.config.segmenter_sha256)
        self.assertEqual(guided.config.segmenter, "ruled")
        self.assertEqual(reader.config.segmenter, "heocr")

    def test_provenance(self):
        config = HandwritingPageConfig("heocr", "competing", "local.onnx", PIN)
        self.assertEqual(config.provenance()["mode"], "competing")
