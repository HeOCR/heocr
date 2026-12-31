"""A page the manuscript gate accepted is offered to the handwriting routes before print reads it in three more turns.
Offline: invented ink, invented segmentations and readings, a scripted print engine."""

import unittest
from unittest.mock import Mock, patch

import heocr
from heocr.contract import Block, Page
from heocr.ocr import orientation
from tests import test_handwriting_page_turn as pages
from tests.test_handwriting_page import FakeSegmenter, box_line, png

LINES = [box_line(20, y, 880, y + 30) for y in range(88, 1100, 42)]


class LineReader:
    def __init__(self, confidence):
        self.confidence, self.read_lines = confidence, 0

    def read(self, image):
        self.read_lines += 1
        return "שורה כתובה", self.confidence(image) if callable(self.confidence) else self.confidence


class HandwritingBeforeTurnsTest(unittest.TestCase):
    def extract(self, confidence, *, across=None, turn=0, image=None):
        """One page through the default routes; ``turn`` is the one print takes once it tries them. Returns the document,
        how often the turns were tried and how many lines the handwriting reader read."""
        reader, page = LineReader(confidence), image or pages.LinesRunAcrossTest().page()
        config = pages.guarded(None, None).config

        def kept(doc, index, page, w, h, kind, signals, text, flags, rendered=None, *, turn=None, **options):
            taken = ["ocr_page_turned"] if turn else []
            doc.pages.append(Page(index, w, h, kind, "ocr", signals, {"status": "ocr"}, flags + taken))
            if turn:
                signals["ocr_page_turn_degrees"] = turn[0]
            doc.blocks.append(Block("text", "קשקוש שנקרא כדפוס", page=index, ocr={"status": "unverified", "words": 9,
                                    "mean_confidence": 30.0}))

        def gate(doc, image, signals):
            signals["hw_page_auto"] = {"gate": 3.0, "threshold": 2.0, "handwritten": True, "routed": False}
            return True

        looked = patch("heocr.ocr.orientation.lines_run_across", **({"wraps": orientation.lines_run_across} if across is None
                                                                  else {"return_value": across}))
        with (looked, patch("heocr.handwriting_page._words_lie", return_value=(False, [])),  # needs a downloaded detector
              patch("heocr.api.manuscript_config", return_value=config),
              patch("heocr.handwriting_page.gate", side_effect=gate),
              patch("heocr.handwriting_page.read_notebook", return_value=False),
              patch("heocr.handwriting_page.load_segmenter", return_value=FakeSegmenter(LINES)),
              patch("heocr.handwriting_page.load_line_reader", return_value=reader),
              patch("heocr.handwriting_compete.compete", return_value=None),
              patch("heocr.pdf.reader._print_look", return_value=None),  # tests/test_handwriting_look.py
              patch("heocr.pdf.reader._ocr_page_kept", side_effect=kept),
              patch("heocr.pdf.reader.engine_for", return_value=Mock(psm=3)),
              patch("heocr.ocr.orientation.best_turn", side_effect=lambda engine, image, *args, **kwargs: (
                  turn, orientation.turned(image, turn) if turn else image, None)) as turns):
            doc = heocr.extract(png(page), check_numbers=False)
        return doc, turns.call_count, reader.read_lines

    def test_a_handwritten_page_is_read_without_trying_its_turns(self):
        doc, turns, read = self.extract(.9)
        self.assertEqual((turns, read), (0, len(LINES)))
        self.assertTrue(doc.pages[0].signals["hw_page_auto"]["routed"])
        tried, turns, read = self.extract(.9, across=False)  # as when the turns were always tried first
        self.assertEqual((turns, read), (1, len(LINES)))
        self.assertEqual(doc.to_dict(), tried.to_dict())

    def test_a_page_the_route_leaves_to_print_gets_only_five_more_crops_when_print_abstains(self):
        doc, turns, read = self.extract(.1)
        self.assertEqual((turns, read), (1, len(LINES) + 5))
        self.assertEqual(doc.text.strip(), "קשקוש שנקרא כדפוס")
        self.assertEqual(doc.pages[0].signals["hw_page_manuscript"]["veto"], "line_confidence")
        self.assertEqual(doc.to_dict(), self.extract(.1, across=False)[0].to_dict())

    def test_a_rejected_horizontal_manuscript_can_be_upside_down(self):
        page = pages.LinesRunAcrossTest().page()
        page.paste(0, (865, 0, 895, 1200))  # the mark belongs at the left of each upright crop
        doc, turns, read = self.extract(lambda crop: .94 if crop.getpixel((5, 5)) == 0 else .77, image=page)
        self.assertEqual((turns, read), (1, 2 * len(LINES) + 5))
        self.assertTrue(doc.pages[0].signals["hw_page_auto"]["routed"])
        self.assertEqual(doc.pages[0].signals["hw_page_turn_degrees"], 180)
        self.assertIn("hw_page_turned", doc.pages[0].flags)
        self.assertNotIn("ocr_page_turned", doc.pages[0].flags)
        self.assertGreater(doc.blocks[0].lines[0].bbox[1], doc.pages[0].height / 2)
        self.assertEqual(heocr.validate(doc.to_dict()), [])

    def test_only_confident_improvements_count_and_the_full_page_still_has_to_pass(self):
        for first, opposite, retry in ((.76, (.96, .96, .84, .84, .84), False),  # only two confident
                                       (.83, (.86,) * 5, False),  # too little gain
                                       (.76, (.96, .96, .96, .84, .84), True)):
            with self.subTest(opposite=opposite):
                scores = iter([first] * len(LINES) + list(opposite) + [.7] * len(LINES))
                doc, _, read = self.extract(lambda crop: next(scores))
                self.assertEqual(read, len(LINES) + 5 + (len(LINES) if retry else 0))
                self.assertEqual(doc.text.strip(), "קשקוש שנקרא כדפוס")
                self.assertFalse(doc.pages[0].signals["hw_page_auto"]["routed"])
                self.assertNotIn("hw_page_turned", doc.pages[0].flags)
                self.assertNotIn("ocr_page_turned", doc.pages[0].flags)

    def test_a_page_print_turns_after_all_is_judged_again_in_that_turn(self):
        doc, turns, read = self.extract(.1, turn=180)
        self.assertEqual((turns, read), (1, 2 * len(LINES)))
        self.assertEqual(doc.to_dict(), self.extract(.1, across=False, turn=180)[0].to_dict())

    def test_a_page_whose_ink_does_not_run_across_it_is_tried_at_its_turns_first(self):
        sideways = orientation.turned(pages.LinesRunAcrossTest().page(), 90)
        with patch("heocr.pdf.reader._hw_page_turn", return_value=0):
            doc, turns, read = self.extract(.9, image=sideways)
        self.assertEqual(turns, 1)
        self.assertGreater(read, 0)


if __name__ == "__main__":
    unittest.main()
