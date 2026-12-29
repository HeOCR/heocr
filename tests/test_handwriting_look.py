"""A page the manuscript gate accepted is offered to the handwriting routes after one whole-page print reading, unless a strip of it is print.
Offline: invented ink, invented segmentations and readings, a scripted print engine."""

import unittest
from unittest.mock import patch

import heocr
from heocr.contract import Block, Page
from heocr.ocr.tesseract import OcrLine, OcrResult, OcrWord
from tests import test_handwriting_page_turn as pages
from tests.test_handwriting_before_turns import LINES, LineReader
from tests.test_handwriting_page import FakeSegmenter, png


class Engine:
    """Reads every whole page as the same noise, each word at ``confidence``, and a strip of it at the next of ``strips``."""

    psm, lang, route, hebrew_page = 3, "heb", None, None

    def __init__(self, confidence, text="קשקוש כלשהו", strips=()):
        self.confidence, self.text, self.calls, self.strips, self.strip_calls = confidence, text, 0, list(strips), 0

    def recognize(self, image, dpi=300, psm=None, thresholding=None):
        if image.height * 4 < image.width:
            self.strip_calls += 1
            confidence, words = self.strips.pop(0) if self.strips else (self.confidence, 12)
            self.hebrew_page = True
            return OcrResult([OcrLine(" ".join(["מילה"] * words), [20, 10, 880, 40], [confidence] * words)] if words else [])
        self.calls += 1
        lines = []
        for y in range(88, 1100, 42):
            words = [OcrWord(word, [20 + 400 * i, y, 400 + 400 * i, y + 30], self.confidence) for i, word in enumerate(self.text.split())]
            lines.append(OcrLine(self.text, [20, y, 880, y + 30], [self.confidence] * len(words), words=words))
        return OcrResult(lines)


class HandwritingLookTest(unittest.TestCase):
    def extract(self, handwriting, *, look=30.0, full=30.0, across=True, tables=(), settings=None, strips=()):
        """One page through the default routes. ``look`` is the confidence of the one whole-page reading, ``full`` that of the
        full print reading. Returns the document, the full print readings made, the lines read by hand and the engine."""
        reader, engine, printed = LineReader(handwriting), Engine(look, strips=strips), []

        def kept(doc, index, page, w, h, kind, signals, text, flags, rendered=None, *, turn=None, **options):
            printed.append(index)
            doc.pages.append(Page(index, w, h, kind, "ocr", signals, {"status": "ocr"}, list(flags)))
            doc.blocks.append(Block("text", "קריאת דפוס מלאה", page=index, ocr={"status": "unverified", "words": 9, "mean_confidence": full}))

        def gate(doc, image, signals):
            signals["hw_page_auto"] = {"gate": 3.0, "threshold": 2.0, "handwritten": True, "routed": False}
            doc._ocr_settings = {**(doc._ocr_settings or {}), **(settings or {})}
            return True

        with (patch("heocr.ocr.orientation.lines_run_across", return_value=across),
              patch("heocr.handwriting_page._words_lie", return_value=(True, [])),
              patch("heocr.api.manuscript_config", return_value=pages.guarded(None, None).config),
              patch("heocr.handwriting_page.gate", side_effect=gate),
              patch("heocr.handwriting_page.read_notebook", return_value=False),
              patch("heocr.handwriting_page.load_segmenter", return_value=FakeSegmenter(LINES)),
              patch("heocr.handwriting_page.load_line_reader", return_value=reader),
              patch("heocr.handwriting_compete.compete", return_value=None),
              patch("heocr.pdf.reader.tables_in", return_value=list(tables)),
              patch("heocr.pdf.reader._ocr_page_kept", side_effect=kept),
              patch("heocr.pdf.reader.engine_for", return_value=engine),
              patch("heocr.ocr.orientation.best_turn", return_value=(0, None, None))):
            doc = heocr.extract(png(pages.LinesRunAcrossTest().page()), check_numbers=False)
        self.assertIsNone(doc._hw_kept)
        return doc, len(printed), reader.read_lines, engine

    def test_a_page_of_writing_is_read_after_one_look_by_print(self):
        doc, printed, read, engine = self.extract(.9)
        self.assertEqual((printed, read, engine.calls), (0, len(LINES), 1))
        self.assertTrue(doc.pages[0].signals["hw_page_auto"]["routed"])
        full, printed, _, _ = self.extract(.9, look=45.0)  # as when print was read in full first
        self.assertEqual(printed, 1)
        self.assertEqual(doc.to_dict(), full.to_dict())

    def test_a_page_the_route_leaves_to_print_is_read_in_full_and_by_hand_once(self):
        doc, printed, read, _ = self.extract(.1)
        self.assertEqual((printed, read), (1, len(LINES) + 5))  # just the five longest crops checked upside down
        self.assertEqual(doc.text.strip(), "קריאת דפוס מלאה")
        self.assertEqual((len(doc.pages), len(doc.blocks)), (1, 1))
        self.assertEqual(doc.pages[0].signals["hw_page_manuscript"]["veto"], "line_confidence")
        self.assertEqual(doc.to_dict(), self.extract(.1, look=45.0)[0].to_dict())

    def test_print_that_is_not_far_below_the_weak_cut_is_read_in_full_before_it_is_judged(self):
        doc, printed, read, _ = self.extract(.9, look=45.0, full=90.0)
        self.assertEqual((printed, read), (1, 0))
        self.assertEqual(doc.text.strip(), "קריאת דפוס מלאה")

    def test_a_page_with_a_table_on_its_side_or_with_an_old_print_model_gets_no_look(self):
        for given in ({"tables": [object()]}, {"across": False}, {"settings": {"old_print_model": "x"}}):
            with self.subTest(given=given):
                _, printed, read, engine = self.extract(.9, full=90.0, **given)
                self.assertEqual((printed, read, engine.calls, engine.strip_calls), (1, 0, 0, 0))

    def test_a_page_whose_strip_is_surely_print_gets_no_look(self):
        for strips, made in (([(80.0, 12)], 1), ([(25.0, 12), (80.0, 12)], 2)):  # as it lies; upside down
            with self.subTest(strips=strips):
                doc, printed, read, engine = self.extract(.9, full=90.0, strips=strips)
                self.assertEqual((printed, read, engine.calls, engine.strip_calls), (1, 0, 0, made))
                self.assertIsNone(engine.hebrew_page)
                self.assertEqual(doc.text.strip(), "קריאת דפוס מלאה")

    def test_a_strip_with_few_words_or_none_does_not_tell(self):
        for strips in ([(90.0, 3), (90.0, 9)], [(90.0, 0), (90.0, 0)], [(54.0, 12), (54.0, 12)]):
            with self.subTest(strips=strips):
                _, printed, read, engine = self.extract(.9, strips=strips)
                self.assertEqual((printed, read, engine.calls, engine.strip_calls), (0, len(LINES), 1, 2))

    def test_a_strip_print_fails_on_does_not_tell_and_leaves_the_engine_as_it_was(self):
        from PIL import Image

        from heocr.ocr.tesseract import OcrUnavailable
        from heocr.pdf.reader import _surely_print

        engine = Engine(90.0)
        with patch.object(engine, "recognize", side_effect=OcrUnavailable("invented")):
            self.assertFalse(_surely_print(engine, Image.new("L", (900, 1200), 255), 300))
        self.assertIsNone(engine.hebrew_page)

    def test_the_look_serves_as_the_whole_page_reading_of_the_same_image(self):
        from types import SimpleNamespace

        from PIL import Image

        from heocr.pdf.reader import _print_key, _whole_page

        engine, page = Engine(30.0), Image.new("L", (900, 1200), 255)
        result = engine.recognize(page)
        doc = SimpleNamespace(_hw_kept={"print": (_print_key(engine, page, 300), result)})
        again = _whole_page(doc, engine, page.copy(), 300)
        self.assertEqual((again, engine.calls, engine.hebrew_page), (result, 1, True))
        self.assertIsNot(again.lines[0], result.lines[0])
        _whole_page(doc, engine, page, 200)
        _whole_page(doc, engine, page.crop((0, 0, 800, 1200)), 300)
        self.assertEqual(engine.calls, 3)


if __name__ == "__main__":
    unittest.main()
