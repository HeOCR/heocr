"""Invented OCR lines. No external binary or installed language data needed."""

import unittest
from unittest.mock import Mock, patch

from PIL import Image

from heocr.contract import Block, Document, Line, Page
from heocr.ocr.tesseract import OcrLine, OcrResult, OcrUnavailable, OcrWord
from heocr.pdf import foreign, reader


def result(text, confidence=96):
    words = [OcrWord(word, [0, 0, 8, 12], confidence) for word in text.split()]
    return OcrResult([OcrLine(text, [0, 0, 200, 12], words=words)])


class ForeignPrint(unittest.TestCase):
    def setUp(self):
        self.doc = Document("0" * 64, 0, "pdf", "pdf")
        self.doc._default_model = True
        self.doc._ocr_settings = {"cmd": None, "lang": "heb"}
        self.page = Page(1, 400, 400, "T5", "ocr", coverage={"chars_ocr": 42})
        self.render = Mock(return_value=(Image.new("L", (400, 400), 255), 1))
        self.engine = Mock(models={"eng": "x", "deu": "y"}, failures=0)
        find = patch.object(foreign.Tesseract, "find", return_value=self.engine)
        self.find = find.start()
        self.addCleanup(find.stop)

    def add(self, text="The boxes in the garden are brwn and blue", weak="brwn", score=32):
        line = Line(text, [4, 8, 384, 40], _words=tuple((w, score if w == weak else 94) for w in text.split()))
        self.doc.blocks.append(Block("text", text, lines=[line], source="ocr", page=1))
        return line

    def review(self, *readings):
        self.engine.recognize_line_batch.return_value = list(readings)
        foreign.review(self.doc, self.page, self.doc.blocks, self.render)

    def test_route_and_order(self):
        correct = "The boxes in the garden are brown and blue"
        self.engine.recognize_line_batch.return_value = [result(correct)] * 2

        def route(*args, **kwargs):
            self.doc.pages.append(self.page)
            self.add("מילים בעברית נשארות כאן", "בעברית")
            self.line = self.add()
            self.add("השורה שאחרי נשארת במקומה", "נשארת")

        with patch.object(reader, "_ocr_page_routed", route), patch.object(reader, "_render", self.render):
            reader._ocr_page(self.doc, 1, object(), 400, 400, "T5", {}, None, [])
        self.assertEqual([b.text for b in self.doc.blocks], ["מילים בעברית נשארות כאן", correct, "השורה שאחרי נשארת במקומה"])
        self.assertEqual(self.line._words[6], ("brown", 96))
        self.assertEqual(self.page.signals, {"ocr_foreign_word": 1})
        self.assertEqual(self.page.coverage["chars_ocr"], 43)
        self.assertEqual(self.doc.components["tesseract:foreign:eng.traineddata"], "sha256:x")
        self.assertEqual(self.engine.recognize_line_batch.call_count, 1)

    def test_final_vowel_alone_is_not_evidence(self):
        # Both sizes can see the same damaged loop. The spelling of a
        # different word on the line can still be confirmed independently.
        line = self.add("The paste in the garden is brwn and blue", "paste")
        line._words = tuple((w, 32 if w == "brwn" else c) for w, c in line._words)
        reading = result("The pasta in the garden is brown and blue")
        self.review(reading, reading)
        self.assertEqual(line.text, "The paste in the garden is brown and blue")
        self.assertEqual(line._words[1], ("paste", 32))
        self.assertEqual(self.page.signals, {"ocr_foreign_word": 1})
        self.assertEqual(self.page.coverage["chars_ocr"], 43)

    def test_final_accent_can_still_be_confirmed(self):
        self.engine.models["fra"] = "z"
        line = self.add("Les amis de la ville sont dans le marche", "marche")
        reading = result("Les amis de la ville sont dans le marché")
        self.review(reading, reading)
        self.assertTrue(line.text.endswith("marché"))

    def test_marks_and_other_words_stay(self):
        line = self.add("Die Farbe der Blatter ist im Herbst 2027 rot.", "Blatter")
        other = line.text.replace("Blatter", "Blätter").replace("2027", "2021")
        self.review(result(other), result(other))
        self.assertEqual(line.text, "Die Farbe der Blätter ist im Herbst 2027 rot.")
        self.assertEqual(self.find.call_args.kwargs["lang"], "deu")

    def test_abstain(self):
        line = self.add()
        old = line.text
        new = old.replace("brwn", "brown")
        for second in (result(old), result(new, 70), result(new + " again"), result(new.replace("are", "or").replace("and", "or")),
                       OcrResult([])):
            self.review(result(new), second)
            self.assertEqual(line.text, old)
        self.review(result(new))
        self.assertEqual(line.text, old)
        self.assertFalse(self.doc.unread)

    def test_hebrew_identifiers_short_and_sure_words(self):
        for text in ("מדריך The boxes in the garden are brwn and blue", "The boxes in the garden are brwn and blue בעברית",
                     "The book is in the garden brwn-012", "brwn", "brwn rooms"):
            self.add(text)
        self.add(score=92)
        self.review()
        self.find.assert_not_called()
        self.render.assert_not_called()

    def test_unavailable(self):
        self.find.side_effect = OcrUnavailable("absent")
        line = self.add("The map of the Guaלrdens and the lake", "Guaלrdens", 1)
        self.add()
        self.review()
        self.assertEqual(line.text, "The map of the […] and the lake")
        self.assertEqual(len(self.doc.unread), 1)
        self.assertEqual(self.doc.unread[0].bbox, line.bbox)
        self.assertEqual(self.doc.unread[0].reason, "ocr_foreign_unread")
        self.render.assert_not_called()
        self.find.assert_called_once()

    def test_failure_is_not_a_vote(self):
        line = self.add()
        self.engine.recognize_line_batch.side_effect = OcrUnavailable("failed")
        self.review()
        self.assertIn("brwn", line.text)
        self.assertEqual(self.engine.failures, 1)

    def test_repeated_names_do_not_choose_a_language(self):
        self.add("Brown Brown Brown brwn")
        self.review()
        self.find.assert_not_called()
        self.assertFalse(self.doc.unread)

    def test_real_hebrew_next_to_a_doubtful_token_stays(self):
        line = self.add("את המילה Guaלrdens and the lake", "Guaלrdens", 1)
        self.review()
        self.assertIn("Guaלrdens", line.text)
        self.assertFalse(self.doc.unread)
        self.find.assert_not_called()
