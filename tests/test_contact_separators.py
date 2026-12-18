"""Evidence for separators around Latin runs in RTL prose."""

from types import SimpleNamespace
import unittest
from unittest.mock import Mock

from heocr import repairs
from heocr.contract import Block, Line
from heocr.ocr.contact_fields import review, review_separators
from heocr.ocr.tesseract import OcrLine, OcrResult, OcrUnavailable, OcrWord
from tests.synth.contact_fields import divided_line, web_line


MAIL = "science@example.org"
WEB = "www.example.org"


def probe(text="." + WEB, confidence=88):
    engine = Mock()
    word = OcrWord(text, [15, 15, 201, 39], confidence)
    engine.recognize_batch.return_value = [OcrResult([OcrLine(text, word.bbox, [confidence], words=[word])])]
    return engine


def check(page, source, *, raw=None, engine=None, heading="למידע נוסף", copies=1, deadline=None, **options):
    lines = [Line(raw or source.text, source.bbox, **options) for _ in range(copies)]
    sources = {id(line): source for line in lines}
    lines.insert(0, Line(heading, [12, 0, 135, 12]))
    block = Block("text", "\n".join(line.text for line in lines), lines=lines, ocr={"engine": "crnn"})
    review([block], sources)
    result = review_separators(SimpleNamespace(_deadline=deadline), engine or probe(), [block], sources, page, 300)
    return result, block


class ContactSeparatorsTest(unittest.TestCase):
    def test_rtl_stop_and_internal_dot_with_overhanging_host(self):
        raw, expected = repairs.OCR_CONTACT_SEPARATORS.example
        engine = probe()
        result, block = check(*web_line(), engine=engine)
        self.assertEqual(result, (1, 1))
        self.assertEqual(block.lines[-1].text, expected)
        self.assertEqual(block.text, "למידע נוסף\n" + expected)
        self.assertEqual(block.repairs, [{
            "rule": "ocr_contact_separators", "count": 1, "from": raw, "to": expected,
        }])
        self.assertEqual(engine.recognize_batch.call_args.kwargs, {"psm": 8})

    def test_skip_missing_ink_wrong_direction_and_annotations_without_probing(self):
        engine = probe()
        for options in (dict(stop=False), dict(dot=False), dict(raised=True)):
            self.assertEqual(check(*web_line(**options), engine=engine)[0], (0, 0))
        for options in (dict(direction="ltr"), dict(heading="Site"), dict(_inserted=True), dict(deadline=-1),
                        dict(number_boxes=[dict(start=4, end=5)]), dict(raw="www example.org"),
                        dict(raw="www different.org\u200f")):
            self.assertEqual(check(*web_line(), engine=engine, **options)[0], (0, 0))
        engine.recognize_batch.assert_not_called()

    def test_never_adopt_changed_spelling_or_unconfirmed_punctuation(self):
        unavailable = probe()
        unavailable.recognize_batch.side_effect = OcrUnavailable("offline")
        for engine in (unavailable, probe(WEB), probe(".www.example.net"), probe(".www.Example.org"),
                       probe(confidence=12)):
            result, block = check(*web_line(), engine=engine, copies=2)
            self.assertEqual(result, (0, 0))
            self.assertFalse(block.repairs)
            engine.recognize_batch.assert_called_once()

    def test_divider_after_field_order_repair(self):
        engine = probe()
        result, block = check(*divided_line(MAIL, WEB), raw=f"{MAIL} | {WEB} P משרד", engine=engine)
        self.assertEqual(result, (1, 0))
        self.assertEqual(block.lines[-1].text, f"{WEB} | {MAIL} | משרד")
        self.assertEqual([r["rule"] for r in block.repairs], ["ocr_contact_fields", "ocr_contact_separators"])
        self.assertEqual(block.repairs[-1]["from"], "P")
        engine.recognize_batch.assert_not_called()

    def test_no_rule_over_a_letter_arm_or_conflicting_anchor(self):
        raw = f"{WEB} | {MAIL} P משרד"
        self.assertEqual(check(*divided_line(MAIL, WEB, arm=True), raw=raw)[0], (0, 0))
        page, source = divided_line(MAIL, WEB)
        for text in (raw.replace("משרד", "עיר"), raw.replace(" P ", " PQ "),
                     raw.replace(" P ", " I "), raw.replace(WEB, "www.other.org")):
            self.assertEqual(check(page, source, raw=text)[0], (0, 0))
        offset = raw.index(" P ") + 1
        self.assertEqual(check(page, source, raw=raw, number_boxes=[dict(start=offset, end=offset + 1)])[0], (0, 0))
        source.words[1].confidence = 45
        self.assertEqual(check(page, source, raw=raw)[0], (0, 0))
