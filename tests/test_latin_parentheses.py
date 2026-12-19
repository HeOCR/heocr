"""Only repair visually confirmed Latin parentheses within Hebrew scan text."""

from io import BytesIO
import unittest
from unittest.mock import Mock, patch

import heocr
from heocr import repairs
from heocr.contract import Block, Line
from heocr.models import LINE_READER
from heocr.ocr.crnn import LineReading
from heocr.ocr.latin_parentheses import review
from heocr.ocr.tesseract import OcrResult
from tests.synth.latin_parentheses import ending, mixed_tail, wrapped


def apply(page, rows, *, engine="crnn", **options):
    lines = [Line(row.text, row.bbox, **options) for row in rows]
    block = Block("text", "\n".join(l.text for l in lines), lines=lines, ocr={"engine": engine})
    sources = {id(line): row for line, row in zip(lines, rows)}
    result = review([block], sources, page)
    return result, block, sources


class LatinParenthesesTest(unittest.TestCase):
    def test_wrap_retains_line_break_and_spelling_and_accounts_for_bidi_mark(self):
        page, rows = wrapped()
        result, block, sources = apply(page, rows)
        self.assertEqual(result, (1, -1))
        self.assertEqual([line.text for line in block.lines], ["המסלול (Blue", "Lake) נסגר"])
        before, after = repairs.OCR_LATIN_PARENTHESES.example
        self.assertEqual(block.text, f"המסלול {after} נסגר")
        self.assertEqual(block.repairs, [{
            "rule": "ocr_latin_parentheses", "count": 1, "from": before, "to": after,
        }])
        self.assertEqual(review([block], sources, page), (0, 0))

    def test_wrap_requires_two_mirrored_shapes_and_neighbouring_rows(self):
        for options in (dict(upper="("), dict(lower=")"), dict(distance=85), dict(distance=-5)):
            with self.subTest(options=options):
                self.assertEqual(apply(*wrapped(**options))[0], (0, 0))
        page, rows = wrapped()
        rows[1].words[0].text = "(Lime\u200f"
        self.assertEqual(apply(page, rows)[0], (0, 0))

    def test_stop_is_printed_outside_the_latin_run(self):
        page, rows = ending()
        result, block, sources = apply(page, rows)
        self.assertEqual(result, (1, 0))
        self.assertEqual(block.text, "התחנה (Cedar).")
        self.assertEqual(block.repairs[0]["from"], "(Cedar)\u200f")
        self.assertEqual(review([block], sources, page), (0, 0))

    def test_no_stop_for_speck_comma_high_dot_or_wrong_bracket(self):
        for options in (dict(dot=None), dict(dot=(80, 68, 80, 68)), dict(dot=(80, 68, 84, 78)),
                        dict(dot=(80, 48, 84, 52)), dict(opening=")"), dict(closing="(")):
            with self.subTest(options=options):
                self.assertEqual(apply(*ending(**options))[0], (0, 0))

    def test_do_not_cross_protected_annotations_or_unreliable_readings(self):
        for make in (ending, wrapped):
            for options in (dict(direction="ltr"), dict(engine="tesseract"), dict(_inserted=True),
                            dict(words=[{"start": 0, "end": 4}]), dict(number_boxes=[{"start": 0, "end": 2}])):
                self.assertEqual(apply(*make(), **options)[0], (0, 0))
            page, rows = make()
            rows[0].words[-1].confidence = 15
            self.assertEqual(apply(page, rows)[0], (0, 0))

    def test_no_global_removal_of_direction_marks_or_word_scores(self):
        page, rows = ending()
        rows[0].text = "\u200f" + rows[0].text
        first = {"start": 0, "end": 6}
        last = {"start": 7, "end": len(rows[0].text)}
        result, block, _ = apply(page, rows, words=[first, last], _word_source=rows[0].text)
        self.assertEqual(result, (1, 0))
        self.assertEqual(block.text, "\u200fהתחנה (Cedar).")
        self.assertEqual(block.lines[0].words, [first])
        rows[0].text = rows[0].text.rstrip("\u200f")
        self.assertEqual(apply(page, rows)[0], (0, 0))

    def test_extract_logs_only_with_repairs_enabled_and_without_rereading(self):
        for enabled in (True, False):
            page, rows = ending()
            data = BytesIO()
            page.save(data, "PNG", dpi=(192, 192))
            engine = Mock(lang="heocr_modern_measured", route=None, version="fixture", psm=3)
            engine.recognize.return_value = OcrResult(rows)
            reader = Mock(sha256=LINE_READER.sha256, alphabet=tuple(rows[0].text), version="fixture", settles_words=False)
            reader.read_many.return_value = [LineReading(rows[0].text)]
            with (patch("heocr.pdf.reader.engine_for", return_value=engine),
                  patch("heocr.ocr.crnn.line_reader_for", return_value=reader),
                  patch("heocr.pdf.reader._taken_by_camera", return_value=False),
                  patch("heocr.pdf.reader.short_for_ink", return_value=(False, 0))):
                doc = heocr.extract(data.getvalue(), repairs=enabled, check_numbers=False,
                                    ocr_try_turns=False, ocr_recover_lines=False)
            self.assertEqual(doc.text.strip(), "התחנה (Cedar)." if enabled else rows[0].text)
            self.assertEqual(doc.pages[0].signals.get("ocr_latin_parentheses", 0), int(enabled))
            self.assertEqual(heocr.validate(doc.to_dict()), [])
            engine.recognize_line_batch.assert_not_called()


class MixedTailTest(unittest.TestCase):
    def run_tail(self, text="(המסלול הקצר —Cedar).", *, line_options=None, **options):
        page, source = mixed_tail(**options)
        line = Line(text, source.bbox, **(line_options or {}))
        block = Block("text", text, lines=[line], ocr={"engine": "crnn"})
        sources = {id(line): source}
        result = review([block], sources, page)
        self.assertEqual(review([block], sources, page), (0, 0))
        return result, block

    def test_isolate_the_name_and_keep_each_dash_as_read(self):
        for dash in ("–", "—"):
            result, block = self.run_tail(f"(המסלול הקצר {dash}Cedar).")
            self.assertEqual(result, (1, 0))
            self.assertEqual(block.text, f"(המסלול הקצר{dash} Cedar ).")
            self.assertEqual(block.lines[0].text, block.text)
            self.assertEqual(block.repairs, [{"rule": "ocr_latin_parentheses", "count": 1,
                                             "from": f" {dash}Cedar).", "to": f"{dash} Cedar )."}])

    def test_require_printed_punctuation_and_matching_letters(self):
        for options in (dict(dash=False), dict(bracket=")"), dict(dot=False),
                        dict(text="(המסלול הקצר —Creek)."), dict(text="(המסלול הקצר -Cedar)."),
                        dict(text="(המסלול הקצר — Cedar)."), dict(text="(המסלול הקצר —Cedar)"),
                        dict(line_options={"number_boxes": [{"start": 0, "end": 1}]}),
                        dict(line_options={"words": [{"start": 0, "end": 1}]})):
            with self.subTest(options=options):
                self.assertEqual(self.run_tail(**options)[0], (0, 0))

    def test_skip_misaligned_or_uncertain_page_boxes(self):
        for case in ("overlap", "baseline", "inserted", "uncertain", "rtl", "digits"):
            with self.subTest(case=case):
                page, source = mixed_tail()
                dash, term = source.words[-2:]
                line = Line("(המסלול הקצר —Cedar).", source.bbox)
                if case == "overlap":
                    dash.bbox[0] = term.bbox[2]
                elif case == "baseline":
                    dash.bbox = [185, 74, 205, 78]
                elif case == "inserted":
                    dash.inserted = True
                elif case == "uncertain":
                    term.confidence = 20
                elif case == "rtl":
                    term.text = term.text.rstrip("\u200f")
                else:
                    line._scan_verified = True
                block = Block("text", line.text, lines=[line], ocr={"engine": "crnn"})
                self.assertEqual(review([block], {id(line): source}, page), (0, 0))
                self.assertFalse(block.repairs)
