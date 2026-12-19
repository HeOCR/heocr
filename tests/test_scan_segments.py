"""Regression cases for scan segmentation using invented OCR geometry."""

from copy import deepcopy
from dataclasses import replace
import unittest
from unittest.mock import Mock, patch

from PIL import ImageDraw

from heocr import extract, validate
from heocr.contract import Block, Line
from heocr.models import LINE_READER
from heocr.ocr.crnn import LineReading
from heocr.ocr.scan_segments import repair_lines, repair_words
from heocr.ocr.tesseract import OcrResult
from tests.synth.admin_scan_segments import (
    draw_page, duration_row, label_row, letter, letter_with_label, line, numbered_label, png, row,
    run_in_heading, thin_rule_rows,
)


class ScanSegmentsTest(unittest.TestCase):
    def test_letterhead_and_signature_keep_all_words_in_printed_rows(self):
        image, source, expected, _ = letter()
        result, split, joined = repair_lines(image, OcrResult(source))
        self.assertEqual((split, joined), (1, 1))
        self.assertEqual(result.lines, expected)

    def test_open_table_rows_split_across_a_thin_rule(self):
        image, merged, expected = thin_rule_rows()
        result, split, joined = repair_lines(image, OcrResult([merged]))
        self.assertEqual((split, joined), (1, 0))
        self.assertEqual(result.lines, expected)
        # A stroke bridging the band leaves the original layout alone.
        ImageDraw.Draw(image).line((300, 59, 300, 70), fill=0)
        source = OcrResult([merged])
        self.assertEqual(repair_lines(image, source), (source, 0, 0))

    def test_distinct_signature_fields_and_a_vertical_rule_are_preserved(self):
        image, lines, _, _ = letter()
        first, left, right = lines[1:4]
        for changed in (replace(left, paragraph=("2", "1")), replace(right, paragraph=("2", "2"))):
            result = OcrResult([first, changed if changed.text == left.text else left,
                                changed if changed.text == right.text else right])
            self.assertEqual(repair_lines(image, result), (result, 0, 0))
        result = OcrResult([first, left, right])
        x = (left.bbox[2] + right.bbox[0]) // 2
        ImageDraw.Draw(image).line((x, 135, x, 155), fill=0)
        self.assertEqual(repair_lines(image, result), (result, 0, 0))

    def test_fragments_with_mixed_script_at_the_join_stay_separate(self):
        support = row("נדרש אישור למחסן", 112, right=225)
        left = row("North אחראי ציוד", 138, right=158)
        right = row("בברכת צוות Annex", 138, right=268)
        right = line([*right.words[:-1], replace(right.words[-1], bbox=[165, 138, 193, 154])])
        self.assertEqual(repair_lines(draw_page([support, left, right]), OcrResult([support, left, right]))[1:], (0, 0))
        hebrew = [support, line([replace(left.words[0], text="מלאי"), *left.words[1:]]),
                  line([*right.words[:-1], replace(right.words[-1], text="למדור")])]
        self.assertEqual(repair_lines(draw_page(hebrew), OcrResult(hebrew))[1:], (0, 1))

    def test_positions_and_matching_letters_are_needed_for_word_repairs(self):
        first = row("ארגז חלק חדש", 30)
        second = row("משלוח לבדיקה", 62)
        for source, draft, block_gap in (
            (first, "ארגזחלד חדש", False),
            (first, "ארגזחלק חדש", True),
            (second, "מש לוח לבדיקה", True),
        ):
            with self.subTest(draft=draft, obstructed=block_gap):
                image = draw_page([source])
                if block_gap and source is first:
                    right, left = [word.bbox for word in first.words[:2]]
                    ImageDraw.Draw(image).line((left[2], 39, right[0], 39), fill=0)
                elif block_gap:
                    box = second.words[0].bbox
                    x = (box[0] + box[2]) // 2
                    ImageDraw.Draw(image).rectangle((x - 3, box[1], x + 3, box[3]), fill=255)
                kept = Line(draft, source.bbox)
                block = Block("text", draft, ocr={"engine": "crnn"}, lines=[kept])
                self.assertFalse(repair_words(image, [block], {id(kept): source}, 1))
                self.assertEqual(kept.text, draft)

    def test_hebrew_label_colon_uses_the_gap_and_preserves_the_sentence_stop(self):
        image, source = label_row(offset=3)
        draft = "מדור אחסון : חלפים בלבד."
        kept = Line(draft, source.bbox)
        block = Block("text", draft, ocr={"engine": "crnn"}, lines=[kept])
        changes = repair_words(image, [block], {id(kept): source}, 1)
        self.assertEqual(changes, {"joined_words": 1})
        self.assertEqual(block.text, "מדור אחסון: חלפים בלבד.")
        self.assertEqual(kept.text, block.text)
        self.assertEqual(block.repairs, [{
            "rule": "ocr_scan_word_boundaries", "from": "אחסון :", "to": "אחסון:", "count": 1,
        }])
        self.assertFalse(repair_words(image, [block], {id(kept): source}, 1))

    def test_colon_needs_two_aligned_dots_on_the_label_side(self):
        for options in (dict(dots=()), dict(dots=((12, 8),)), dict(dots=((11, 4), (6, 10))),
                        dict(dots=((3, 4), (3, 10))), dict(dots=((11, 1), (11, 6)), offset=4),
                        dict(offset=12)):
            with self.subTest(options=options):
                image, source = label_row(**options)
                draft = source.text.replace(":", " :")
                kept = Line(draft, source.bbox)
                block = Block("text", draft, ocr={"engine": "crnn"}, lines=[kept])
                self.assertFalse(repair_words(image, [block], {id(kept): source}, 1))
                self.assertEqual(block.text, draft)

    def test_colon_requires_matching_hebrew_context_and_reliable_words(self):
        image, source = label_row()
        draft = source.text.replace(":", " :")

        def unchanged(text=draft, **options):
            kept = Line(text, source.bbox, **options)
            block = Block("text", text, ocr={"engine": "crnn"}, lines=[kept])
            self.assertFalse(repair_words(image, [block], {id(kept): source}, 1))
            self.assertFalse(block.repairs)

        unchanged(direction="ltr")
        unchanged(_inserted=True)
        unchanged(number_boxes=[dict(start=1, end=2)])
        unchanged(draft.replace("בלבד", "בכלל"))
        unchanged(draft.replace("אחסון", "קבלה"))
        unchanged(draft.replace("אחסון : חלפים", "12 : 30"))
        source.words[1].confidence = 40
        unchanged()

    def test_restore_separately_boxed_colon_before_numeric_value(self):
        for value in ("73-802", "98/6", "123"):
            with self.subTest(value=value):
                image, source = numbered_label(before=7, after=10, value=value)
                draft = source.text.replace(" :", ":")
                kept = Line(draft, source.bbox)
                block = Block("text", draft, ocr={"engine": "crnn"}, lines=[kept])
                args = image, [block], {id(kept): source}, 1
                self.assertEqual(repair_words(*args), {"split_words": 1})
                self.assertEqual((block.text, kept.text), (source.text, source.text))
                self.assertEqual(block.repairs, [{
                    "rule": "ocr_scan_word_boundaries", "from": "מלאי:", "to": "מלאי :", "count": 1,
                }])
                self.assertFalse(repair_words(*args))

    def test_keep_attached_colon_without_two_centered_dots(self):
        for options in (dict(before=2), dict(after=2), dict(before=5, after=12),
                        dict(dots=()), dict(dots=((0, 4),)), dict(dots=((0, 4), (4, 11))),
                        dict(dots=((4, 4), (4, 11))), dict(value="08:30"), dict(value="דוגמה")):
            with self.subTest(options=options):
                image, source = numbered_label(**options)
                draft = source.text.replace(" :", ":")
                kept = Line(draft, source.bbox)
                block = Block("text", draft, ocr={"engine": "crnn"}, lines=[kept])
                self.assertFalse(repair_words(image, [block], {id(kept): source}, 1))
                self.assertEqual((block.text, kept.text, block.repairs), (draft, draft, []))

    def test_skip_unreliable_numbered_labels_and_protected_positions(self):
        image, source = numbered_label()
        draft = source.text.replace(" :", ":")

        def unchanged(text=draft, **options):
            kept = Line(text, source.bbox, **options)
            block = Block("text", text, ocr={"engine": "crnn"}, lines=[kept])
            self.assertFalse(repair_words(image, [block], {id(kept): source}, 1))
            self.assertEqual((kept.text, block.repairs), (text, []))

        unchanged(direction="ltr")
        unchanged(_inserted=True)
        unchanged(number_boxes=[{"start": 6, "end": 12}])
        unchanged(draft.replace("מלאי", "פריט"))
        unchanged(draft.replace("73", "74"))
        unchanged(draft.replace("-", "–"))
        unchanged("ערך " + draft)
        mark = source.words[1]
        mark.bbox[1] -= 5
        unchanged()
        mark.bbox[1] += 5
        mark.confidence = 50
        unchanged()
        mark.confidence = 93
        source.words[2].unconfirmed = True
        unchanged()

    def test_extract_runs_both_repairs_only_when_enabled(self):
        image, raw, corrected, drafts = letter_with_label()
        for repairs, expected in ((False, [drafts.get(src.text, src.text) for src in raw]),
                                  (True, [src.text for src in corrected])):
            with self.subTest(repairs=repairs):
                engine = Mock(lang="heocr_modern_measured", route=None, version="scripted OCR", psm=3)
                engine.recognize.side_effect = lambda *_, **__: OcrResult(deepcopy(raw))
                reader = Mock(sha256=LINE_READER.sha256, alphabet=(), version="scripted lines", convention_aware=True,
                              settles_words=True)
                reader.alphabet = tuple(set("".join(src.text for src in raw)))
                reader.read_many.side_effect = lambda _images, *, convention_evidence: [
                    LineReading(drafts.get(text, text)) for text in convention_evidence
                ]
                with (patch("heocr.pdf.reader.engine_for", return_value=engine),
                      patch("heocr.ocr.crnn.line_reader_for", return_value=reader),
                      patch("heocr.pdf.reader._taken_by_camera", return_value=False),
                      patch("heocr.pdf.reader.short_for_ink", return_value=(False, 0))):
                    doc = extract(png(image), repairs=repairs, ocr_recover_lines=False, ocr_try_turns=False,
                                  ocr_ink_gap_split=False, check_numbers=False)
                self.assertEqual([l.text for b in doc.blocks for l in b.lines or ()], expected)
                self.assertEqual(validate(doc.to_dict()), [])
                changes = doc.pages[0].signals
                if repairs:
                    self.assertEqual(changes["ocr_scan_line_segments"], {"split": 1, "joined": 1})
                    self.assertEqual(changes["ocr_scan_word_boundaries"], {"split_words": 2, "joined_words": 2})
                else:
                    self.assertNotIn("ocr_scan_line_segments", changes)
                    self.assertNotIn("ocr_scan_word_boundaries", changes)


class HeadingSeparatorTest(unittest.TestCase):
    def apply(self, image, source, draft=None):
        kept = Line(draft or source.text, source.bbox)
        block = Block("text", kept.text, ocr={"engine": "crnn"}, lines=[kept])
        args = image, [block], {id(kept): source}, 1
        changes = repair_words(*args)
        self.assertFalse(repair_words(*args))
        return block, changes

    def test_isolated_separator_between_two_print_weights(self):
        image, source = run_in_heading()
        block, changes = self.apply(image, source)
        self.assertEqual(changes, {"split_words": 1})
        self.assertEqual(block.text, "סדר היום : היום נצא")
        self.assertEqual(block.lines[0].text, block.text)
        self.assertEqual(source.text, "סדר היום: היום נצא")
        self.assertEqual(block.repairs, [
            {"rule": "ocr_scan_word_boundaries", "from": "היום:", "to": "היום :", "count": 1}])

    def test_keep_close_colon_uniform_type_and_unreliable_ink(self):
        for options in (dict(gap=3), dict(bold=False), dict(dots=(8,)), dict(dots=(0, 9, 20)),
                        dict(dots=(0, 5)), dict(smudge=True)):
            with self.subTest(options=options):
                image, source = run_in_heading(**options)
                block, changes = self.apply(image, source)
                self.assertFalse(changes)
                self.assertEqual(block.text, source.text)

    def test_require_agreement_and_reliable_words(self):
        for case in ("weak", "inserted", "different", "disagreement"):
            with self.subTest(case=case):
                image, source = run_in_heading()
                draft = source.text
                if case == "weak":
                    source.words[1].confidence = 40
                elif case == "inserted":
                    source.words[2].inserted = True
                elif case == "different":
                    source.words[2].text = "מחר"
                    source.text = draft = "סדר היום: מחר נצא"
                else:
                    draft = "סדר היום: הים נצא"
                block, changes = self.apply(image, source, draft)
                self.assertFalse(changes)
                self.assertEqual(block.text, draft)


class DurationPrefixTest(unittest.TestCase):
    def apply(self, image, source, *, sign="-", **kwargs):
        text = source.text.replace("ל 12", f"ל {sign} 12")
        kept = Line(text, source.bbox, **kwargs)
        block = Block("text", text, ocr={"engine": "crnn"}, lines=[kept])
        args = image, [block], {id(kept): source}, 1
        changes = repair_words(*args)
        self.assertFalse(repair_words(*args))
        return block, changes

    def test_group_the_prefix_preserving_sign_digits_and_verification(self):
        image, source = duration_row()
        original = deepcopy(source)
        digits = (("8", 95, [365, 10, 386, 50]),)
        block, changes = self.apply(image, source, _scan_digits=digits, _scan_verified=True)
        self.assertEqual(changes, {"joined_words": 1})
        self.assertEqual(block.text, "נתאמן 8 שעות ונאריך ל-12 שעות")
        self.assertEqual(block.lines[0].text, block.text)
        self.assertEqual(block.lines[0]._scan_digits, digits)
        self.assertEqual(source, original)
        self.assertEqual(block.repairs, [
            {"rule": "ocr_scan_word_boundaries", "from": "ל - 12", "to": "ל-12", "count": 1}])

    def test_keep_other_marks_and_non_duration_counts(self):
        for sign in ("־", "–", "—", "−", "+", "/"):
            with self.subTest(sign=sign):
                block, changes = self.apply(*duration_row(), sign=sign)
                self.assertFalse(changes)
                self.assertIn(f"ל {sign} 12", block.text)
        for unit in ("דקות", "מעלות", "פריטים"):
            with self.subTest(unit=unit):
                self.assertFalse(self.apply(*duration_row(unit=unit))[1])

    def test_reject_missing_raised_long_and_tall_ink(self):
        for mark in (None, (100, 11, 112, 14), (92, 31, 112, 34), (100, 29, 112, 44)):
            with self.subTest(mark=mark):
                self.assertFalse(self.apply(*duration_row(mark=mark))[1])

    def test_preserve_positioned_uncertain_or_unaligned_counts(self):
        image, source = duration_row()
        self.assertFalse(self.apply(image, source, number_boxes=[{"start": 6, "end": 7}])[1])
        for index in (1, 2, 4, 5, 6):
            with self.subTest(index=index):
                image, source = duration_row()
                source.words[index].confidence = 12
                self.assertFalse(self.apply(image, source)[1])
        image, source = duration_row()
        source.words[5].text = "13"
        self.assertFalse(self.apply(image, source)[1])
