"""Invented PDF layers and OCR words at known positions."""

import unittest
from contextlib import closing
from unittest.mock import patch

import heocr
from heocr.contract import Block, Line, Page
from heocr.pdf import reader
from tests.synth.truetype_digits import symbol_pdf
from tests.test_pdf_space_letters import sample


class FontInteractions(unittest.TestCase):
    def read(self, words, *, diamond=False, scale=1, repairs=True):
        def recognize(doc, index, page, width, height, kind, signals, text, flags):
            with closing(page.get_textpage()) as layer:
                box = reader.frame_of(page).box(*layer.get_charbox(next(iter(text.unmapped_symbols))))
            data = words(list(box))
            value = " ".join(word for word, _ in data)
            line = Line(value, [0, 0, 200, 100], _symbol_words=tuple(data))
            if scale != 1:
                reader._move_number_boxes(line, lambda b: [v / scale for v in b])
            doc.blocks.append(Block("text", value, page=index, lines=[line], source="ocr", ocr={"status": "unverified"}))
            doc.pages.append(Page(index, width, height, kind, "ocr", signals, {"status": "ocr", "chars_ocr": 1}, flags))

        with patch.object(reader, "classify", return_value=("T3", ["broken_font_mapping"])), \
                patch.object(reader, "_ocr_page", side_effect=recognize) as call:
            doc = heocr.extract(symbol_pdf(diamond=diamond), repairs=repairs)
        call.assert_called_once()
        self.assertEqual(heocr.validate(doc.to_dict()), [])
        return doc

    def test_only_the_printed_slot_changes(self):
        for diamond, mark in [(False, "▪"), (True, "◆")]:
            with self.subTest(mark=mark):
                doc = self.read(lambda box: [("₪", [10, 12, 18, 20]), ("89", [20, 12, 40, 20]), ("₪", box)],
                                diamond=diamond)
                self.assertEqual(doc.text.strip(), "₪ 89 " + mark)
                block, = doc.blocks
                self.assertEqual(block.text, block.lines[0].text)
                self.assertEqual(block.repairs, [dict(rule="pdf_symbol_shape", count=1, **{"from": "₪", "to": mark})])
                evidence, = doc.pages[0].signals["printed_symbols"]
                self.assertTrue(evidence["matched"])
                self.assertFalse(doc.unread)

    def test_project_the_word_box_before_matching(self):
        doc = self.read(lambda box: [("X", [v * 2 for v in box])], scale=2)
        self.assertEqual(doc.text.strip(), "▪")

    def test_correct_mark_needs_no_repair(self):
        doc = self.read(lambda box: [("▪", box)])
        self.assertFalse(doc.blocks[0].repairs)
        self.assertFalse(doc.unread)

    def test_missing_competing_and_fused_slots_get_one_located_notice(self):
        for words in (lambda b: [("9", [10, 12, 20, 22])],
                      lambda b: [("₪", b), ("9", b)], lambda b: [("₪9", b)]):
            doc = self.read(words)
            item, = doc.unread
            self.assertEqual(item.reason, "ocr_symbol_unconfirmed")
            self.assertEqual(item.to_dict()["bbox"], doc.pages[0].signals["printed_symbols"][0]["bbox"])
            self.assertEqual(doc.pages[0].coverage["status"], "partial")
            self.assertFalse(doc.blocks[0].repairs)
            self.assertNotIn("▪", doc.text)

    def test_overprinted_label_is_reported_once_per_record_box(self):
        with patch.object(reader, "_legacy_layer", return_value={
            "legacy_chars": 4, "legacy_unread_boxes": [[1, 2, 10, 20], [1.001, 2, 10, 20], [3, 4, 12, 22]],
        }):
            doc = heocr.extract(sample(broken=""), ocr=False)
        self.assertEqual([u.to_dict()["bbox"] for u in doc.unread if u.reason == "legacy_hebrew_font_unverified"],
                         [[1, 2, 10, 20], [3, 4, 12, 22]])

    def test_discarded_letters_leave_evidence_without_a_success_flag(self):
        def read(doc, index, page, width, height, kind, signals, text, flags):
            doc.blocks.append(Block("text", "דאדבדגד דאדבדגד 789", page=index, source="ocr", ocr={"status": "unverified"}))
            doc.pages.append(Page(index, width, height, kind, "ocr", signals, {"status": "ocr", "chars_ocr": 1}, flags))

        with patch.object(reader, "_legacy_layer", return_value={"legacy_chars": 4}), \
                patch.object(reader, "engine_for", return_value=object()), patch.object(reader, "_ocr_over_layer", read):
            doc = heocr.extract(sample())
        self.assertEqual(doc.pages[0].route, "ocr")
        self.assertEqual(doc.pages[0].signals["legacy_chars"], 4)
        self.assertNotIn("legacy_hebrew_by_ocr", doc.pages[0].flags)
