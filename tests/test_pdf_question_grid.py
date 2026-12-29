"""Closed, short question rows over a scanned page with a text layer."""

import unittest

import heocr
from tests.synth.pdf import make_pdf
from tests.synth.questionnaire import HEADER, OTHER, QUESTION, questionnaire


class QuestionGridTest(unittest.TestCase):
    def read(self, *pages, join=False):
        doc = heocr.extract(make_pdf(list(pages)), ocr=False, join_tables=join)
        self.assertEqual(heocr.validate(doc.to_dict()), [])
        tables = [b for b in doc.blocks if b.kind == "table"]
        return doc, tables, [[tuple(c.text for c in row) for row in b.cells] for b in tables]

    def test_answered_row_with_and_without_a_matching_grid(self):
        for rows in ((QUESTION,), (OTHER,), (HEADER, QUESTION), (QUESTION[:2] + ("",),)):
            with self.subTest(rows=rows):
                doc, tables, cells = self.read(questionnaire(rows))
                self.assertEqual(cells, [list(rows)])
                self.assertIn("table_light_grid", tables[0].flags)
                self.assertNotIn("table_grid_unresolved", doc.pages[0].flags)
                self.assertNotIn("table_faint_sibling", tables[0].flags)
        _, _, cells = self.read(questionnaire(peer=True))
        self.assertEqual(cells, [[QUESTION], [HEADER, OTHER, QUESTION]])

    def test_only_an_uninterrupted_table_continues(self):
        first = (HEADER, OTHER, QUESTION)
        for before in ("", "פרק חדש", "זהו הסבר קצר על אופן הבדיקה."):
            with self.subTest(before=before):
                doc, tables, cells = self.read(questionnaire(first, top=670), questionnaire(top=90, before=before), join=True)
                self.assertEqual(cells, [list(first), [QUESTION]])
                self.assertEqual([b.page for b in tables], [0, 1])
                self.assertEqual(["table_continuation" in b.flags for b in tables], [not before] * 2)
                if before:
                    self.assertIn(before, [b.text for b in doc.blocks if b.kind == "text"])

    def test_callout_caption_and_crossing_text_stay_out(self):
        for row in ((QUESTION[0], "", ""), (QUESTION[0], "", "הערה"), ("כיצד נראה המדף?", "איור", "פרטים"),
                    ("מידע על המדף", "כן", ""), (QUESTION[0], "אל", ""), QUESTION):
            with self.subTest(row=row):
                doc, tables, _ = self.read(questionnaire((row,), crossing=row == QUESTION))
                self.assertFalse(tables)
                self.assertIn(row[0], doc.text)
