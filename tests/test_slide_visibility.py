"""Invented slides with background art, text boxes and pictures."""

import unittest

from tests.synth.pptx import Deck, Slide, group, para, shape
from tests.test_pptx import body, extract


class SlideVisibilityTest(unittest.TestCase):
    def test_narrow_heading_above_wide_body_on_backdrop(self):
        page = Slide([
            shape([], (0, 0, 720, 540)),
            shape([para("הוראות")], (250, 60, 140, 40)),
            shape([para("ציירו שני קווים"), para("חברו ביניהם")], (80, 150, 600, 200)),
            shape([para("סיום")], (230, 405, 160, 60)),
        ])
        doc = extract(Deck(slides=[page]))
        self.assertEqual(body(doc), ["הוראות", "ציירו שני קווים", "חברו ביניהם", "סיום"])
        for view in (doc.text, doc.markdown):
            self.assertLess(view.index("הוראות"), view.index("ציירו"))
            self.assertLess(view.index("חברו"), view.index("סיום"))

    def test_group_moves_as_a_unit_and_title_keeps_priority(self):
        page = Slide([
            shape([], (0, 0, 720, 540)),
            shape([para("פעילות")], (60, 175, 570, 120)),
            group([shape([para("קיץ")], (0, 0, 80, 30)), shape([para("חורף")], (90, 0, 80, 30))],
                  (150, 60, 200, 50), (0, 0, 170, 30)),
            shape([para("עונות")], (20, 400, 650, 50), ph="title"),
        ])
        self.assertEqual(body(extract(Deck(slides=[page]))), ["עונות", "חורף", "קיץ", "פעילות"])

    def test_separate_columns_keep_their_horizontal_order(self):
        page = Slide([
            shape([], (0, 0, 720, 540)),
            shape([para("שמאל")], (20, 40, 220, 100)),
            shape([para("ימין")], (410, 180, 220, 100)),
        ])
        self.assertEqual(body(extract(Deck(slides=[page]))), ["ימין", "שמאל"])
