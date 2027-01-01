"""Invented hanging references in the shared paragraph pass."""

import unittest

from heocr import paragraphs as layout
from tests.test_paragraphs import GARDEN, PITCH, RIGHT, block, make, paragraph


def entries(*, latin=False, source="text_layer", prefix="", hang=18):
    # A long entry with two continuations, then a pair of shorter entries.
    texts = [
        ["חורש, ר' (2014). שבילי היער המשתנים בעונות השנה וסימני",
         "הדרך לאורך הנחל, תצפיות מן הכרמל ומן ההרים שמעליו",
         "בימי החורף."],
        ["כרם, נ' (2017). מדריך לגידול פרחי בר בחצר קטנה גם",
         "בחודשי הקיץ."],
        ["דקל, ב' (2021). על בוסתנים וגינות ושיטות השקיה חדשות",
         "בצפון."],
    ]
    if latin:
        texts = [
            ["Ash, P. (2014). Changes in forest paths over time",
             "and the signs along the river, observations made in",
             "winter."],
            ["Pine, G. (2017). Growing wild flowers in a small",
             "garden."],
            ["Elm, L. (2021). Watering the orchards and gardens",
             "up north."],
        ]
    top = 100
    blocks = []
    for first, *rest in texts:
        lines = paragraph([prefix + first, *rest], top, right=RIGHT - hang, indent=-hang)
        if latin:
            lines = [(t, [800 - x1, y0, 800 - x0, y1]) for t, (x0, y0, x1, y1) in lines]
        b = block(lines, source=source)
        b.direction = "ltr" if latin else "rtl"
        blocks.append(b)
        top += len(lines) * PITCH + 6
    return blocks


class ReferencesTest(unittest.TestCase):
    def test_each_reference_is_one_paragraph(self) -> None:
        for latin in (False, True):
            for source in ("ocr", "text_layer"):
                with self.subTest(latin=latin, source=source):
                    blocks = entries(latin=latin, source=source)
                    if not latin:
                        blocks.insert(0, block(paragraph(GARDEN, 10), source=source))
                    original = [b.text for b in blocks]
                    expected = [t.split() for t in original]
                    doc = make(blocks)
                    self.assertEqual([b.text.split() for b, _ in layout.paragraphs(blocks)], expected)
                    self.assertEqual([t.split() for t in doc.text.strip().split("\n\n")], expected)
                    self.assertEqual([b.text for b in blocks], original)

    def test_leave_other_boundaries_alone(self) -> None:
        for prefix in ("1. ", "• ", "כתובת: ", "שבילי היער ....... ", "בין העצים רוח נושבת "):
            with self.subTest(prefix=prefix):
                self.check_unchanged(entries(prefix=prefix))
        self.check_unchanged(entries(hang=0))
        self.check_unchanged(entries()[:1])
        self.check_unchanged(entries()[1:2] + entries(hang=36)[2:])
        toc = entries()
        for b in toc:
            b.lines[-1].text += " .... 12"
            b.text += " .... 12"
        self.check_unchanged(toc)

    def check_unchanged(self, blocks) -> None:
        lines = layout._page_lines(blocks, {id(b): i for i, b in enumerate(blocks)}, None)
        layout._runs(lines)
        layout._measure(lines)
        before = ["break" if a.block == b.block else "keep" for a, b in zip(lines, lines[1:])]
        after = before.copy()
        layout._reference_breaks(lines, after)
        self.assertEqual(after, before)
