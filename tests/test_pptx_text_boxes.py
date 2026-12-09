import unittest

import heocr
from tests.synth.pptx import Deck, Slide, para, shape


def text_box(text, geometry, **kwargs):
    return shape([para(text)], geometry, **kwargs).replace("<p:cNvSpPr/>", '<p:cNvSpPr txBox="1"/>')


class PowerPointTextBoxesTest(unittest.TestCase):
    def test_separates_native_side_by_side_boxes_from_opening_shape(self):
        slide = Slide(shapes=[
            text_box("פתיחת השקף", (45, 30, 620, 45)),
            text_box("משבצת שמאלית", (50, 110, 280, 45)),
            text_box("משבצת ימנית", (375, 108, 280, 45)),
        ])
        data = Deck(slides=[slide], rtl=True).build()
        before = heocr.extract(data, ocr=False)
        after = heocr.extract(data, ocr=False, pptx_text_boxes=True)
        self.assertEqual([(b.text, b.role) for b in after.blocks], [
            ("פתיחת השקף", "body"),
            ("משבצת ימנית", "textbox"),
            ("משבצת שמאלית", "textbox"),
        ])
        self.assertEqual(after.text, before.text)
        self.assertEqual(after.markdown, before.markdown)
        self.assertEqual(heocr.validate(after.to_dict()), [])

    def test_stacked_overlapping_and_implicit_shapes_are_byte_identical(self):
        anchor = text_box("ראשון", (40, 110, 280, 45))
        others = [
            text_box("מוערם", (40, 190, 280, 45)),
            text_box("חופף", (260, 115, 280, 45)),
            text_box("מוסתר", (360, 115, 280, 45), hidden=True),
            shape([para("ללא תג")], (360, 115, 280, 45)),
        ]
        for other in others:
            with self.subTest(shape=other):
                data = Deck(slides=[Slide(shapes=[anchor, other])], rtl=True).build()
                before = heocr.extract(data, ocr=False)
                after = heocr.extract(data, ocr=False, pptx_text_boxes=True)
                self.assertEqual(before.to_json(), after.to_json())
