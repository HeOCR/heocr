"""Only text and Markdown omit paragraphs parked entirely outside a PowerPoint slide."""

import io
import unittest
import zipfile

import heocr
from tests.synth.pptx import Deck, Slide, group, para, shape, table


def label(text, box, transform=""):
    return shape([para(text)], box).replace("<a:xfrm>", f"<a:xfrm {transform}>", 1)


class OffSlide(unittest.TestCase):
    def read(self, *items):
        doc = heocr.extract(Deck([Slide(list(items)), Slide([label("סיום", (20, 30, 120, 40))])]).build())
        self.assertEqual([], heocr.validate(doc.to_dict()))
        return doc

    def check_views(self, doc, outside, kept):
        blocks = doc.to_dict()["blocks"]
        self.assertEqual({b["text"] for b in blocks if "off_slide" in b.get("flags", [])}, set(outside))
        for view in (doc.text, doc.markdown):
            for word in outside:
                self.assertNotIn(word, view)
            for word in kept:
                self.assertIn(word, view)
        with zipfile.ZipFile(io.BytesIO(doc.to_docx())) as data:
            xml = data.read("word/document.xml").decode()
            for word in outside:
                self.assertIn(word, xml)

    def test_keep_the_record_and_visible_order(self):
        doc = self.read(
            shape([para("טיוטה"), para("נספח", bullet="•")], (725, 80, 200, 90)),
            label("מימין", (420, 80, 120, 40)), label("משמאל", (50, 80, 120, 40)),
            label("מערב", (-150, 200, 150, 30)), label("צפון", (10, -100, 150, 40)),
            label("דרום", (90, 540, 120, 30)), table([["מדף", "ארון"]]),
        )
        self.check_views(doc, ["טיוטה", "נספח", "מערב", "צפון", "דרום"], ["מימין", "משמאל", "מדף", "ארון", "סיום"])
        self.assertLess(doc.text.index("מימין"), doc.text.index("משמאל"))
        self.assertIn("<!-- slide 2 -->", doc.markdown)
        self.assertEqual(next(b for b in doc.blocks if b.text == "נספח").label, "•")

    def test_partial_overlap_and_uncertain_geometry_stay(self):
        labels = ["מזרח", "מערב", "צפון", "דרום", "חסר", "שטוח", "סיבוב"]
        boxes = [(719.99, 40, 100, 40), (-99, 10, 100, 40), (20, -30, 100, 40),
                 (20, 539, 100, 40), None, (900, 10, 0, 10)]
        doc = self.read(*(label(t, b) for t, b in zip(labels, boxes)),
                        label("סיבוב", (240, 550, 160, 30), 'rot="5400000"'),
                        label("רחוק", (240, 680, 160, 30), 'rot="5400000"'))
        self.check_views(doc, ["רחוק"], labels)

    def test_diagonal_label_across_a_corner(self):
        # Both axis-aligned envelopes overlap the slide. Only one label does.
        doc = self.read(label("מחוץ", (700, -40, 100, 20), 'rot="2700000"'),
                        label("בפינה", (675, -15, 100, 20), 'rot="2700000"'))
        self.check_views(doc, ["מחוץ"], ["בפינה"])

    def test_transform_children_before_testing_visibility(self):
        pair = [label("חיצוני", (20, 40, 120, 40)), label("פנימי", (395, 40, 100, 40))]
        flipped = group(pair, (590, 15, 250, 60), (20, 40, 500, 120)).replace("<a:xfrm>", '<a:xfrm flipH="1">', 1)
        nested = group([group([label("מרוחק", (0, 0, 80, 40))], (80, 40, 100, 50), (0, 0, 80, 40))],
                       (-325, 200, 250, 125), (80, 40, 100, 50))
        rotated = group([label("גלוי", (0, 0, 50, 40))], (200, 550, 200, 40), (0, 0, 200, 40))
        rotated = rotated.replace("<a:xfrm>", '<a:xfrm rot="5400000">', 1)
        unknown = group([label("לא ידוע", (910, 0, 60, 30))], (10, 10, 10, 10), (0, 0, 0, 30))
        self.check_views(self.read(flipped, nested, rotated, unknown), ["חיצוני", "מרוחק"], ["פנימי", "גלוי", "לא ידוע"])
