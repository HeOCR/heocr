"""Only text and Markdown omit paragraphs parked entirely outside a PowerPoint slide."""

import io
import unittest
import zipfile

import heocr
from tests.synth.pptx import Deck, Slide, group, para, shape, table


def flowing(text, box, *, rtl=False, align="l", anchor="t", wrap="none", fit="noAutofit", size=2400):
    paragraph = para(text, rtl=rtl).replace("<a:pPr", f'<a:pPr algn="{align}"')
    if size is not None:
        paragraph = paragraph.replace("<a:r>", f'<a:r><a:rPr sz="{size}"/>')
    body = f'<a:bodyPr wrap="{wrap}" anchor="{anchor}"><a:{fit}/></a:bodyPr>'
    return shape([paragraph], box).replace("<a:bodyPr/>", body)


def label(text, box, transform=""):
    xml = flowing(text, box, rtl=True, align="r", size=1000)
    return xml.replace("<a:xfrm>", f"<a:xfrm {transform}>", 1)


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
            shape([para("טיוטה"), para("עותק")], (1100, 80, 200, 90)).replace("<a:r>", '<a:r><a:rPr sz="1000"/>'),
            shape([para("נספח", bullet="•")], (725, 80, 200, 90)),
            label("מימין", (420, 80, 120, 40)), label("משמאל", (50, 80, 120, 40)),
            label("מערב", (-350, 200, 150, 30)), label("צפון", (10, -220, 150, 40)),
            label("דרום", (90, 750, 120, 30)), table([["מדף", "ארון"]]),
        )
        self.check_views(doc, ["טיוטה", "עותק", "מערב", "צפון", "דרום"], ["נספח", "מימין", "משמאל", "מדף", "ארון", "סיום"])
        self.assertLess(doc.text.index("מימין"), doc.text.index("משמאל"))
        self.assertIn("<!-- slide 2 -->", doc.markdown)
        self.assertEqual(next(b for b in doc.blocks if b.text == "נספח").label, "•")

    def test_partial_overlap_and_uncertain_geometry_stay(self):
        labels = ["מזרח", "מערב", "צפון", "דרום", "חסר", "שטוח", "סיבוב"]
        boxes = [(719.99, 40, 100, 40), (-99, 10, 100, 40), (20, -30, 100, 40),
                 (20, 539, 100, 40), None, (900, 10, 0, 10)]
        doc = self.read(*(label(t, b) for t, b in zip(labels, boxes)),
                        label("סיבוב", (240, 550, 160, 30), 'rot="5400000"'),
                        label("רחוק", (240, 800, 160, 30), 'rot="5400000"'))
        self.check_views(doc, ["רחוק"], labels)

    def test_diagonal_label_across_a_corner(self):
        # Both axis-aligned envelopes overlap the slide. Only one label does.
        doc = self.read(label("מחוץ", (655, -125, 350, 30), 'rot="2700000"'),
                        label("בפינה", (540, -15, 350, 30), 'rot="2700000"'))
        self.check_views(doc, ["מחוץ"], ["בפינה"])

    def test_transform_children_before_testing_visibility(self):
        pair = [label("חיצוני", (20, 40, 120, 40)), label("פנימי", (395, 40, 100, 40))]
        flipped = group(pair, (590, 15, 500, 120), (20, 40, 500, 120)).replace("<a:xfrm>", '<a:xfrm flipH="1">', 1)
        nested = group([group([label("מרוחק", (0, 0, 80, 40))], (80, 40, 100, 50), (0, 0, 80, 40))],
                       (-750, 200, 250, 125), (80, 40, 100, 50))
        rotated = group([label("גלוי", (0, 0, 50, 40))], (200, 550, 200, 40), (0, 0, 200, 40))
        rotated = rotated.replace("<a:xfrm>", '<a:xfrm rot="5400000">', 1)
        unknown = group([label("לא ידוע", (910, 0, 60, 30))], (10, 10, 10, 10), (0, 0, 0, 30))
        self.check_views(self.read(flipped, nested, rotated, unknown), ["חיצוני", "מרוחק"], ["פנימי", "גלוי", "לא ידוע"])

    def test_overflow_across_each_edge_in_both_directions(self):
        for rtl, words in ((False, "A garden grows here"), (True, "כאן צומחת גינה יפה")):
            # Horizontal overflow follows the alignment, even for the opposite
            # paragraph direction. Vertical overflow depends on the anchor.
            for edge, box, align, anchor, wrap in (
                ("left", (-45, 90, 40, 40), "l", "t", "none"),
                ("right", (725, 90, 40, 40), "r", "t", "none"),
                ("top", (80, -23, 75, 18), "ctr", "t", "square"),
                ("bottom", (80, 545, 75, 18), "ctr", "b", "square"),
            ):
                with self.subTest(edge=edge, rtl=rtl):
                    item = flowing(words, box, rtl=rtl, align=align, anchor=anchor, wrap=wrap)
                    self.check_views(self.read(item), [], [words])

    def test_automatic_sizing_and_unknown_metrics_stay(self):
        box = (730, 30, 35, 20)
        for fit in ("spAutoFit", "normAutofit"):
            with self.subTest(fit=fit):
                item = flowing("Growing label", box, align="ctr", fit=fit, size=3600)
                self.check_views(self.read(item), [], ["Growing label"])
        unknown = flowing("Inherited", (1300, 40, 40, 40), size=None)
        self.check_views(self.read(unknown), [], ["Inherited"])

    def test_rotated_overflow_and_distant_unclipped_text(self):
        # After turning, the long line runs down into the slide.
        turned = flowing("Down into view", (80, -48, 32, 20)).replace("<a:xfrm>", '<a:xfrm rot="5400000">')
        far = flowing("Far", (1100, 80, 80, 40), align="r")
        long = flowing("A line that reaches well beyond its narrow box", (1100, 80, 80, 40), align="r")
        self.check_views(self.read(turned, far, long), ["Far"], ["Down into view", "A line that reaches"])

    def test_clip_attributes_and_shrinking_groups_are_not_proof(self):
        # Some viewers still draw the unwrapped line across the left edge.
        line = flowing("Across the edge", (-45, 90, 40, 40))
        line = line.replace("<a:bodyPr ", '<a:bodyPr horzOverflow="clip" vertOverflow="clip" ')
        small = group([flowing("Wide words", (0, 0, 400, 40))], (-70, 80, 40, 40), (0, 0, 400, 40))
        self.check_views(self.read(line, small), [], ["Across the edge", "Wide words"])
