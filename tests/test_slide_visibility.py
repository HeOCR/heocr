"""Invented slides with background art, text boxes and pictures."""

import io
import unittest
from unittest import mock

from PIL import Image, ImageDraw

from heocr.ocr.tesseract import OcrLine, OcrResult
from tests.synth.pptx import Deck, Slide, group, para, picture, shape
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

    def test_picture_crop_keeps_visible_and_boundary_lines_from_the_same_reading(self):
        image = Image.new("L", (500, 300), 255)
        ImageDraw.Draw(image).rectangle([10, 10, 490, 290], fill=0)
        png = io.BytesIO()
        image.save(png, format="PNG")

        def pic(rect):
            return picture("rIdPic").replace("</p:blipFill>", f"<a:srcRect {rect}/></p:blipFill>")

        slides = [Slide([pic(rect)], images={"rIdPic": png.getvalue()}) for rect in (
            't="25%" l="20000" b="20000"', 'r="80%"', 'l="invalid"', 't="90000" b="20000"', 't="95000"',
        )]
        engine = mock.Mock(version="sample", lang="heb", psm=3, route=None)
        engine.recognize.return_value = OcrResult([
            OcrLine("כלים", [120, 10, 250, 35], [99]),
            OcrLine("צד", [15, 110, 80, 140], [98]),
            OcrLine("כותרת", [110, 72, 340, 100], [93]),
            OcrLine("תוכן", [115, 110, 310, 150], [95]),
            OcrLine("למטה", [130, 248, 300, 267], [97]),
        ])
        with mock.patch("heocr.docx.reader.engine_for", return_value=engine):
            doc = extract(Deck(slides=slides))
        self.assertEqual(body(doc, 1), ["כותרת\nתוכן"])
        self.assertEqual(doc.blocks[0].ocr["words"], 2)
        self.assertEqual(doc.blocks[0].ocr["mean_confidence"], 94)
        self.assertEqual(body(doc, 2), ["צד"])
        for slide in (3, 4):
            self.assertEqual(body(doc, slide), ["כלים\nצד\nכותרת\nתוכן\nלמטה"])
        self.assertFalse(any(b.text for b in doc.blocks if b.slide == 5))
        self.assertIn("image_no_text_found", [u.reason for u in doc.unread])
        self.assertEqual(engine.recognize.call_count, len(slides))

    def test_title_parked_above_layout_is_reported_but_not_printed(self):
        layout = shape([], (30, -100, 500, 30), ph="ctrTitle")
        inherited = shape([para("קישור פנימי")], ph="ctrTitle")
        on_edge = shape([para("כותרת בקצה")], (20, -10, 200, 50), ph="ctrTitle")
        slides = [
            Slide([inherited, shape([para("בוקר טוב")], (70, 100, 400, 70))], notes=[para("הערות")]),
            Slide([on_edge]),
        ]
        doc = extract(Deck(slides=slides, layout_shapes=[layout]))
        self.assertEqual(body(doc), ["בוקר טוב", "כותרת בקצה"])
        self.assertEqual([u.reason for u in doc.unread], ["off_slide_title"])
        for view in (doc.text, doc.markdown):
            self.assertNotIn("קישור פנימי", view)
            self.assertIn("הערות", view)

    def test_uncertain_or_rotated_layout_title_stays(self):
        title = shape([para("כותרת")], ph="title")
        layout = shape([], (30, -100, 500, 30), ph="title")
        for template in ([], [layout.replace("<a:xfrm>", '<a:xfrm rot="5400000">')],
                         [shape([], (30, -35, 500, 30), ph="title")]):
            doc = extract(Deck(slides=[Slide([title])], layout_shapes=template))
            self.assertEqual(body(doc), ["כותרת"])
