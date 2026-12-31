import io
import unittest
from contextlib import closing
from unittest.mock import patch
from zipfile import ZipFile

import pypdfium2 as pdf

import heocr
from heocr.pdf.classify import object_stats
from heocr.pdf.reader import page_text
from tests.synth.solid_box import BOX, bars, booklet, notice


class SolidBox(unittest.TestCase):
    def test_both_colors_in_all_views(self):
        for color in ("0", "1"):
            for table in (False, True):
                with self.subTest(color=color, table=table):
                    doc = heocr.extract(notice(color + " g " + BOX, table=table), ocr=False)
                    for view in (doc.text, doc.markdown, doc.to_json()):
                        self.assertNotIn("ORCHID", view)
                        self.assertIn("765" if table else "garden", view)
                    if table:
                        self.assertTrue(any(b.kind == "table" for b in doc.blocks))
                    for data in (doc.to_docx(), doc.to_xlsx()):
                        with ZipFile(io.BytesIO(data)) as archive:
                            xml = b"".join(archive.read(n) for n in archive.namelist())
                            self.assertNotIn(b"ORCHID", xml)
                            if table:
                                self.assertIn(b"765", xml)
                    self.assertEqual(doc.pages[0].signals["text_under_box"],
                                     [{"bbox": [30, 85, 215, 120], "omitted": 6, "partial": 0}])
                    self.assertEqual([u.detail for u in doc.unread if u.reason == "text_under_box"],
                                     ["6 letters under a solid box were left out"])

    def test_two_boxes_one_notice_and_one_partial_letter(self):
        doc = heocr.extract(notice("0 g 46 130 9 35 re f 1 g 61 130 23 35 re f", text="A BC D"), ocr=False)
        self.assertEqual(doc.text.splitlines()[1].split(), ["A", "D"])
        self.assertEqual(len(doc.pages[0].signals["text_under_box"]), 2)
        notices = [u for u in doc.unread if u.reason == "text_under_box"]
        self.assertEqual(len(notices), 1)
        self.assertEqual(notices[0].detail, "2 letters under a solid box were left out. 1 partly covered letter was kept")

    def test_partial_only_stays(self):
        doc = heocr.extract(notice("0 g 45 130 10 35 re f"), ocr=False)
        self.assertIn("ORCHID", doc.text)
        self.assertIn("text_under_box", doc.pages[0].flags)
        self.assertIn("partly covered", doc.unread[0].detail)

    def test_no_drawing_and_no_opaque_box(self):
        for paint in ("", "0 g 30 100 185 25 re f", "1 g 30 130 185 35 re S"):
            doc = heocr.extract(notice(paint), ocr=False)
            self.assertIn("ORCHID", doc.text)
            self.assertNotIn("text_under_box", doc.pages[0].signals)

    def test_no_visible_letters_and_page_sized_form_clip(self):
        doc = heocr.extract(notice(only=True, form=True), ocr=False)
        self.assertFalse(doc.text.strip())
        self.assertNotIn("ORCHID", doc.to_json())
        self.assertEqual([u.reason for u in doc.unread], ["text_under_box"])

    def test_uncertain_cases(self):
        for paint in ("0.6 g " + BOX, "/Fade gs 1 g " + BOX, "/Mix gs 1 g " + BOX,
                      "30 130 20 35 re W n 1 g " + BOX, "30 130 185 35 re 35 132 80 28 re f*",
                      "1 g " + BOX + " 1 g 55 135 5 8 re f", "0 g " + BOX + " BT /F1 12 Tf 150 142 Td (New) Tj ET",
                      "1 g " + BOX + " q 10 0 0 10 50 140 cm BI /W 1 /H 1 /BPC 1 /IM true ID x EI Q"):
            with self.subTest(paint=paint):
                doc = heocr.extract(notice(paint), ocr=False)
                self.assertIn("ORCHID", doc.text)
                self.assertNotIn("text_under_box", doc.pages[0].flags)
        layer = heocr.extract(notice(mode=3), ocr=False)
        self.assertIn("ORCHID", layer.text)
        self.assertNotIn("text_under_box", layer.pages[0].flags)

    def test_hidden_folio_does_not_move_visible_folios_into_the_body(self):
        doc = heocr.extract(booklet(), ocr=False)
        self.assertEqual([b.text for b in doc.blocks if b.role == "footer"], ["20", "21", "22", "23", "24"])
        self.assertNotIn("25", [b.text for b in doc.blocks])
        self.assertEqual([p.index for p in doc.pages if "text_under_box" in p.flags], [5])
        for data in (booklet(offset=7), booklet(cover=False)):
            control = heocr.extract(data, ocr=False)
            self.assertNotIn("21", [b.text for b in control.blocks if b.role == "footer"])

    def test_many_bars(self):
        for count in (12, 60, 200):
            for style, omitted, partial, remaining in (
                ("word", 4, 0, ""), ("half", 1, 1, "INT"), ("line", 8, 0, ""), ("table", 4, 0, "MINT")
            ):
                with self.subTest(count=count, style=style), pdf.PdfDocument(bars(count, style)) as doc:
                    with closing(doc[0]) as page, patch.object(page, "render", wraps=page.render) as render:
                        text = page_text(page)
                    self.assertLess(render.call_count, count)
                    self.assertEqual(len(text.solid_boxes), count)
                    self.assertEqual([(b["omitted"], b["partial"]) for b in text.solid_boxes], [(omitted, partial)] * count)
                    self.assertEqual("".join(a.text for a in text.atoms if a.text.strip()), remaining * count)

    def test_many_backgrounds_do_not_render(self):
        for style in ("before", "paragraph", "gap"):
            with self.subTest(style=style), pdf.PdfDocument(bars(200, style)) as doc:
                with closing(doc[0]) as page, patch.object(page, "render", side_effect=AssertionError):
                    self.assertFalse(object_stats(page).possible_cover)
                    text = page_text(page)
                self.assertEqual(text.solid_boxes, [])
                word = "MINTLEAF" if style == "paragraph" else "MINT"
                self.assertEqual("".join(a.text for a in text.atoms if a.text.strip()), word * 200)

    def test_many_bars_are_reported_once_and_later_paint_still_vetoes(self):
        doc = heocr.extract(bars(60, "half"), ocr=False)
        self.assertEqual([u.detail for u in doc.unread if u.reason == "text_under_box"],
                         ["60 letters under a solid box were left out. 60 partly covered letters were kept"])
        with pdf.PdfDocument(bars(200, "later")) as doc, closing(doc[0]) as page:
            text = page_text(page)
        self.assertEqual(len(text.solid_boxes), 199)
        self.assertEqual("".join(a.text for a in text.atoms if a.text.strip()), "MINT")
