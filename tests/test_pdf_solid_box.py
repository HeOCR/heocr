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

    def test_ordinary_tags_do_not_switch_a_bar_off(self):
        for tag in ("/Artifact BMC", "/P << /MCID 0 >> BDC", "/Span BMC"):
            with self.subTest(tag=tag):
                doc = heocr.extract(notice(f"{tag} 0 g {BOX} EMC"), ocr=False)
                self.assertNotIn("ORCHID", doc.to_json())
                self.assertIn("garden", doc.text)

    def test_keep_type_under_an_optional_bar(self):
        for enabled in (False, True):
            paint = f"/Artifact BMC /OC /Switch BDC /Span BMC 0 g {BOX} EMC EMC EMC"
            doc = heocr.extract(notice(paint, layer=enabled), ocr=False)
            self.assertIn("ORCHID", doc.text)
            self.assertNotIn("text_under_box", doc.pages[0].flags)

    def test_follow_layer_frame_on_rotated_pages(self):
        for angle, turn in ((90, True), (90, False), (180, False), (270, False)):
            with self.subTest(angle=angle, turn=turn):
                doc = heocr.extract(notice("0 0 0 1 k " + BOX, rotate=angle, turn=turn), ocr=False)
                self.assertNotIn("ORCHID", doc.to_json())
                self.assertIn("garden", doc.text)
                self.assertEqual(doc.pages[0].signals["text_under_box"],
                                 [{"bbox": [30, 85, 215, 120], "omitted": 6, "partial": 0}])

    def test_only_final_solid_interiors_count(self):
        for later in ("0 G 20 140 m 230 140 l S", "0 g " + BOX):
            with self.subTest(later=later):
                doc = heocr.extract(notice(f"0 g {BOX} {later}"), ocr=False)
                self.assertNotIn("ORCHID", doc.to_json())
                self.assertEqual([b["omitted"] for b in doc.pages[0].signals["text_under_box"]], [6])

    def test_matching_black_type_painted_on_black(self):
        for tag in ("", "/P << /MCID 1 >> BDC", "/Artifact BMC"):
            with self.subTest(tag=tag):
                bar = f"{tag} 0 g {BOX}" + (" EMC" if tag else "")
                doc = heocr.extract(notice("", before=bar, only=True), ocr=False)
                self.assertNotIn("ORCHID", doc.to_json())
                self.assertEqual(doc.pages[0].signals["text_under_box"][0]["omitted"], 6)

    def test_matching_black_still_requires_the_whole_letter(self):
        for paint, omitted in (("50 130 15 35 re f", 1), ("54 130 11 35 re f", 0)):
            doc = heocr.extract(notice("", before="0 g " + paint, text="M"), ocr=False)
            self.assertEqual(doc.pages[0].signals["text_under_box"][0]["omitted"], omitted)
            self.assertEqual("M" in doc.text, not omitted)

    def test_clipping_the_type_cannot_expand_it(self):
        doc = heocr.extract(notice(clip="40 136 110 22 re"), ocr=False)
        self.assertNotIn("ORCHID", doc.to_json())

    def test_matching_clip_limits_the_box(self):
        bar = "/P BMC q 30.25 130 184.75 35 re W n 0 g " + BOX + " Q EMC"
        doc = heocr.extract(notice("", before=bar), ocr=False)
        self.assertNotIn("ORCHID", doc.to_json())
        self.assertEqual(doc.pages[0].signals["text_under_box"][0]["bbox"], [30.25, 85, 215, 120])
        # A crop through the text is not a rounding difference.
        cut = "q 30 130 28 35 re W n 0 g " + BOX + " Q"
        doc = heocr.extract(notice("", before=cut), ocr=False)
        self.assertIn("ORCHID", doc.text)

    def test_keep_visible_labels_and_uncertain_backgrounds(self):
        for background in ("0 g " + BOX + " 1 g", "0 g " + BOX + " 0.1 g", "1 g " + BOX + " 0 g",
                           "/OC /Switch BDC 0 g " + BOX + " EMC", "/Fade gs 0 g " + BOX):
            with self.subTest(background=background):
                doc = heocr.extract(notice("", before=background), ocr=False)
                self.assertIn("ORCHID", doc.text)
                self.assertNotIn("text_under_box", doc.pages[0].signals)

    def test_image_alone_is_not_a_cover(self):
        image = "185 0 0 35 30 130 cm BI /W 1 /H 1 /BPC 8 /CS /G ID \x00 EI"
        doc = heocr.extract(notice(image), ocr=False)
        self.assertIn("ORCHID", doc.text)
        self.assertNotIn("text_under_box", doc.pages[0].flags)

    def test_uncertain_cases(self):
        for paint in ("0.6 g " + BOX, "/Fade gs 1 g " + BOX, "/Mix gs 1 g " + BOX,
                      "30 130 20 35 re W n 1 g " + BOX, "30 130 185 35 re 35 132 80 28 re f*",
                      "1 g " + BOX + " 0 g 55 135 5 8 re f", "0 g " + BOX + " 1 g BT /F1 12 Tf 150 142 Td (New) Tj ET",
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

    def test_many_bars_are_reported_once_and_later_contrast_still_vetoes(self):
        doc = heocr.extract(bars(60, "half"), ocr=False)
        self.assertEqual([u.detail for u in doc.unread if u.reason == "text_under_box"],
                         ["60 letters under a solid box were left out. 60 partly covered letters were kept"])
        with pdf.PdfDocument(bars(200, "later")) as doc, closing(doc[0]) as page:
            text = page_text(page)
        self.assertEqual(len(text.solid_boxes), 199)
        self.assertEqual("".join(a.text for a in text.atoms if a.text.strip()), "MINT")
