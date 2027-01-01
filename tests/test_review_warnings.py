"""Only the review list changes. All the drawings and cell evidence stay."""

import io
import unittest
from unittest.mock import patch

from PIL import Image

import heocr
from heocr import review_warnings as review
from heocr.contract import Block, Cell, Document, Unread
from tests.synth.docx import Docx, image_run, para
from tests.synth.pptx import Deck, Slide, picture

REASON = "table_cell_not_a_number"


def table(rows, targets):
    doc = Document("0" * 64, 0, "pdf", "test")
    doc.blocks.append(Block("table", page=0, cells=rows))
    for r, c in targets:
        cell = rows[r][c]
        cell.flags.append(REASON)
        cell.bbox = [c, r, c + 1, r + 1]
        doc.unread.append(Unread("block", REASON, page=0, bbox=list(cell.bbox)))
    return doc


class Labels(unittest.TestCase):
    def test_repeated_subheadings_keep_the_cell_checks_and_the_amount_warning(self):
        rows = [[Cell("פריט"), Cell("אביב", 2), Cell("סתיו", 2)],
                [Cell("", flags=["merged_above"]), Cell("משקל"), Cell("עלות"), Cell("משקל"), Cell("עלות")],
                [Cell("סל"), Cell("20"), Cell("אב"), Cell("21"), Cell("70")]]
        doc = table(rows, [(1, 2), (1, 4), (2, 2)])
        before = doc.text, doc.markdown, doc.to_docx(), doc.to_xlsx(), doc.blocks[0].to_dict(0)
        with patch.object(review, "TABLE_LABELS", False):
            review.finish(doc)
        self.assertEqual(len(doc.unread), 3)
        review.finish(doc)
        self.assertEqual([u.bbox for u in doc.unread], [[2, 2, 3, 3]])
        self.assertEqual(before, (doc.text, doc.markdown, doc.to_docx(), doc.to_xlsx(), doc.blocks[0].to_dict(0)))

    def test_ambiguous_boxes_digits_and_body_repetitions_keep_the_notice(self):
        for sibling, shared in (("מידה | עלות", True), ("מידה 7", False), ("עלות", False)):
            rows = [[Cell("קבוצה", 2)], [Cell("מידה: עלות"), Cell(sibling)]]
            doc = table(rows, [(1, 0)])
            if shared:
                rows[1][1].bbox = rows[1][0].bbox
            review.finish(doc)
            self.assertEqual(len(doc.unread), 1)
        rows = [[Cell("סוג", 2)], [Cell("אב"), Cell("12")], [Cell("מידה: עלות"), Cell("מידה | עלות")]]
        doc = table(rows, [(2, 0)])
        review.finish(doc)
        self.assertEqual(len(doc.unread), 1)

    def test_lettered_index_only(self):
        for letters, span, left in (("אבג", 2, 1), ("אבד", 2, 4), ("אבג", 1, 4)):
            rows = [[Cell(t), Cell("תיאור", span), Cell("ו")] for t in "12" + letters]
            doc = table(rows, [(2, 0), (3, 0), (4, 0), (3, 2)])
            review.finish(doc)
            self.assertEqual(len(doc.unread), left)
            self.assertEqual(doc.unread[-1].bbox, [2, 3, 3, 4])


class Pictures(unittest.TestCase):
    def test_deck_locations_include_every_occurrence_and_restart_per_file(self):
        def slide(data):
            return Slide([picture("rIdP", (50, 200, 300, 100))], images={"rIdP": data})

        deck = Deck(slides=[slide(b"one"), slide(b"two"), slide(b"one")]).build()
        with patch.object(review, "GROUP_PICTURES", False):
            before = heocr.extract(deck, ocr=False)
        self.assertEqual(len(before.unread), 3)
        for _ in range(2):
            doc = heocr.extract(deck, ocr=False)
            self.assertEqual(len(doc.unread), 2)
            self.assertEqual(doc.unread[0].detail, "ocr turned off. See slide 1 (picture 1), slide 3 (picture 3)")
            self.assertEqual(doc.unread[1].detail, "ocr turned off")
            self.assertEqual((doc.text, doc.markdown), (before.text, before.markdown))
            self.assertEqual(heocr.validate(doc.to_dict()), [])

    def test_slide_crop_is_part_of_the_warning_even_without_ocr(self):
        def slide(rect):
            xml = picture("rIdP").replace("</p:blipFill>", rect + "</p:blipFill>")
            return Slide([xml], images={"rIdP": b"one"})

        rects = ['<a:srcRect l="50000"/>', '<a:srcRect r="50000"/>', '<a:srcRect l="50%"/>',
                 '', '<a:srcRect t="0"/>', '<a:srcRect l="bad"/>', '<a:srcRect l="bad"/>']
        deck = Deck(slides=[slide(rect) for rect in rects]).build()
        doc = heocr.extract(deck, ocr=False)
        self.assertEqual([u.detail for u in doc.unread], [
            "ocr turned off. See slide 1 (picture 1), slide 3 (picture 3)",
            "ocr turned off", "ocr turned off. See slide 4 (picture 4), slide 5 (picture 5)",
            "ocr turned off", "ocr turned off"])
        self.assertEqual(heocr.validate(doc.to_dict()), [])

    def test_word_reuses_one_part_with_distinct_visible_crops(self):
        def drawing(inset):
            return para(image_run(1).replace("</a:graphicData>", f'<a:srcRect {inset}/></a:graphicData>'))

        body = [drawing('t="25000"'), drawing('b="25000"'), drawing('t="25000"')]
        doc = heocr.extract(Docx(images=[b"same"], body=body).build(), ocr=False)
        self.assertEqual([u.detail for u in doc.unread],
                         ["ocr turned off. See picture 1, picture 3", "ocr turned off"])

    def test_vml_insets_and_empty_or_invalid_frames(self):
        from xml.etree.ElementTree import Element
        from heocr.docx.reader import _picture_crop

        self.assertEqual(_picture_crop(Element("image", cropleft="16384f"), vml=True), (.25, 0, 0, 0))
        self.assertEqual(_picture_crop(Element("image", cropleft="-.25"), vml=True), (0, 0, 0, 0))
        self.assertIsNone(_picture_crop(Element("srcRect", l="60000", r="50000")))
        self.assertIsNone(_picture_crop(Element("srcRect", t="NaN%")))

    def test_identical_picture_with_different_reports(self):
        doc = Document("0" * 64, 0, "docx", "test")
        for detail in ("one paragraph", "two paragraphs", "one paragraph"):
            doc._picture_count += 1
            review.picture(doc, Unread("block", "image_ocr_low_confidence", detail=detail), b"same", None)
        review.finish(doc)
        self.assertEqual([u.detail for u in doc.unread], ["one paragraph. See picture 1, picture 3", "two paragraphs"])

    def test_one_pixel_gif_and_a_nonuniform_small_image(self):
        for size in [(1, 1), (20, 4)]:
            buf = io.BytesIO()
            im = Image.new("L", size, 0)
            im.putpixel((0, 0), 80)
            im.save(buf, "GIF")
            self.assertEqual(review._empty(buf.getvalue(), "image_too_small"), size == (1, 1))

    def test_only_a_proven_empty_drawing(self):
        svg = b'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 80 20"></svg>'
        self.assertTrue(review._empty(svg, "image_format_not_supported"))
        self.assertFalse(review._empty(svg.replace(b"</", b"<text>x</text></"), "image_format_not_supported"))
        for ink in (False, True):
            im = Image.new("RGBA", (90, 70), (255, 255, 255, 0))
            if ink:
                im.putpixel((5, 10), (255, 255, 255, 220))
            buf = io.BytesIO()
            im.save(buf, "PNG")
            self.assertEqual(review._empty(buf.getvalue(), "image_blank"), not ink)
            self.assertFalse(review._empty(buf.getvalue(), "image_no_text_found"))
            doc = Document("0" * 64, 0, "html", "test")
            with patch.object(review, "BLANK_PICTURES", False):
                review.picture(doc, Unread("block", "image_blank"), buf.getvalue(), None)
            review.finish(doc)
            self.assertEqual(len(doc.unread), 1)
