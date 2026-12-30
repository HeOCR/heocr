"""Only borrow a confident line from the picture pass after every route has finished."""
import unittest
from unittest.mock import patch

from heocr.contract import Block, Document, Line, Page, Unread
from heocr.pdf import reader


def piece(text, confidence, key="mean_confidence"):
    box = [10, 70, 80, 80]
    return Block(kind="text", text=text, source="ocr", page=1, bbox=box,
                 lines=[Line(text, box)], ocr={key: confidence}, flags=["ocr_photo_pieces"])


class PictureCaption(unittest.TestCase):
    def read(self, blocks, *, ordinary=None, later=None):
        doc = Document("a" * 64, 0, "image", "image", _photo=True)
        previous = Unread(scope="page", reason="ocr_found_no_text", page=0)
        doc.unread.append(previous)
        doc.pages.append(Page(0, 100, 100, "T5", "ocr"))
        doc.blocks.append(Block(kind="text", text="קודם", page=0))

        def pieces(*args, **kwargs):
            doc.blocks.extend(blocks)
            doc.pages.append(Page(1, 100, 100, "T5", "ocr", flags=["ocr_photo_pieces"]))
            return 35, None

        def whole(*args, **kwargs):
            page = Page(1, 100, 100, "T5", "ocr")
            doc.pages.append(page)
            if ordinary:
                doc.blocks.append(ordinary)
                return
            page.flags.append("ocr_found_no_text")
            page.coverage.update(chars_ocr=0, ink_outside_ocr_share=1, status="unread")
            doc.unread.append(Unread(scope="page", reason="ocr_found_no_text", page=1))

        def route(*args, **kwargs):
            reader._ocr_page_as_found(*args, turn=None, **kwargs)
            if later:
                doc.blocks.append(later)

        with (patch.object(reader, "_reads_photos", return_value=True),
              patch.object(reader, "_ocr_page_routed", route),
              patch.object(reader, "_ocr_photo_pieces", pieces),
              patch.object(reader, "_ocr_page_ordinary", whole)):
            reader._ocr_page(doc, 1, None, 100, 100, "T5", {}, reader.PageText(), [], None)
        self.assertIs(doc.unread[0], previous)
        self.assertEqual(doc.blocks[0].text, "קודם")
        return doc

    def test_keeps_only_the_caption_and_reports_partial_coverage(self):
        for key in ("mean_confidence", "layout_confidence"):
            caption = piece("האור בים", reader.PIECES_MIN_CONFIDENCE, key)
            doc = self.read([piece("בד", 11), caption, piece("5", 90)])
            self.assertEqual(doc.blocks[1:], [caption])
            page = doc.pages[-1]
            self.assertIn("ocr_caption_recovered", page.flags)
            self.assertNotIn("ocr_found_no_text", page.flags)
            self.assertEqual(page.coverage, {"chars_ocr": 7, "status": "partial"})
            self.assertEqual([u.reason for u in doc.unread[1:]], ["ocr_short_for_ink"])

    def test_rejects_noise_and_blocks_without_a_line_score(self):
        group = piece("רחש", 90)
        group.lines.append(Line("ליד", group.bbox))
        doc = self.read([group, piece("א", 95), piece("ענן", 22), piece("ציור", None)])
        self.assertEqual(len(doc.blocks), 1)
        self.assertEqual(doc.pages[-1].flags, ["ocr_found_no_text"])

    def test_ordinary_or_later_reading_wins(self):
        for where in ("ordinary", "later"):
            found = piece("גשר", 88)
            doc = self.read([piece("הר", 80)], **{where: found})
            self.assertEqual(doc.blocks[1:], [found])
            self.assertNotIn("ocr_caption_recovered", doc.pages[-1].flags)
