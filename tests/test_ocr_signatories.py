"""Paired names and offices on scanned pages. All text is invented."""

import copy
from io import BytesIO
import unittest
from unittest import mock

from PIL import Image, ImageDraw

import heocr
from heocr.ocr.signatories import order_signatories
from heocr.ocr.tesseract import OcrResult
from heocr.pdf import reader
from tests.test_ocr_beside import line, texts


def signature_rows():
    names = line("ליה נווה אדם ורדי", 950, 580, gaps=((2, 150),))
    offices = line("מנהלת המחלקה ראש הוועדה", 950, 610, gaps=((2, 150),))
    return names, offices


class SignatoriesTest(unittest.TestCase):
    def test_each_office_stays_with_the_name_above_it(self):
        names, offices = signature_rows()
        ordered = order_signatories([names, offices], 1200)
        self.assertEqual(texts(ordered), ["ליה נווה", "מנהלת המחלקה", "אדם ורדי", "ראש הוועדה"])
        self.assertEqual(ordered[0].paragraph, ordered[1].paragraph)
        self.assertEqual(ordered[2].paragraph, ordered[3].paragraph)
        self.assertNotEqual(ordered[0].paragraph, ordered[2].paragraph)
        self.assertCountEqual([id(w) for row in ordered for w in row.words],
                              [id(w) for row in (names, offices) for w in row.words])
        self.assertIsNone(order_signatories(ordered, 1200))

    def test_table_headings_prose_and_misaligned_roles_keep_their_order(self):
        names, offices = signature_rows()
        no_gap = line(offices.text, 950, 610)
        table = line("מחיר בשקלים סכום לתשלום", 950, 610, gaps=((2, 150),))
        shifted = line(offices.text, 830, 610, gaps=((2, 150),))
        one_office = line("מנהלת המחלקה כתובת למשלוח", 950, 610, gaps=((2, 150),))
        for row in (no_gap, table, shifted, one_office):
            with self.subTest(row=row.text, box=row.bbox):
                self.assertIsNone(order_signatories([names, row], 1200))

    def test_three_printed_signature_captions_confirm_the_columns(self):
        names = line("ליה נווה אדם ורדי נטע צור", 1050, 580, gaps=((2, 145), (4, 145)))
        roles = line("חתימת המשכיר חתימת השוכר חתימת העדה", 1050, 610, gaps=((2, 145), (4, 145)))
        ordered = order_signatories([names, roles], 1200, captions_only=True)
        self.assertEqual(texts(ordered), ["ליה נווה", "חתימת המשכיר", "אדם ורדי",
                                          "חתימת השוכר", "נטע צור", "חתימת העדה"])
        other = line("חתימת המשכיר חתימת השוכר כתובת למשלוח", 1050, 610, gaps=((2, 145), (4, 145)))
        self.assertIsNone(order_signatories([names, other], 1200, captions_only=True))
        lone = [line("ליה נווה", 1050, 580), line("חתימת המשכיר", 1050, 610)]
        self.assertIsNone(order_signatories(lone, 1200, captions_only=True))

    def test_printed_captions_allow_a_single_token_name_read(self):
        names = line("ליהנווה אדם ורדי", 950, 580, gaps=((1, 190),))
        roles = line("חתימת המשכירה חתימת השוכר", 950, 610, gaps=((2, 150),))
        self.assertEqual(texts(order_signatories([names, roles], 1200, captions_only=True)),
                         ["ליהנווה", "חתימת המשכירה", "אדם ורדי", "חתימת השוכר"])

    def test_scan_route_outputs_one_paragraph_per_signer(self):
        lines = [line("הוועדה סיימה את בדיקת הטפסים ומסרה הודעה", 950, 420), *signature_rows()]
        page = Image.new("L", (1200, 1500), 255)
        draw = ImageDraw.Draw(page)
        for row in lines:
            for word in row.words:
                x, y, _, _ = word.bbox
                for j in range(5):
                    draw.rectangle((x + 7 * j, y, x + 7 * j + 4, y + 15), fill=35)
        data = BytesIO()
        page.save(data, "PNG", dpi=(200, 200))
        engine = mock.Mock(version="fixture-ocr", lang="heb", route=None)
        engine.recognize.side_effect = lambda *a, **kw: OcrResult(copy.deepcopy(lines))
        with mock.patch.object(reader, "engine_for", return_value=engine):
            doc = heocr.extract(data.getvalue(), check_numbers=False, ocr_try_turns=False, ocr_photo_pieces=False)
        self.assertEqual([block.text for block in doc.blocks][-2:],
                         ["ליה נווה\nמנהלת המחלקה", "אדם ורדי\nראש הוועדה"])
        self.assertIn("reading_order_ocr_signatories", doc.pages[0].flags)
        self.assertEqual(heocr.validate(doc.to_dict()), [])
