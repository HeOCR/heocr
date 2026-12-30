import unittest
from unittest.mock import patch

from PIL import Image, ImageDraw

import heocr
from heocr.ocr.tesseract import OcrLine
from heocr.pdf.image_labels import confirmed
from tests.synth.pdf import PdfPage, lines_block, make_pdf


def tab():
    image = Image.new("L", (300, 90), 110)
    draw = ImageDraw.Draw(image)
    for x in (89, 120, 151, 182):
        draw.rectangle((x, 30, x + 20, 36), fill=255)
        draw.rectangle((x + 14, 30, x + 20, 59), fill=255)
    return image


def page(images):
    return make_pdf([PdfPage(lines=lines_block(["הודעה לכל קוראי הספרייה", "הספרייה פתוחה בימי השבוע"]),
                             rasters=images)])


class ImageLabelTest(unittest.TestCase):
    def test_repeated_tabs_warn_at_their_places_but_a_lone_logo_does_not(self):
        images = [(370, y, 90, 27, tab()) for y in (480, 295)]
        single = heocr.extract(page(images[:1]), ocr=False)
        self.assertFalse(any(u.reason == "image_label_unread" for u in single.unread))
        doc = heocr.extract(page(images), ocr=False)
        notices = [u for u in doc.unread if u.reason == "image_label_unread"]
        self.assertEqual(len(notices), 2)
        self.assertEqual([round(u.bbox[0]) for u in notices], [370, 370])
        self.assertEqual(doc.text, single.text)

    def test_two_sizes_and_confident_words_required(self):
        good = OcrLine("פתיחה", [0, 0, 90, 27], [95])
        weak = OcrLine("פתיחה", [0, 0, 90, 27], [70])
        other = OcrLine("פתיח", [0, 0, 90, 27], [97])
        for second in (weak, other, None, good):
            with patch("heocr.pdf.image_labels.read_uncovered_band", side_effect=[good, second]):
                self.assertIs(confirmed(object(), tab(), 300, good.bbox), good if second == good else None)

    def test_wide_legend_reports_unresolved_association(self):
        image = Image.new("L", (1500, 60), 255)
        draw = ImageDraw.Draw(image)
        for x in (100, 500, 900):
            draw.rectangle((x, 8, x + 44, 52), fill=90)
            for i in range(6):
                draw.rectangle((x + 60 + 16 * i, 18, x + 67 + 16 * i, 40), fill=30)
        doc = heocr.extract(page([(60, 500, 450, 18, image)]), ocr=False)
        self.assertIn("image_label_unread", [u.reason for u in doc.unread])
