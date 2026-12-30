"""Solid boxes over names inside a table cell's lines: the cell's text is read, and its words stay apart. All text is invented."""

import unittest
from types import SimpleNamespace
from unittest import mock

from PIL import Image, ImageDraw, ImageOps

import heocr
from heocr.ocr import crnn
from heocr.ocr.tesseract import OcrLine, OcrResult, OcrWord, Tesseract
from heocr.pdf import reader
from heocr.pdf.ocrtables import LINE_PSM
from tests import test_ocr_tables
from tests.test_ocr_tables import FAKE, LEVELS, scan, scanned_pdf


class EmptyLineReadingTest(test_ocr_tables.OcrTableTest):
    """A cell whose lines a box joins is read as one line, and Tesseract finds nothing in it."""

    def read(self, change=lambda result: result):
        real = Tesseract.recognize

        def recognize(engine, image, dpi=None, psm=None):
            result = real(engine, image, dpi=dpi, psm=psm)
            if any(line.text.strip() == "תפקיד" for line in result.lines):
                return OcrResult([]) if psm == LINE_PSM else change(result)
            return result

        with mock.patch.object(Tesseract, "recognize", recognize), mock.patch.object(Tesseract, "read_ahead", lambda *a: None):
            doc = heocr.extract(scanned_pdf(scan(LEVELS)), tesseract=FAKE, ocr_model="heb", check_numbers=False)
        cells = [cell for block in doc.blocks if block.kind == "table" for row in block.cells for cell in row]
        return cells[1]

    def test_the_cell_is_read_again_as_a_block(self) -> None:
        cell = self.read()
        self.assertEqual(cell.text, "תפקיד")
        self.assertIn("ocr_cell_block_retry", cell.flags)
        self.assertNotIn("ocr_empty_with_ink", cell.flags)

    def test_a_doubtful_block_reading_is_not_taken(self) -> None:
        def doubtful(result):
            return OcrResult([OcrLine(line.text, line.bbox, [5.0], words=[OcrWord(w.text, w.bbox, 5.0) for w in line.words]) for line in result.lines])

        cell = self.read(doubtful)
        self.assertEqual(cell.text, "")
        self.assertIn("ocr_empty_with_ink", cell.flags)

    def tick(self, wide, plain):
        """A cell that reads ``wide`` from a crop made wider and ``plain`` from the plain one."""
        real_crop, real, wider = reader.cell_crop, Tesseract.recognize, set()

        def crop(image, box, scale, whole=False):
            made = real_crop(image, box, scale)
            if whole:  # as if a letter at the edge had made every crop wider
                made = ImageOps.expand(made, 1, fill=255)
                wider.add(made.size)
            return made

        def recognize(engine, image, dpi=None, psm=None):
            result = real(engine, image, dpi=dpi, psm=psm)
            if any(line.text.strip() == "תפקיד" for line in result.lines):
                text = wide if image.size in wider else plain
                return OcrResult([OcrLine(text, [4, 4, 20, 20], [60.0], words=[OcrWord(text, [4, 4, 20, 20], 60.0)])] if text else [])
            return result

        with (mock.patch.object(reader, "cell_crop", crop), mock.patch.object(Tesseract, "recognize", recognize),
              mock.patch.object(Tesseract, "read_ahead", lambda *a: None)):
            doc = heocr.extract(scanned_pdf(scan(LEVELS)), tesseract=FAKE, ocr_model="heb", check_numbers=False)
        return [cell for block in doc.blocks if block.kind == "table" for row in block.cells for cell in row][1]

    def test_a_tick_only_the_plain_crop_reads_is_kept(self) -> None:
        cell = self.tick("", "√")
        self.assertEqual(cell.text, "√")
        self.assertNotIn("ocr_empty_with_ink", cell.flags)

    def test_signs_only_the_wider_crop_reads_are_not_taken(self) -> None:
        self.assertEqual(self.tick(".:", "").text, "")

    def test_a_letter_the_wider_crop_reads_is_taken(self) -> None:
        self.assertEqual(self.tick("ן", "ו").text, "ן")


# the table tests themselves are not run a second time from here
for name in [n for n in dir(test_ocr_tables.OcrTableTest) if n.startswith("test_")]:
    setattr(EmptyLineReadingTest, name, None)


class WordsApartTest(unittest.TestCase):
    def line(self, *, box=True, texts=("גינה", "פרח")):
        """Two words of a right-to-left line, 100 px apart or with a solid box between them."""
        image = Image.new("L", (400, 60), 255)
        draw = ImageDraw.Draw(image)
        draw.rectangle((260, 20, 380, 40), fill=90)
        draw.rectangle((20, 20, 140, 40), fill=90)
        if box:
            draw.rectangle((180, 0, 225, 59), fill=0)
        words = [OcrWord(texts[0], [260, 14, 380, 44], 90.0), OcrWord(texts[1], [20, 14, 140, 44], 90.0)]
        return image, OcrLine(" ".join(texts), [20, 14, 380, 44], [90.0, 90.0], words=words)

    def reread(self, image, line, text):
        reader = mock.Mock(spec=["read_many"])
        reader.read_many.side_effect = lambda crops, **_: [crnn.LineReading(text, confidence=95.0) for _ in crops]
        with mock.patch.object(crnn, "_unwritable_for", return_value=False):
            return crnn.reread_lines(SimpleNamespace(_crnn=reader, _deadline=None, _keep_points=False), image, [line])[0].text

    def test_words_with_a_box_between_them_stay_apart(self) -> None:
        self.assertEqual(self.reread(*self.line(), "גינהפרח"), "גינה פרח")

    def test_without_a_box_the_models_word_stays(self) -> None:
        self.assertEqual(self.reread(*self.line(box=False), "גינהפרח"), "גינהפרח")

    def test_another_reading_is_left_alone(self) -> None:
        self.assertEqual(self.reread(*self.line(), "גינה יפה"), "גינה יפה")

    def test_a_thin_ruling_is_no_box(self) -> None:
        image, _ = self.line(box=False)
        ImageDraw.Draw(image).rectangle((200, 0, 204, 59), fill=0)
        self.assertEqual(crnn._solid_boxes(image, [20, 14, 380, 44]), [])


if __name__ == "__main__":
    unittest.main()
