"""A code is not a character. A mark beside it may be one."""
import unittest
from unittest.mock import patch

from PIL import Image, ImageDraw

from heocr.ocr.qr_piece import text_pieces
from heocr.ocr.tesseract import OcrLine, OcrWord


def line(text, box):
    return OcrLine(text, box, words=[OcrWord(word, box, 80) for word in text.split()])


def example():
    import zxingcpp as zx

    code = zx.create_barcode("EXAMPLE", zx.BarcodeFormat.QRCode, "M")
    tile = Image.frombytes("L", (21, 21), bytes(code.to_image(with_quiet_zones=False)))
    image = Image.new("L", (700, 200), "white")
    image.paste(tile.resize((126, 126), Image.Resampling.NEAREST), (30, 30))
    return image, line("פרחי העונה בגן", [350, 65, 640, 95]), line("ו", [30, 30, 156, 156])


class TestQrPiece(unittest.TestCase):
    def test_code_at_either_end(self):
        image, text, code = example()
        for row in ([text, code], [code, text]):
            self.assertEqual(text_pieces(row, image), [text])
            self.assertEqual(len(row), 2)

    def test_no_punctuation_or_letter_filter(self):
        image, text, mark = example()
        blank = Image.new("L", image.size, "white")
        ImageDraw.Draw(blank).line((78, 33, 78, 155), fill=0, width=5)
        for reading in ("7", "א", "ה'", ".", "ַ", "*", "✓", "|"):
            mark.text = mark.words[0].text = reading
            row = [text, mark]
            self.assertIs(text_pieces(row, blank), row)

    def test_ink_just_outside_code(self):
        image, text, code = example()
        ImageDraw.Draw(image).rectangle((23, 70, 25, 75), fill=0)
        row = [text, code]
        self.assertIs(text_pieces(row, image), row)

    def test_keep_uncertain_rows(self):
        image, text, code = example()
        for row in ([code], [code, text, code], [code, line("עוד", text.bbox)],
                    [code, line(text.text, [160, 66, 460, 96])],
                    [text, line("א", [35, 33, 78, 82])]):
            self.assertIs(text_pieces(row, image), row)
        row = [text, code]
        with patch.dict("sys.modules", zxingcpp=None):
            self.assertIs(text_pieces(row, image), row)
        ImageDraw.Draw(image).rectangle((72, 72, 86, 86), fill=255)
        self.assertIs(text_pieces(row, image), row)
