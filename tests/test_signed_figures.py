"""A plus, a minus or a "±" before one figure is told by its ink, and the model reads the figure without it (heocr#397).

The lines are drawn: an invented reading of a thermometer in Pillow's own font, and marks made of bars."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock

from PIL import Image, ImageDraw, ImageFilter, ImageFont

from heocr.contract import Block, Line
from heocr.ocr.crnn import LineReading, read_page_lines, signed_figures
from heocr.ocr.plusminus import leading_sign, sign_shape

PAPER = 245
# A star as Times prints it at a small size: as high on the line as a plus, with two wide places and a narrow middle.
STAR = (".....##.....", ".....##.....", ".....##.....", ".##..##..##.", "####.##.####", ".##########.", "....####....",
        "....####....", ".##########.", "####.##.####", ".##..##..##.", ".....##.....", ".....##.....", ".....##.....")


def drawn(sign: str, figure: str = "17", gap: int = 5, soft: float = 0.6) -> Image.Image:
    """``sign`` made of bars before ``figure``, on a line 36 pixels high."""
    image = Image.new("L", (190, 36), PAPER)
    draw, x = ImageDraw.Draw(image), 6
    size, middle = 18, 18
    if sign in ("+", "±"):
        draw.rectangle((x, middle - 1, x + size, middle + 1), fill=40)
        draw.rectangle((x + size // 2 - 1, middle - size // 2, x + size // 2 + 1, middle + size // 2), fill=40)
    if sign == "±":
        draw.rectangle((x, middle + size // 2 - 1, x + size, middle + size // 2 + 1), fill=40)
    if sign in ("-", "—"):
        size = 10 if sign == "-" else 34
        draw.rectangle((x, middle - 1, x + size, middle + 1), fill=40)
    if sign == "*":
        size = len(STAR[0])
        for y, row in enumerate(STAR):
            for k, dot in enumerate(row):
                if dot == "#":
                    image.putpixel((x + k, middle - len(STAR) // 2 + y), 40)
    if sign == "-+":
        draw.rectangle((x, middle - 1, x + 9, middle + 1), fill=40)
        x += 14
        draw.rectangle((x, middle - 1, x + size, middle + 1), fill=40)
        draw.rectangle((x + size // 2 - 1, middle - size // 2, x + size // 2 + 1, middle + size // 2), fill=40)
    font = ImageFont.load_default(34)
    left, top, _, bottom = font.getbbox("17")
    draw.text(((x + size + gap if sign else x) - left, middle - (top + bottom) / 2), figure, font=font, fill=40)
    return image.filter(ImageFilter.GaussianBlur(soft))


def reader(*readings):
    made = Mock(sha256="0" * 64, version="test", alphabet=tuple("אבגד0123456789.,:/-+±% °C"))
    made.read_many.side_effect = [[reading and LineReading(reading, (("17", 0.97),), confidence=0.98) for reading in batch] for batch in readings]
    return made


class LeadingSignTest(unittest.TestCase):
    def test_each_sign_has_its_shape(self):
        for sign in "+-±":
            for soft in (0.0, 0.6, 1.0):
                with self.subTest(sign=sign, soft=soft):
                    self.assertEqual((leading_sign(drawn(sign, soft=soft)) or "?")[0], sign)

    def test_other_marks_are_no_sign(self):
        for image in (drawn(""), drawn("*"), drawn("—"), drawn("+", gap=60), drawn("-", gap=30), Image.new("L", (80, 30), 255), Image.new("L", (0, 0))):
            self.assertIsNone(leading_sign(image))

    def test_a_star_and_a_double_sign_are_no_sign(self):
        for mark in ("*", "-+"):
            for soft in (0.0, 0.6):
                with self.subTest(mark=mark, soft=soft):
                    self.assertIsNone(leading_sign(drawn(mark, "2.5", soft=soft)))
                    model = reader(["2.5"])
                    self.assertEqual(signed_figures(model, [drawn(mark, "2.5", soft=soft)], [f"{mark}2.5"]), {})
                    model.read_many.assert_not_called()

    def test_a_plus_over_a_bar_is_not_a_plus_in_a_table_cell(self):
        self.assertEqual(sign_shape(drawn("+")), "+")
        self.assertIsNone(sign_shape(drawn("±")))


class SignedFiguresTest(unittest.TestCase):
    def one(self, sign, reading, text="1790", **kinds):
        found = signed_figures(reader([reading]), [drawn(sign, **kinds)], [text])
        return found[0].text if found else None

    def test_the_sign_is_the_inks_and_the_figure_the_models(self):
        for sign, reading, text in (("+", "17°C", "+17°C"), ("-", "17°C", "-17°C"), ("+", "1.25", "+1.25"), ("-", "17%", "-17%"), ("±", "17", "±17")):
            with self.subTest(text):
                self.assertEqual(self.one(sign, reading), text)
        self.assertEqual(self.one("±", "0.4", gap=14), "± 0.4")

    def test_what_is_left_alone(self):
        for sign, reading in (("+", "17"), ("-", "17"), ("+", None), ("+", "17°C 4"), ("+", "דירה 17"), ("+", ""), ("", "17°C")):
            with self.subTest(sign=sign, reading=reading):
                self.assertIsNone(self.one(sign, reading))
        wide = Image.new("L", (900, 36), PAPER)
        wide.paste(drawn("+"), (0, 0))
        self.assertEqual(signed_figures(reader(), [wide], ["1790"]), {})

    def test_the_model_sees_the_figure_without_the_sign(self):
        model = reader(["17°C"])
        signed_figures(model, [drawn("+")], ["1790"])
        (image,), _ = model.read_many.call_args
        self.assertIsNone(leading_sign(image[0]))
        self.assertLess(image[0].width, drawn("+").width)

    def page(self, first, second, text, sign="+", inserted=False):
        """A page of one line: ``text`` is Tesseract's, ``first`` the model's reading of it and ``second`` of the figure alone."""
        line = Line(text, [0, 0, 190, 36], _words=((text, 60.0),), _inserted=inserted)
        block = Block("text", text, page=0, bbox=line.bbox, lines=[line], source="ocr", ocr={"engine": "tesseract"})
        read_page_lines(SimpleNamespace(_crnn=reader([first], [second]), _deadline=None, _keep_points=False, unread=[], options={}), [block], drawn(sign), 1.0)
        return block

    def test_a_refused_line_gets_its_sign_and_figure(self):
        block = self.page(None, "17°C", "1790")
        self.assertEqual((block.text, block.flags), ("+17°C", ["number_readers_differ"]))
        self.assertEqual([(entry["first"], entry["second"]) for entry in block.checks["number_readings"]], [("1790", "+17")])

    def test_a_plus_read_as_a_minus_is_put_right(self):
        block = self.page("-17°C", "17°C", "170")
        self.assertEqual(block.text, "+17°C")
        self.assertIn("number_readers_differ", block.flags)

    def test_an_unsure_figure_changes_nothing(self):
        block = self.page(None, None, "1790")
        self.assertEqual((block.text, block.flags), ("1790", ["crnn_low_confidence"]))
        self.assertEqual(self.page(None, "17°C", "1790", inserted=True).text, "1790")


if __name__ == "__main__":
    unittest.main()
