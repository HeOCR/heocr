"""The sign of a figure in a table cell, told by its ink (heocr.ocr.plusminus).

The cells are drawn: digits are tall open boxes, a plus is a cross, a minus a bar, a decimal point a small square. They
stand for a cell cut from a 300 dpi scan, ruling lines on its edges included.
"""

import unittest

from PIL import Image, ImageDraw, ImageFilter

from heocr.ocr.plusminus import figure_sign, logical_order, number_value, sign_shape, with_sign


def cell(sign: str = "", side: str = "trail", digits: int = 3, height: int = 36, soft: float = 0.0, faint: bool = False,
         ruled: bool = True) -> Image.Image:
    """A cell with ``digits`` digits, a point after the first, and ``sign`` on ``side``."""
    ink = 120 if faint else 0
    width = 60 + digits * (height * 2 // 3 + 6) + 3 * height
    image = Image.new("L", (width, height * 3), 245 if faint else 255)
    draw = ImageDraw.Draw(image)
    top, x = height, 30
    stroke = max(3, height // 9)

    def mark():
        nonlocal x
        size = height * 2 // 3
        if sign == "+":
            draw.rectangle((x, top + height // 2 - stroke // 2, x + size, top + height // 2 + stroke // 2), fill=ink)
            draw.rectangle((x + size // 2 - stroke // 2, top + height // 6, x + size // 2 + stroke // 2, top + height * 5 // 6), fill=ink)
        elif sign == "-":
            draw.rectangle((x, top + height // 2 - stroke // 2, x + size, top + height // 2 + stroke // 2), fill=ink)
        x += size + 8

    if sign and side == "lead":
        mark()
    for i in range(digits):
        draw.rectangle((x, top, x + height * 2 // 3, top + height), outline=ink, width=stroke)
        x += height * 2 // 3 + 6
        if i == 0:
            draw.rectangle((x, top + height - stroke, x + stroke, top + height), fill=ink)
            x += stroke + 6
    if sign and side == "trail":
        mark()
    if ruled:
        draw.rectangle((0, 0, image.width - 1, image.height - 1), outline=ink, width=3)
    if soft:
        image = image.filter(ImageFilter.GaussianBlur(soft))
    return image


class SignShapeTest(unittest.TestCase):
    def test_a_plus_and_a_minus_on_either_side(self):
        for side in ("lead", "trail"):
            with self.subTest(side=side):
                self.assertEqual(sign_shape(cell("+", side)), "+")
                self.assertEqual(sign_shape(cell("-", side)), "-")

    def test_soft_and_faint_scans_keep_the_shape(self):
        for soft, faint in ((1.2, False), (1.5, True), (0.0, True)):
            with self.subTest(soft=soft, faint=faint):
                self.assertEqual(sign_shape(cell("+", soft=soft, faint=faint)), "+")
                self.assertEqual(sign_shape(cell("-", soft=soft, faint=faint)), "-")

    def test_small_and_large_print(self):
        for height in (20, 28, 60):
            with self.subTest(height=height):
                self.assertEqual(sign_shape(cell("+", height=height)), "+")
                self.assertEqual(sign_shape(cell("-", height=height)), "-")

    def test_no_sign_and_the_decimal_point_are_no_answer(self):
        self.assertIsNone(sign_shape(cell("")))
        self.assertIsNone(sign_shape(cell("", digits=1)))

    def test_rulings_on_the_edge_are_not_marks(self):
        self.assertIsNone(sign_shape(cell("", ruled=True)))
        self.assertEqual(sign_shape(cell("+", ruled=False)), "+")

    def test_a_ruling_inside_the_crop_is_not_a_digit(self):
        image = cell("+", ruled=False)
        draw = ImageDraw.Draw(image)
        draw.rectangle((8, 4, 11, image.height - 5), fill=0)
        draw.rectangle((image.width - 12, 4, image.width - 9, image.height - 5), fill=0)
        self.assertEqual(sign_shape(image), "+")

    def test_a_blank_cell_is_no_answer(self):
        self.assertIsNone(sign_shape(Image.new("L", (80, 40), 255)))
        self.assertIsNone(sign_shape(Image.new("L", (0, 0), 255)))


class FigureSignTest(unittest.TestCase):
    def test_the_sign_and_its_side(self):
        self.assertEqual(figure_sign("2.25+"), ("+", "2.25", "trail"))
        self.assertEqual(figure_sign("-2.25"), ("-", "2.25", "lead"))
        self.assertEqual(figure_sign(" 160 "), ("", "160", ""))
        self.assertEqual(figure_sign("−1.50"), ("-", "1.50", "lead"))

    def test_other_cells_are_not_checked(self):
        for text in ("עין", "+2.25 -1.50", "+-2", "2.25 מ\"מ", ""):
            with self.subTest(text=text):
                self.assertIsNone(figure_sign(text))

    def test_write_the_sign_before_the_value(self):
        self.assertEqual(with_sign("-2.25", "+"), "+2.25")
        self.assertEqual(with_sign("2.25-", "+"), "+2.25")
        self.assertEqual(with_sign("2.25", "-"), "-2.25")
        self.assertEqual(with_sign("עין", "+"), "עין")
        self.assertEqual(number_value("2.25%-"), {"sign": "-", "digits": "2.25", "unit": "%"})

    def test_reordering_is_local_to_a_signed_number(self):
        text = "ערך 2.25+ ושינוי 3.50− ועבור A+ ו-12-15 ובתרגיל 8- 3"
        expected = "ערך +2.25 ושינוי −3.50 ועבור A+ ו-12-15 ובתרגיל 8- 3"
        self.assertEqual(logical_order(text, rtl=True), expected)
        self.assertEqual(logical_order(expected, rtl=True), expected)
        self.assertEqual(logical_order(text, rtl=False), text)
        ambiguous = "טלפון 0501234567- כותרת 30,000- נוסחה 1+(א) מזהה 3₪-₪א"
        self.assertEqual(logical_order(ambiguous, rtl=True), ambiguous)
        self.assertEqual(logical_order("שינוי 7%-", rtl=True), "שינוי -7%")

    def test_a_number_after_a_latin_word_keeps_its_trailing_sign(self):
        # After a Latin letter the number belongs to its left-to-right run, which is shown as it is stored.
        for text in ("נדרש Python 3.10+ להתקנה", "C++ 1.5+", "גרסה 2.5+ או Java 11.0+"):
            with self.subTest(text=text):
                expected = text.replace("גרסה 2.5+", "גרסה +2.5")
                self.assertEqual(logical_order(text, rtl=True), expected)


def readings(*texts):
    models = ("heb", "crnn", "eng")
    return [{"model": model, "text": text, "confidence": None} for model, text in zip(models, texts)]


class CellSignTest(unittest.TestCase):
    """An eye prescription's "+2.25": the line reader read "-2.25", Tesseract no sign, the number model "2.20+"."""

    def test_the_ink_settles_a_sign_the_readings_disagree_on(self):
        from heocr.pdf.reader import _cell_sign

        flags = []
        text, kept = _cell_sign("-2.25", readings("2.25", "-2.25", "2.20+"), cell("+"), flags)
        self.assertEqual(text, "+2.25")
        self.assertEqual(flags, ["table_cell_sign_checked"])
        self.assertEqual([r["text"] for r in kept], ["2.25", "-2.25", "2.20+"])

    def test_the_sign_is_not_certified_after_the_value_changes(self):
        from heocr.pdf.reader import _cell_sign

        flags = []
        raw = readings("+12.75", "412.75", "+412.75")
        text, kept = _cell_sign("+412.75", raw, cell("+"), flags)
        self.assertEqual(text, "+412.75")
        self.assertEqual(flags, ["table_cell_sign_unconfirmed"])
        self.assertEqual(kept, raw)

    def test_an_unsigned_reread_cannot_erase_the_first_reading_s_minus(self):
        from heocr.ocr.signs import keep
        from heocr.ocr.tesseract import OcrWord

        first = [OcrWord("-7.25", [0, 0, 80, 20], 92)]
        self.assertEqual(keep(first, "7.25"), "-7.25")
        self.assertEqual(keep(first, "47.25"), "-7.25")
        # On a newsletter's list the sign-shaped mark beside an integer is a bullet.
        separator = [OcrWord("10-", [0, 0, 80, 20], 92)]
        self.assertEqual(keep(separator, "10"), "10")

    def test_rereads_preserve_the_witnessed_minus_glyph(self):
        from heocr.ocr.settle import settle
        from heocr.ocr.signs import keep
        from heocr.ocr.tesseract import OcrWord

        for raw in ("−2.25%", "2.25%−"):
            with self.subTest(raw=raw):
                first = [OcrWord(raw, [0, 0, 80, 20], 92)]
                self.assertEqual(keep(first, "2.25%"), "−2.25%")
                self.assertEqual(number_value("−2.25%"), {"sign": "-", "digits": "2.25", "unit": "%"})
        self.assertEqual(settle("ערך 2.25", "ערך −2.25", [("ערך", 90), ("−2.25", 90)]), "ערך −2.25")

    def test_a_sign_the_ink_does_not_show_is_named_not_chosen(self):
        from heocr.pdf.reader import _cell_sign

        flags = []
        text, kept = _cell_sign("-2.25", readings("2.25+", "-2.25"), cell(""), flags)
        self.assertEqual(text, "-2.25")
        self.assertEqual(flags, ["table_cell_sign_unconfirmed"])
        self.assertEqual(len(kept), 2)

    def test_a_sign_only_the_line_reader_gives_is_looked_at(self):
        from heocr.pdf.reader import _cell_sign

        flags = []
        text, _ = _cell_sign("-2.75", readings("", "-2.75", "L195"), cell("+"), flags, True)
        self.assertEqual((text, flags), ("+2.75", ["table_cell_sign_checked"]))
        flags = []
        self.assertEqual(_cell_sign("-2.75", readings("-2.75", "-2.75"), cell("+"), flags, True), ("-2.75", None))
        self.assertEqual(flags, [])

    def test_readings_that_agree_are_left_alone(self):
        from heocr.pdf.reader import _cell_sign

        for texts in (("2.25+", "2.25+", "2.25+"), ("160", "160"), ("עין", "עין")):
            with self.subTest(texts=texts):
                flags = []
                self.assertEqual(_cell_sign(texts[0], readings(*texts), cell("+"), flags), (texts[0], None))
                self.assertEqual(flags, [])


class CellFigureTest(unittest.TestCase):
    """"+1.75" read as "1.157" by the line reader, and as "1.75" by the two other readers: named, not chosen, since
    Tesseract and the number model also agree on wrong digits ("2.19" twice for "2.75")."""

    def test_a_line_reader_figure_against_two_agreeing_readings_is_named(self):
        from heocr.pdf.reader import _cell_figure

        flags = []
        kept = _cell_figure("1.157", readings("1.75", "1.157", "1.75"), flags, True)
        self.assertEqual(flags, ["table_cell_figures_differ"])
        self.assertEqual([r["text"] for r in kept], ["1.75", "1.157", "1.75"])

    def test_three_different_figures_are_named(self):
        from heocr.pdf.reader import _cell_figure

        flags = []
        self.assertEqual(len(_cell_figure("8,500", readings("8,500", "8,600", "8,700"), flags, False)), 3)
        self.assertEqual(flags, ["table_cell_figures_differ"])

    def test_a_text_of_tesseract_or_the_number_model_against_two_is_left_alone(self):
        from heocr.pdf.reader import _cell_figure

        flags = []
        self.assertIsNone(_cell_figure("8,500", readings("8,500", "8,600", "8,600"), flags, False))
        self.assertEqual(flags, [])

    def test_agreeing_readings_two_readings_and_words_are_left_alone(self):
        from heocr.pdf.reader import _cell_figure

        for texts in (("1.75", "1.75", "1.75"), ("1.75", "1.157"), ("שמאל", "שמאל", "שמאל")):
            with self.subTest(texts=texts):
                flags = []
                self.assertIsNone(_cell_figure(texts[1], readings(*texts), flags, True))
                self.assertEqual(flags, [])


def unsigned(extra) -> Image.Image:
    """An unsigned "2.25" (digits 36 px tall from y=36, ending near x=130) with ``extra`` drawn beside it."""
    image = cell("", ruled=False)
    draw = ImageDraw.Draw(image)
    extra(draw, image)
    return image


class NoSignAddedTest(unittest.TestCase):
    """The ink may add a sign to an unsigned figure when another reading has one; marks that are not a sign must not
    become a minus."""

    CASES = {
        "underline": lambda d, im: d.rectangle((30, 76, 130, 79), fill=0),
        "short underline under one digit": lambda d, im: d.rectangle((100, 76, 122, 79), fill=0),
        "dot leader at the baseline": lambda d, im: [d.rectangle((x, 68, x + 3, 71), fill=0) for x in range(140, 240, 10)],
        "dot leader at mid height": lambda d, im: [d.rectangle((x, 52, x + 3, 55), fill=0) for x in range(140, 240, 10)],
        "dash leader at mid height": lambda d, im: [d.rectangle((x, 52, x + 14, 55), fill=0) for x in range(140, 240, 22)],
        "spaced dashes at mid height": lambda d, im: [d.rectangle((x, 52, x + 14, 55), fill=0) for x in (140, 185, 230)],
        "ruling stub from the cell's edge": lambda d, im: d.rectangle((150, 52, im.width - 1, 55), fill=0),
        "vertical ruling stub beside": lambda d, im: d.rectangle((145, 40, 148, 70), fill=0),
        "ruling stub at the digits' top": lambda d, im: d.rectangle((140, 36, 165, 38), fill=0),
        "long ruling at mid height": lambda d, im: d.rectangle((140, 52, 250, 55), fill=0),
    }

    def test_marks_beside_an_unsigned_figure_are_no_sign(self):
        for name, extra in self.CASES.items():
            with self.subTest(name=name):
                self.assertIsNone(sign_shape(unsigned(extra)))

    def test_the_cell_keeps_its_unsigned_text(self):
        from heocr.pdf.reader import _cell_sign

        for name, extra in self.CASES.items():
            with self.subTest(name=name):
                flags = []
                text, _ = _cell_sign("2.25", readings("2.25", "2.25", "-2.25"), unsigned(extra), flags)
                self.assertEqual((text, flags), ("2.25", ["table_cell_sign_unconfirmed"]))

    def test_a_real_minus_is_still_added(self):
        from heocr.pdf.reader import _cell_sign

        flags = []
        text, _ = _cell_sign("2.25", readings("2.25", "2.25", "-2.25"), cell("-", "lead"), flags)
        self.assertEqual((text, flags), ("-2.25", ["table_cell_sign_checked"]))


if __name__ == "__main__":
    unittest.main()
