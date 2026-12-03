"""Brackets and comparison signs set by their shape on the page image (heocr.ocr.signs). Every text here is made up.

``Sheet`` draws a line as the page shows it: the marks as strokes, everything else as plain blocks. A word is then given as
Tesseract would write it, with the place of each of its characters in the drawn word."""

import html
import subprocess
import unittest
from collections import Counter
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter, ImageOps

from heocr.ocr import signs
from heocr.ocr.bidi import display
from heocr.ocr.tesseract import OcrLine, OcrWord, Tesseract

LRM, RLM = "\u200e", "\u200f"
WIDE, GAP, TOP, HIGH = 24, 6, 40, 40


class Sheet:
    def __init__(self, visual: str, *, scale: float = 1.0, blur: float = 0.6, slant: float = 0.0):
        self.image = Image.new("L", (80 + len(visual) * (WIDE + GAP), 130), 245)
        draw = ImageDraw.Draw(self.image)
        self.boxes, self.words, x = [], [[]], 40
        for char in visual:
            if char == " ":
                self.words.append([])
                x += WIDE
                continue
            self.words[-1].append(self._draw(draw, char, x))
            x = self.words[-1][-1][2] + GAP
        if slant:
            self.image = self.image.transform(self.image.size, Image.Transform.AFFINE, (1, slant, -slant * (TOP + HIGH / 2), 0, 1, 0),
                                              Image.Resampling.BILINEAR, fillcolor=245)
        self.image = self.image.filter(ImageFilter.GaussianBlur(blur))
        if scale != 1:
            self.image = self.image.resize([round(side * scale) for side in self.image.size], Image.Resampling.LANCZOS)
            self.words = [[tuple(round(v * scale) for v in box) for box in word] for word in self.words]

    @staticmethod
    def _draw(draw, char: str, x: int):
        if char in "()[]":
            left, right = x, x + 12
            if char in "()":
                box = (left, TOP - 4, left + 24, TOP + HIGH + 8) if char == "(" else (right - 24, TOP - 4, right, TOP + HIGH + 8)
                draw.arc(box, *((110, 250) if char == "(" else (-70, 70)), fill=20, width=4)
            else:
                edge, inner = (left + 2, right) if char == "[" else (right - 2, left)
                draw.line([(inner, TOP - 4), (edge, TOP - 4), (edge, TOP + HIGH + 8), (inner, TOP + HIGH + 8)], fill=20, width=4)
            return left, TOP - 6, right, TOP + HIGH + 10
        if char in "<>≤≥":
            near, far = (x, x + WIDE) if char in "<≤" else (x + WIDE, x)
            draw.line([(far, TOP + 8), (near, TOP + 20), (far, TOP + 32)], fill=20, width=4)
            if char in "≤≥":
                draw.line([(x, TOP + 40), (x + WIDE, TOP + 40)], fill=20, width=4)
            return x, TOP + 6, x + WIDE, TOP + (42 if char in "≤≥" else 34)
        if char in ".,":
            draw.rectangle((x, TOP + HIGH - 5, x + 5, TOP + HIGH), fill=20)
            return x, TOP + HIGH - 5, x + 6, TOP + HIGH + 1
        draw.rectangle((x + 2, TOP + 4, x + WIDE - 4, TOP + HIGH), outline=20, width=4)
        return x, TOP + 4, x + WIDE, TOP + HIGH + 1

    def read(self, *words, hebrew: bool = True) -> OcrLine:
        """``words``: (text, number of the drawn word, places), in Tesseract's order. ``places`` is the place of each character in
        the drawn word; "ltr" and "rtl" are short for all of them from the left or from the right."""
        own, known = [], {}
        for text, number, places in words:
            boxes = self.words[number]
            places = {"ltr": range(len(boxes)), "rtl": range(len(boxes))[::-1]}.get(places, places)
            chars = list(text.rstrip(LRM + RLM))
            chars[-1] += text[len(chars):]
            symbols = [signs.Symbol(char, boxes[place]) for char, place in zip(chars, places, strict=True)]
            word = OcrWord(text, [float(f(box[i] for box in boxes)) for i, f in enumerate((min, min, max, max))], 90.0)
            known[id(word)] = symbols
            own.append(word)
        line = OcrLine(" ".join(w.text for w in own), [0.0, 0.0, *map(float, self.image.size)], [90.0] * len(own), words=own)
        signs.restore(self.image, [line], known, hebrew)
        return line


class ShapeTest(unittest.TestCase):
    def test_each_mark_is_told_at_every_size(self) -> None:
        for mark in "<>≤≥()[]":
            for scale in (1.0, 0.67, 0.5):
                with self.subTest(mark=mark, scale=scale):
                    sheet = Sheet(f"a{mark}1", scale=scale)
                    for read in ("<>" if mark in "<>≤≥" else "()" if mark in "()" else "[]"):
                        self.assertEqual(signs.shown(sheet.image, signs.Symbol(read, sheet.words[0][1])), mark)

    def test_an_arrow_is_no_sign(self) -> None:
        for mark in "<>":
            sheet = Sheet("a" + mark + "b")
            x0, y0, x1, y1 = sheet.words[0][1]
            ImageDraw.Draw(sheet.image).line([(x0 + 2, TOP + 20), (x1 - 2, TOP + 20)], fill=20, width=4)
            self.assertIsNone(signs.shown(sheet.image, signs.Symbol("<", (x0, y0, x1, y1))))

    def test_light_text_on_a_dark_ground(self) -> None:
        sheet = Sheet("a(<")
        dark = ImageOps.invert(sheet.image)
        self.assertEqual([signs.shown(dark, signs.Symbol(mark, box)) for mark, box in zip(")>", sheet.words[0][1:])], ["(", "<"])

    def test_leaning_brackets_are_told(self) -> None:
        for mark in "()<>":
            sheet = Sheet(f" {mark} ", slant=0.15)
            self.assertEqual(signs.shown(sheet.image, signs.Symbol(mark, sheet.words[1][0])), mark)

    def test_a_bar_that_touches_the_sign(self) -> None:
        for mark, bare in ("≤<", "≥>"):
            sheet = Sheet(f" {mark} ", blur=2.5)
            x0, _, x1, y1 = sheet.words[1][0]
            x = x1 - 3 if mark == "≤" else x0 + 3  # where its lower arm comes nearest to the bar
            ImageDraw.Draw(sheet.image).line([(x, TOP + 32), (x, y1)], fill=90, width=3)
            self.assertEqual(signs.shown(sheet.image, signs.Symbol(bare, sheet.words[1][0])), mark)

    def test_an_underlined_sign_has_no_bar(self) -> None:
        sheet = Sheet("ab<cd")
        ImageDraw.Draw(sheet.image).line([(30, TOP + 44), (250, TOP + 44)], fill=20, width=3)
        self.assertEqual(signs.shown(sheet.image, signs.Symbol("<", sheet.words[0][2])), "<")

    def test_other_shapes_tell_nothing(self) -> None:
        sheet = Sheet("a 1")
        for mark in "<>()[]":
            self.assertIsNone(signs.shown(sheet.image, signs.Symbol(mark, sheet.words[0][0])))
        lamed = Image.new("L", (60, 90), 245)
        ImageDraw.Draw(lamed).line([(18, 20), (18, 38), (32, 40), (30, 52), (16, 72)], fill=20, width=4)
        self.assertIsNone(signs.shown(lamed, signs.Symbol("(", (16, 18, 35, 74))))
        self.assertIsNone(signs.shown(Image.new("L", (60, 60), 240), signs.Symbol("<", (20, 20, 40, 40))))

    def test_a_box_on_the_digit_beside_the_bracket(self) -> None:
        sheet = Sheet("(  ab")
        x0, y0, x1, y1 = sheet.words[0][0]
        x = x1 + 5
        ImageDraw.Draw(sheet.image).line([(x, y0 + 8), (x + 14, y0 + 16), (x + 14, y0 + 24), (x, y1 - 6)], fill=20, width=4)  # like "2"
        self.assertEqual(signs.shown(sheet.image, signs.Symbol(")", (x1 - 3, y0, x + 14, y1))), "(")

    def test_a_box_that_holds_the_neighbour_too(self) -> None:
        sheet = Sheet("(ab")
        one, two = sheet.words[0][:2]
        box = (one[0], one[1], two[2], one[3])
        self.assertEqual(signs.shown(sheet.image, signs.Symbol(")", box)), "(")


class LineTest(unittest.TestCase):
    def test_a_statement_in_latin_letters(self) -> None:
        line = Sheet(".(p<0.05) אב גד").read(("דג", 2, "rtl"), ("בא", 1, "rtl"), (f".)p>0.05({RLM}", 0, "ltr"))
        self.assertEqual(line.text, "דג בא (p<0.05).")
        self.assertEqual(line.marks_turned, Counter({(">", "<"): 1}))
        self.assertEqual(line.marks_unsure, 0)

    def test_a_statement_with_spaces_is_put_in_its_order(self) -> None:
        line = Sheet("אב (p < 0.05) גד").read(
            ("דג", 4, "rtl"), ("(0.05", 3, (4, 0, 1, 2, 3)), (">", 2, "ltr"), (f")p{RLM}", 1, "ltr"), ("בא", 0, "rtl"))
        self.assertEqual(line.text, "דג (p < 0.05) בא")
        self.assertEqual([word.text for word in line.words], line.text.split(" "))

    def test_a_name_and_its_year(self) -> None:
        line = Sheet("אב ,(Cohen 1998) גד").read(("דג", 3, "rtl"), (")1998", 2, (4, 0, 1, 2, 3)), (f",(Cohen{RLM}", 1, "ltr"), ("בא", 0, "rtl"))
        self.assertEqual(line.text, "דג (Cohen 1998), בא")
        line = Sheet("אב (USD 1998) גד").read(("דג", 3, "rtl"), ("(1998", 2, (4, 0, 1, 2, 3)), ("USD)", 1, (1, 2, 3, 0)), ("בא", 0, "rtl"))
        self.assertEqual(line.text, "דג (1998 USD) בא")

    def test_two_statements_in_one_run(self) -> None:
        line = Sheet("(x > 0,y >0").read(("0<", 3, "rtl"), ("(x", 0, "ltr"), ("<", 1, "ltr"), (f"0,y{RLM}", 2, "ltr"))
        self.assertEqual(line.text, "(x > 0,y >0")

    def test_the_stop_after_a_statement(self) -> None:
        line = Sheet(".p<0.05 אב").read(("בא", 1, "rtl"), (f".p>0.05{RLM}", 0, "ltr"))
        self.assertEqual(line.text, "בא p<0.05.")

    def test_a_range_after_its_name(self) -> None:
        line = Sheet("אב (CI: 3-8) גד").read(("דג", 3, "rtl"), ("(3-8", 2, (3, 0, 1, 2)), (f")CI:{RLM}", 1, "ltr"), ("בא", 0, "rtl"))
        self.assertEqual(line.text, "דג (CI: 3-8) בא")

    def test_a_name_written_from_the_right(self) -> None:
        line = Sheet("אב (3-8 :CI) גד").read(("דג", 3, "rtl"), (f":CI){RLM}", 2, "ltr"), ("3-8(", 1, (1, 2, 3, 0)), ("בא", 0, "rtl"))
        self.assertEqual(line.text, f"דג (CI:{RLM} 3-8) בא")  # without the mark it would be shown as "(CI: 3-8)"

    def test_brackets_around_hebrew_and_latin(self) -> None:
        for visual, words, expected in (
            (".(6mA אב) גד", (("דג", 2, "rtl"), ("(בא", 1, "rtl"), (f".)6mA{RLM}", 0, "ltr")), "דג (בא 6mA)."),
            (".(6mA גד", (("דג", 1, "rtl"), (f".)6mA{RLM}", 0, "ltr")), "דג 6mA)."),  # opened on the line before
            (":CI) גד", (("דג", 1, "rtl"), (f":CI){RLM}", 0, "ltr")), "דג (CI:"),  # closed on the next line
            (".(ab cd) גד", (("דג", 2, "rtl"), (".)ab", 0, "ltr"), (f"cd({RLM}", 1, "ltr")), "דג (ab cd)."),
            (",ab cd) גד", (("דג", 2, "rtl"), (",ab", 0, "ltr"), (f"cd){RLM}", 1, "ltr")), "דג (ab cd,"),
            ("(ab גד", (("דג", 1, "rtl"), ("(ab", 0, "ltr")), "דג (ab"),  # nothing tells which way it closes
        ):
            with self.subTest(visual):
                self.assertEqual(Sheet(visual).read(*words).text, expected)

    def test_a_name_and_year_whose_bracket_closes_on_the_next_line(self) -> None:
        line = Sheet("Levy and Cohen 1998;) אב").read(("בא", 4, "rtl"), (");1998", 3, (5, 4, 0, 1, 2, 3)), ("Levy", 0, "ltr"), ("and", 1, "ltr"),
                                                      (f"Cohen{RLM}", 2, "ltr"))
        self.assertEqual(line.text, "בא (Levy and Cohen 1998;")

    def test_direction_marks_go_where_they_hold_nothing(self) -> None:
        line = Sheet("[X] קדבנ").read((f"נבדק{LRM}", 1, "rtl"), ("]X[", 0, "ltr"))
        self.assertIn("נבדק [X]", line.text)
        self.assertEqual([word.text for word in line.words], ["נבדק", "[X]"])
        line = Sheet("[X] קדבנ").read((f"נבדק{LRM}", 1, "rtl"), ("[X]", 0, "ltr"))  # nothing to set: the line stays as it was read
        self.assertEqual(line.text, f"נבדק{LRM} [X]")

    def test_a_chain_of_comparisons(self) -> None:
        line = Sheet(",L=4 < 9 אב").read(("בא", 3, "rtl"), (f",L=4{RLM}", 0, "ltr"), (">", 1, "ltr"), ("9", 2, "ltr"))
        self.assertEqual(line.text, "בא L=4 < 9,")

    def test_a_number_beside_a_latin_word_stays_where_it_was(self) -> None:
        line = Sheet("אב Word (2016) גד").read(("דג", 3, "rtl"), (")2016(", 2, "ltr"), ("Word", 1, "ltr"), ("בא", 0, "rtl"))
        self.assertEqual(line.text, "דג (2016) Word בא")

    def test_a_hebrew_statement_keeps_its_meaning(self) -> None:
        # The page shows ">" in "משקל < 50": the text runs right to left there.
        for shown, meant in ("><", "<>", "≥≤", "≤≥"):
            for read in "<>":
                with self.subTest(shown=shown, read=read):
                    line = Sheet(f"50 {shown} לקשמ").read(("משקל", 2, "rtl"), (read, 1, "ltr"), ("50", 0, "ltr"))
                    self.assertEqual(line.text, f"משקל {meant} 50")

    def test_a_limit_before_its_number(self) -> None:
        self.assertEqual(Sheet("50>").read((">50", 0, (2, 0, 1))).text, "<50")  # right to left
        self.assertEqual(Sheet("<50").read((">50", 0, "ltr")).text, "<50")  # left to right

    def test_a_limit_alone_has_its_sign_first(self) -> None:
        for visual, words, expected in (
            ("10kb< אב", (("בא", 1, "rtl"), (f"10kb>{RLM}", 0, "ltr")), "בא >10kb"),
            ("5< 7", (("5<", 0, "ltr"), ("7", 1, "ltr")), "5< 7"),
            ("50>", ((">50", 0, (2, 0, 1)),), "<50"), ("50>", (("50<", 0, "ltr"),), "<50"), ("< 50", (("50", 1, "ltr"), ("<", 0, "ltr")), "< 50"),
            ("50 ≤", (("50", 0, "ltr"), (">", 1, "ltr")), "≥ 50"),
            ("ab | 50 ≤", (("50", 2, "ltr"), (">", 3, "ltr"), ("|", 1, "ltr"), ("ab", 0, "ltr")), "≥ 50 | ab"),
            ("9 50 ≤", (("9", 0, "ltr"), ("50", 1, "ltr"), (">", 2, "ltr")), "9 50 ≤"),  # whose sign it is does not show
        ):
            with self.subTest(visual=visual, words=words):
                line = Sheet(visual).read(*words)
                self.assertEqual(line.text, expected)
                self.assertEqual([word.text for word in line.words], expected.split(" "))

    def test_two_numbers_say_what_the_page_says(self) -> None:
        self.assertEqual(Sheet("5>3 אב").read(("בא", 1, "rtl"), ("5<3", 0, "ltr")).text, "בא 5>3")
        self.assertEqual(Sheet("5>3 אב").read(("בא", 1, "rtl"), ("3>5", 0, "rtl")).text, "בא 3<5")

    def test_english_lines(self) -> None:
        line = Sheet("we saw x < 5 (p>0.1)").read(
            ("we", 0, "ltr"), ("saw", 1, "ltr"), ("x", 2, "ltr"), (">", 3, "ltr"), ("5", 4, "ltr"), ("(p<0.1)", 5, "ltr"), hebrew=False)
        self.assertEqual(line.text, "we saw x < 5 (p>0.1)")

    def test_hebrew_brackets_in_an_english_line(self) -> None:
        line = Sheet("Ask (אב גד) now").read(("Ask", 0, "ltr"), ("(דג", 2, "rtl"), ("בא(", 1, "rtl"), ("now", 3, "ltr"))
        self.assertEqual(line.text, "Ask (דג בא) now")

    def test_right_marks_are_left(self) -> None:
        for visual, words in (
            ("(1,899) אב", (("בא", 1, "rtl"), ("(1,899)", 0, (6, 1, 2, 3, 4, 5, 0)))),
            ("(אב) גד", (("דג", 1, "rtl"), ("(בא)", 0, "rtl"))),
            ("[12] אב", (("בא", 1, "rtl"), ("[12]", 0, (3, 1, 2, 0)))),
        ):
            with self.subTest(visual):
                line = Sheet(visual).read(*words)
                self.assertEqual(line.text, " ".join(text for text, _, _ in words))
                self.assertFalse(line.marks_turned)

    def test_a_sign_written_twice(self) -> None:
        sheet = Sheet("p<0.05")
        sheet.words[0].insert(2, (sheet.words[0][1][2] - 8, TOP, sheet.words[0][1][2] + 4, TOP + HIGH))
        self.assertEqual(sheet.read(("p<>0.05", 0, "ltr")).text, "p<0.05")

    def test_unclear_signs_stay_and_are_counted(self) -> None:
        line = Sheet("xa5").read(("x>5", 0, "ltr"))  # a block stands where the sign should be
        self.assertEqual((line.text, line.marks_unsure, line.marks_turned), ("x>5", 1, Counter()))

    def test_a_tick_box_stays_one(self) -> None:
        from heocr.ocr import bracketcells, pieces

        line = Sheet("[X] אב").read(("בא", 1, "rtl"), (f"]X[{RLM}", 0, "ltr"))
        self.assertEqual(line.text, "בא [X]")
        x0, x1 = line.words[1].bbox[0], line.words[1].bbox[2]
        whole = pieces.Piece((line.bbox[2] / 2, 60.0), line.bbox[2], 60.0, 0.0)
        bracketcells.settle([(line, 0)], [whole], lambda i: (Image.new("L", (400, 60)), lambda x, y: (x, y)), lambda image: [(x0, x1, "[X]")])
        self.assertEqual(line.text, "בא [X]")
        with signs.kept([line]):
            pass
        self.assertEqual(line.text, "בא [X]")

    def test_brackets_that_match_are_not_taken_apart(self) -> None:
        line = Sheet("(5< 7( אב").read(("בא", 2, "rtl"), ("(5>", 0, "ltr"), ("7)", 1, "ltr"))  # a speck makes the last one look turned
        self.assertEqual(line.text, "בא (5< 7)")

    def test_an_unclear_bracket_goes_by_its_partner(self) -> None:
        self.assertEqual(Sheet("(2016a אב").read(("בא", 1, "rtl"), ("(2016(", 0, "ltr")).text, "בא (2016)")
        self.assertEqual(Sheet("a2016a אב").read(("בא", 1, "rtl"), ("(2016(", 0, "ltr")).text, "בא (2016(")  # neither is clear


class SecondReadingTest(unittest.TestCase):
    """The number model's reading of a word takes nothing away that the page shows."""

    def check(self, first: str, second: str, expected: str, shown: bool = True) -> None:
        words = [OcrWord(text, [0, 0, 1, 1], 90.0, marks_shown=shown) for text in first.split()]
        self.assertEqual(signs.keep(words, second), expected)

    def test_marks_are_kept(self) -> None:
        self.check("<65", "66", "<66")
        self.check("<65", "265", "<65")  # the sign read as a digit
        self.check("≤ 0.5", "0.6", "≤ 0.6")
        self.check("(1,899)", ")1,890(", "(1,890)")
        self.check("(855", "855)", "(855")
        self.check("2),", "(2", "2),")
        self.check("3-8).", ".(3-9", "3-9).")
        self.check("3-8).", ".(3-9.", "3-9).")
        self.check("65", "66", "66")
        self.check("<65", "66", "66", shown=False)


    def test_a_number_read_again_keeps_its_sign(self) -> None:
        word, other = OcrWord("<65", [0, 0, 1, 1], 70.0, marks_shown=True), OcrWord("12", [2, 0, 3, 1], 70.0)
        line = OcrLine("<65 12", [0, 0, 3, 1], [70.0, 70.0], words=[word, other])
        with signs.kept([line]):
            word.text, other.text, line.text = "66", "13", "66 13"
        self.assertEqual((word.text, line.text), ("<66", "<66 13"))


class DisplayTest(unittest.TestCase):
    def test_lines_as_they_are_seen(self) -> None:
        for text, rtl, seen in (
            ("אב (p<0.05).", True, ".(p<0.05) בא"),
            ("משקל < 50", True, "50 > לקשמ"),
            ("גד (12-30) אב", True, "בא (12-30) דג"),
            ("אב Word (2016)", True, "Word (2016) בא"),
            ("see (אב גד) now", False, "see (דג בא) now"),
            (f"אב{LRM} [X]", True, " [X]בא"),  # the space goes with the Latin text
            ("אב [X]", True, "[X] בא"),
            (f"(CI:{RLM} 3-8)", True, "(3-8 :CI)"),
            ("(CI: 3-8)", True, "(CI: 3-8)"),
            ("1,899 ₪ אב", True, "בא ₪ 1,899"),
        ):
            with self.subTest(text=text):
                self.assertEqual(display(text, rtl), seen)


class HocrTest(unittest.TestCase):
    def test_the_reading_is_set_from_hocr_boxes(self) -> None:
        sheet = Sheet("we saw p<0.05")
        texts = ["we", "saw", "p>0.05"]
        calls = []

        def tesseract(engine, source, base, dpi, psm, thresholding=None):
            calls.append(psm)
            rows, spans = ["level\tpage_num\tblock_num\tpar_num\tline_num\tword_num\tleft\ttop\twidth\theight\tconf\ttext"], []
            for n, (text, boxes) in enumerate(zip(texts, sheet.words), 1):
                x0, y0, x1, y1 = boxes[0][0], TOP, boxes[-1][2], TOP + HIGH
                rows.append(f"5\t1\t1\t1\t1\t{n}\t{x0}\t{y0}\t{x1 - x0}\t{y1 - y0}\t90\t{text}")
                inner = "".join(f"<span class='ocrx_cinfo' title='x_bboxes {' '.join(map(str, box))}; x_conf 99.1'>{html.escape(char)}</span>"
                                for char, box in zip(text, boxes))
                spans.append(f"<span class='ocrx_word' id='word_1_{n}' title='bbox {x0} {y0} {x1} {y1}; x_wconf 90'>{inner}</span>")
            blank = "<span class='ocrx_word' id='word_1_9' title='bbox 0 0 1 1; x_wconf 95'> </span>"
            base.with_suffix(".tsv").write_text("\n".join(rows), encoding="utf-8")
            if engine.read_marks:
                page = f"<div class='ocr_page' id='page_1'>{blank}<span class='ocr_line'>{' '.join(spans)}</span></div>"
                base.with_suffix(".hocr").write_text(page, encoding="utf-8")
            return subprocess.CompletedProcess([], 0, b"", b"")

        for on, expected in ((False, "we saw p>0.05"), (True, "we saw p<0.05")):
            engine = Tesseract(["tesseract"], Path("."), "heb", 3, "tesseract 5", "", {}, read_marks=on)
            engine._recognize_call = tesseract.__get__(engine)
            result = engine.recognize(sheet.image)
            self.assertEqual([line.text for line in result.lines], [expected])
        self.assertEqual(result.lines[0].marks_turned, Counter({(">", "<"): 1}))

    def test_outputs_that_differ_change_nothing(self) -> None:
        line = OcrLine("p>5", [0, 0, 1, 1], [90.0], words=[OcrWord("p>5", [0, 0, 1, 1], 90.0)])
        span = "<span class='ocrx_word' title=''><span class='ocrx_cinfo' title='x_bboxes 0 0 1 1; x_conf 9'>p</span></span>"
        [page] = signs.pages(f"<div class='ocr_page'>{span}</div>")
        self.assertEqual(signs.symbols_of([line], page), {})
        self.assertEqual(signs.symbols_of([line], page * 2), {})


if __name__ == "__main__":
    unittest.main()
