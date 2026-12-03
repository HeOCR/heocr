"""Comparison signs and angle quotes of right-to-left lines: what the glyph shows decides, not the character PDFium gives."""

import unittest
from unittest.mock import patch

from PIL import Image, ImageDraw, ImageOps

import heocr
from heocr.pdf.punctuation import _points_left, _sign, _signature
from heocr.repairs import PDF_SIGN_PAIRS, other_of_pair
from tests.synth.pdf import PdfPage, TextLine, layout, make_pdf

LEFT = {  # each sign that has its point, or its back, on the left
    "<>": [[(40, 8), (12, 24), (40, 40)]],
    "≤≥": [[(40, 4), (12, 17), (40, 30)], [(12, 41), (40, 41)]],
    "≪≫": [[(30, 8), (8, 24), (30, 40)], [(48, 8), (26, 24), (48, 40)]],
    "«»": [[(26, 12), (14, 24), (26, 36)], [(42, 12), (30, 24), (42, 36)]],
    "‹›": [[(30, 12), (18, 24), (30, 36)]],
    "⊂⊃": [[(42, 8), (22, 8), (12, 16), (10, 24), (12, 32), (22, 40), (42, 40)]],
    "∈∋": [[(42, 8), (22, 8), (12, 16), (10, 24), (12, 32), (22, 40), (42, 40)], [(10, 24), (42, 24)]],
}


def drawn(strokes, width=4):
    mark = Image.new("L", (56, 48))
    for stroke in strokes:
        ImageDraw.Draw(mark).line(stroke, fill=255, width=width)
    return mark


class SignShapeTest(unittest.TestCase):
    def test_the_side_a_sign_points_to(self):
        for pair, strokes in LEFT.items():
            with self.subTest(pair=pair):
                left = drawn(strokes)
                self.assertIs(_points_left(_signature(left), pair), True)
                self.assertIs(_points_left(_signature(ImageOps.mirror(left)), pair), False)

    def test_a_right_to_left_run_means_the_other_sign_whatever_the_font_calls_it(self):
        for pair, strokes in LEFT.items():
            left = _signature(drawn(strokes))
            right = _signature(ImageOps.mirror(drawn(strokes)))
            for templates in ((left, right), (right, left), (left, None), (None, left)):
                with self.subTest(pair=pair, templates=[t is not None for t in templates]):
                    self.assertEqual(_sign(left, pair, templates), pair[1])
            self.assertEqual(_sign(_signature(drawn(strokes, 6)), pair, (left, right)), pair[1])  # a little bolder

    def test_the_mirror_image_of_the_only_sign_a_font_has_is_the_other_sign(self):
        for pair, strokes in LEFT.items():
            left = _signature(drawn(strokes))
            right = _signature(ImageOps.mirror(drawn(strokes)))
            bold = _signature(ImageOps.mirror(drawn(strokes, 6)))
            for templates in ((left, None), (None, left), (left, left)):
                with self.subTest(pair=pair, templates=[t is not None for t in templates]):
                    self.assertEqual(_sign(right, pair, templates), pair[0])
                    self.assertEqual(_sign(bold, pair, templates), pair[0])
            self.assertEqual(_sign(left, pair, (None, right)), pair[1])

    def test_the_mirror_image_must_be_a_sign_itself(self):
        left = _signature(drawn(LEFT["<>"]))
        for name, strokes in {
            "2": [(12, 14), (20, 8), (36, 8), (42, 16), (12, 40), (42, 40)],
            "7": [(10, 8), (42, 8), (20, 40)],
            "x, the same both ways": [(10, 8), (42, 40), (26, 24), (42, 8), (10, 40)],
            "D": [(10, 8), (28, 8), (42, 18), (42, 30), (28, 40), (10, 40), (10, 8)],
            ")": [(22, 6), (32, 16), (34, 24), (32, 32), (22, 42)],
            "]": [(14, 8), (38, 8), (38, 40), (14, 40)],
        }.items():
            for ink in (drawn([strokes]), ImageOps.mirror(drawn([strokes]))):
                with self.subTest(name):
                    self.assertIsNone(_sign(_signature(ink), "<>", (left, None)))
        bar = _signature(drawn([[(12, 14), (20, 8), (36, 8), (42, 16), (12, 40), (42, 40)]]))
        self.assertIsNone(_sign(_signature(ImageOps.mirror(drawn(LEFT["<>"]))), "<>", (bar, None)))  # the font's glyph is no sign

    def test_no_verdict_without_a_shape_that_tells(self):
        left = _signature(drawn(LEFT["<>"]))
        box = _signature(drawn([[(10, 8), (40, 8), (40, 40), (10, 40), (10, 8)]]))
        self.assertIsNone(_sign(left, "<>", (None, None)))
        self.assertIsNone(_sign(left, "<>", (box, box)))  # the font has neither sign
        self.assertIsNone(_sign(box, "<>", (left, None)))  # something else lies there
        two = _signature(drawn([[(12, 14), (20, 8), (36, 8), (42, 16), (12, 40), (42, 40)]]))
        self.assertIsNone(_sign(two, "<>", (two, None)))  # a font that calls its digit "2" by a sign's code


def shown(text):
    """What the page shows at each sign of a right-to-left line, left to right: turned in a right-to-left run."""
    order = layout(text)
    out = []
    for k, i in enumerate(order):
        if text[i] in PDF_SIGN_PAIRS:
            leftwards = not (0 < k < len(order) - 1 and order[k - 1] < i < order[k + 1])
            out.append(other_of_pair(text[i]) if leftwards else text[i])
    return out


class SignsOnAPageTest(unittest.TestCase):
    TEXTS = ["משקל < 50 קילו", "גיל ≥ 18 שנים", "אם 3 < 5 אז הכול בסדר", "הספר «הגן» נקרא", "התנאי x < 5 מתקיים כאשר y > 7 בקוד", "מחיר <200₪ בלבד"]

    def read(self, lines, stored, rules=(), repairs=True):
        """Each line's signs are stored as ``stored`` makes of them; the witness sees what the page shows."""
        pages = [PdfPage(lines=[TextLine("".join(stored(c) if c in PDF_SIGN_PAIRS else c for c in t.text), t.x, t.y) for t in lines], rules=list(rules))]
        sights = iter([glyph for t in lines for glyph in shown(t.text)])

        def witness(page, atoms):
            signs = [a for a in atoms if a.text in PDF_SIGN_PAIRS]
            for atom in sorted(signs, key=lambda a: (round(a.y0), a.x0)):
                atom.pdf_punctuation = other_of_pair(next(sights))

        with patch("heocr.pdf.punctuation.observe", side_effect=witness):
            doc = heocr.extract(make_pdf(pages), ocr=False, check_numbers=False, repairs=repairs)
        self.assertEqual(heocr.validate(doc.to_dict()), [])
        return doc

    def test_lines_mean_what_the_page_shows_whichever_way_they_are_stored(self):
        lines = [TextLine(t, 545, 780 - 24 * n) for n, t in enumerate(self.TEXTS)]
        for stored in (str, other_of_pair):
            with self.subTest(stored=stored.__name__):
                doc = self.read(lines, stored)
                self.assertEqual([t for t in doc.text.split("\n") if t], self.TEXTS)

    def test_an_english_line_with_hebrew_says_what_the_page_shows(self):
        # The page shows "50 > לקשמ" for "משקל < 50" inside an English line.
        english = "The garden is open all day, and the keeper walks home in the evening."
        for hebrew in (0, 4):  # an English document, a Hebrew one
            for stored in "<>":
                with self.subTest(hebrew=hebrew, stored=stored):
                    def witness(page, atoms):
                        for atom in atoms:
                            if atom.text in "<>":
                                atom.pdf_punctuation = "<"  # shown as ">"

                    lines = [TextLine(english, 50, 780, rtl=False), TextLine(f"The rule is 50 {stored} משקל at the gate, and סלסלה {stored} שקית on the old sign.", 50, 740, rtl=False)]
                    lines += [TextLine("הגן פתוח בכל יום, והשומר הולך הביתה בערב לאורך הנחל.", 545, 700 - 24 * n) for n in range(hebrew)]
                    with patch("heocr.pdf.punctuation.observe", side_effect=witness):
                        doc = heocr.extract(make_pdf([PdfPage(lines=lines)]), ocr=False)
                    # Between two Hebrew words the sign is in their right-to-left run.
                    self.assertIn("The rule is 50 > משקל at the gate, and סלסלה < שקית on the old sign.", doc.text)

    def test_an_english_cell_with_hebrew_in_a_hebrew_table(self):
        xs, ys = (50, 320, 545), (780, 740, 700)
        rules = [(xs[0], y, xs[-1], y) for y in ys] + [(x, ys[-1], x, ys[0]) for x in xs]

        def witness(page, atoms):
            for atom in atoms:
                if atom.text in "<>":
                    atom.pdf_punctuation = "<"  # shown as ">"

        for stored in "<>":
            with self.subTest(stored=stored):
                lines = [TextLine(f"Here 50 {stored} משקל, says Dana.", 60, 755, rtl=False), TextLine("הכלל הישן של הגן", 535, 755),
                         TextLine("Nobody may pass.", 60, 715, rtl=False), TextLine("איש לא יעבור ליד השער", 535, 715)]
                with patch("heocr.pdf.punctuation.observe", side_effect=witness):
                    doc = heocr.extract(make_pdf([PdfPage(lines=lines, rules=rules)]), ocr=False)
                (table,) = [b for b in doc.blocks if b.kind == "table"]
                self.assertIn("Here 50 > משקל, says Dana.", [c.text for row in table.cells for c in row])

    def test_a_latin_line_or_cell_of_a_hebrew_document_says_what_the_page_shows(self):
        # A font that a right-to-left line used first can call the glyph "<" by the name of ">", for every later line.
        xs, ys = (50, 320, 545), (780, 740, 700)
        rules = [(xs[0], y, xs[-1], y) for y in ys] + [(x, ys[-1], x, ys[0]) for x in xs]

        def witness(page, atoms):
            for atom in sorted((a for a in atoms if a.text in "<>"), key=lambda a: (round(a.y0), a.x0)):
                atom.pdf_punctuation = other_of_pair("><"[atom.x0 > 90])  # the page shows "x > 0, y < 0"

        lines = [TextLine("x > 0, y > 0", 60, 755, rtl=False), TextLine("הכלל הישן של הגן", 535, 755), TextLine("x > 0, y > 0", 60, 640, rtl=False),
                 TextLine("Nobody may pass.", 60, 715, rtl=False), TextLine("איש לא יעבור ליד השער", 535, 715), TextLine("הגן פתוח בכל יום.", 535, 600)]
        with patch("heocr.pdf.punctuation.observe", side_effect=witness):
            doc = heocr.extract(make_pdf([PdfPage(lines=lines, rules=rules)]), ocr=False)
        (table,) = [b for b in doc.blocks if b.kind == "table"]
        self.assertIn("x > 0, y < 0", [c.text for row in table.cells for c in row])
        self.assertIn("x > 0, y < 0", [line.text for b in doc.blocks for line in b.lines or ()])

    def test_table_cells(self):
        xs, ys = (250, 400, 545), (780, 750, 720)
        rules = [(xs[0], y, xs[-1], y) for y in ys] + [(x, ys[-1], x, ys[0]) for x in xs]
        rows = [["גיל ההרשמה", "≥ 18"], ["משקל", "< 50 קילו"]]
        lines = [TextLine(text, xs[2 - c] - 5, ys[r] - 20) for r, row in enumerate(rows) for c, text in enumerate(row)]
        for stored in (str, other_of_pair):
            with self.subTest(stored=stored.__name__):
                doc = self.read(lines, stored, rules)
                (table,) = [b for b in doc.blocks if b.kind == "table"]
                self.assertEqual([[c.text for c in row] for row in table.cells], rows)
        logged = {(r["from"], r["to"]) for s in (str, other_of_pair) for r in self.read(lines, s, rules).blocks[0].repairs if r["rule"] == "pdf_bidi_punctuation"}
        self.assertTrue(logged)

    def test_repairs_off_and_english_lines_are_left_alone(self):
        with patch("heocr.pdf.punctuation.observe") as observe:
            heocr.extract(make_pdf([PdfPage(lines=[TextLine(self.TEXTS[0], 545, 780)])]), ocr=False, repairs=False)
            doc = heocr.extract(make_pdf([PdfPage(lines=[TextLine("if (x < 5) return a >= b", 50, 780, rtl=False)])]), ocr=False)
            observe.assert_not_called()
        self.assertEqual(doc.text.strip(), "if (x < 5) return a >= b")

    def test_an_english_line_of_a_hebrew_document_keeps_its_signs(self):
        code = "if (x < 5) return a > b"
        lines = [TextLine(self.TEXTS[0], 545, 780), TextLine(code, 50, 740, rtl=False)]

        def witness(page, atoms):
            for atom in atoms:
                atom.pdf_punctuation = other_of_pair(atom.text)

        with patch("heocr.pdf.punctuation.observe", side_effect=witness):
            doc = heocr.extract(make_pdf([PdfPage(lines=lines)]), ocr=False)
        self.assertIn(code, doc.text)


class BracketsBesideNumbersTest(unittest.TestCase):
    """Round and square brackets in lines with numbers or Latin letters follow their glyphs when the line then pairs up."""

    def read(self, text, seen, *, rtl=True, extra=()):
        """``seen``: the mark the witness gives for each bracket of the line, left to right, as in a right-to-left run."""
        def witness(page, atoms):
            marks = sorted((a for a in atoms if a.text in "()[]"), key=lambda a: a.x0)
            for atom, mark in zip(marks, seen, strict=True):
                atom.pdf_punctuation = mark

        lines = [TextLine(text, 545 if rtl else 50, 780, rtl=rtl), *(TextLine(t, 545, 740 - 24 * n) for n, t in enumerate(extra))]
        with patch("heocr.pdf.punctuation.observe", side_effect=witness):
            doc = heocr.extract(make_pdf([PdfPage(lines=lines)]), ocr=False, check_numbers=False)
        self.assertEqual(heocr.validate(doc.to_dict()), [])
        return doc.text.split("\n")[0]

    def test_a_bracket_turned_on_one_side_only_gets_its_partner(self):
        self.assertEqual(self.read("המחיר )כולל 18 אחוז), ליחידה", ")("), "המחיר (כולל 18 אחוז), ליחידה")

    def test_witnesses_that_would_break_a_pair_are_not_followed(self):
        self.assertEqual(self.read("המחיר (כולל 18 אחוז), ליחידה", "()"), "המחיר (כולל 18 אחוז), ליחידה")

    def test_a_left_to_right_line_of_a_hebrew_document(self):
        hebrew = ["הספרייה פתוחה בכל יום מלבד שבת", "הכניסה חופשית לכל התושבים"]
        # In a left-to-right run the marks are as shown: the witness gives the other one of each.
        self.assertEqual(self.read("return list)items(", ")(", rtl=False, extra=hebrew), "return list(items)")
        self.assertEqual(self.read("return list(items)", ")(", rtl=False, extra=hebrew), "return list(items)")


if __name__ == "__main__":
    unittest.main()
