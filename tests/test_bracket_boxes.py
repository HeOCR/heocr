"""Tick boxes printed as bracket signs: drawn pieces of a line, no fonts."""
import unittest

from PIL import Image, ImageDraw, ImageFilter

from heocr.ocr.bracketboxes import bracket_boxes


def piece(*drawn, size=(260, 64), turn=0.0, blur=0.8, paper=225, ink=40):
    image = Image.new("L", size, paper)
    pen = ImageDraw.Draw(image)
    for kind, x in drawn:
        if kind == "[":
            pen.rectangle((x, 12, x + 3, 48), fill=ink)
            pen.rectangle((x, 12, x + 9, 14), fill=ink)
            pen.rectangle((x, 46, x + 9, 48), fill=ink)
        elif kind == "]":
            pen.rectangle((x + 6, 12, x + 9, 48), fill=ink)
            pen.rectangle((x, 12, x + 9, 14), fill=ink)
            pen.rectangle((x, 46, x + 9, 48), fill=ink)
        elif kind == "X":
            pen.line((x, 16, x + 22, 42), fill=ink, width=4)
            pen.line((x + 22, 16, x, 42), fill=ink, width=3)
        elif kind == "alef":  # a diagonal, an arm that meets it high on the right, a leg that leaves it on the left
            pen.line((x, 16, x + 22, 42), fill=ink, width=5)
            pen.line((x + 20, 16, x + 18, 24), fill=ink, width=4)
            pen.line((x + 18, 24, x + 13, 31), fill=ink, width=3)
            pen.line((x + 6, 24, x + 2, 31), fill=ink, width=3)
            pen.line((x + 2, 31, x + 2, 42), fill=ink, width=4)
        elif kind == "1":
            pen.rectangle((x + 3, 16, x + 6, 42), fill=ink)
        elif kind == "I":  # ends on both sides
            pen.rectangle((x + 4, 12, x + 7, 48), fill=ink)
            pen.rectangle((x, 12, x + 11, 14), fill=ink)
            pen.rectangle((x, 46, x + 11, 48), fill=ink)
        elif kind == "box":
            pen.rectangle((x, 12, x + 36, 48), outline=ink, width=3)
        elif kind == "rule":
            pen.rectangle((0, x, size[0], x + 2), fill=ink)
        elif kind == "word":
            for k in range(3):
                pen.line((x + 24 * k, 18, x + 24 * k + 16, 18, x + 24 * k + 16, 42), fill=ink, width=4)
    return image.rotate(turn, resample=Image.Resampling.BICUBIC, fillcolor=paper).filter(ImageFilter.GaussianBlur(blur))


EMPTY = (("[", 20), ("]", 54), ("word", 90))
MARKED = (("[", 20), ("X", 33), ("]", 60), ("word", 90))


def states(image):
    return [state for _, _, state in bracket_boxes(image)]


class BracketBoxes(unittest.TestCase):
    def test_empty_and_marked(self):
        self.assertEqual(states(piece(*EMPTY)), ["[ ]"])
        self.assertEqual(states(piece(*MARKED)), ["[X]"])

    def test_tilted_blurred_small_and_pale(self):
        for made, state in ((EMPTY, "[ ]"), (MARKED, "[X]")):
            for look in ({"turn": 2.0}, {"turn": -2.0}, {"blur": 1.4}, {"paper": 200, "ink": 130}):
                with self.subTest(state=state, **look):
                    self.assertEqual(states(piece(*made, **look)), [state])
            small = piece(*made)
            self.assertEqual(states(small.resize((130, 32), Image.Resampling.BOX)), [state])

    def test_beside_the_rules_of_a_table(self):
        self.assertEqual(states(piece(("rule", 2), *MARKED, ("rule", 58))), ["[X]"])
        self.assertEqual(states(piece(("rule", 2), *EMPTY, ("rule", 58))), ["[ ]"])

    def test_where_and_in_which_order(self):
        found = bracket_boxes(piece(("[", 20), ("]", 54), ("[", 140), ("X", 153), ("]", 180)))
        self.assertEqual([f[2] for f in found], ["[ ]", "[X]"])
        for (x0, x1, _), (a, b) in zip(found, ((20, 64), (140, 190))):
            self.assertLessEqual(abs(x0 - a), 2)
            self.assertLessEqual(abs(x1 - b), 2)

    def test_a_letter_or_a_figure_in_brackets_is_no_mark(self):
        for sign in ("alef", "1"):
            with self.subTest(sign=sign):
                self.assertEqual(states(piece(("[", 20), (sign, 34), ("]", 62))), ["unsure"])

    def test_a_line_through_an_empty_pair_is_not_clear(self):
        self.assertNotIn("[ ]", states(piece(*EMPTY, ("rule", 30))))

    def test_no_pair(self):
        for drawn in ((("word", 20),), (("[", 20), ("word", 90)), (("]", 20), ("[", 54)), (("I", 20), ("I", 44)), (("box", 20),),
                      (("[", 20), ("]", 200)), ()):
            with self.subTest(drawn=drawn):
                self.assertEqual(bracket_boxes(piece(*drawn)), [])

    def test_too_small_and_blank(self):
        self.assertEqual(bracket_boxes(Image.new("L", (30, 6), 255)), [])
        self.assertEqual(bracket_boxes(Image.new("RGB", (1, 60), "white")), [])


if __name__ == "__main__":
    unittest.main()
