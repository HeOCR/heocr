"""Slanted letters on an upright baseline (the italics programs make in a font without them) are not rotated text."""

import unittest

import heocr
from tests.synth.pdf import PdfPage, TextLine, _advance, lines_block, make_pdf

LINE = "טיפ: העוגה טעימה יותר ביום שני, עם 12 פרוסות."
BODY = ["הספרייה פתוחה בכל יום מלבד שבת, משעה שמונה", "ועד שבע בערב. הכניסה חופשית לכל תושבי העיר."]
SLANTS = (0.25, 0.34, -0.25)  # browsers, Word and LibreOffice, and the other way


def read(*lines, **kwargs):
    # These tests check each line as read; the views would join the two lines of BODY, one wrapped sentence.
    doc = heocr.extract(make_pdf([PdfPage(lines=list(lines), **kwargs)]), ocr=False, join_paragraphs=False)
    assert heocr.validate(doc.to_dict()) == []
    return doc


def run(parts, x, y, size=12.0, rtl=True):
    """Pieces of one line, (text, slant), set one after another as a browser does."""
    out = []
    for text, slant in parts:
        out.append(TextLine(text, x, y, size, rtl, slant=slant))
        wide = sum(_advance(ch) for ch in text) * size / 1000
        x += -wide if rtl else wide
    return out


class SlantedTextTest(unittest.TestCase):
    def test_slanted_lines_are_read_with_their_spaces(self):
        # Without space characters, as many producers write, the spaces come from the gaps alone.
        for slant in SLANTS:
            for spaces in (True, False):
                with self.subTest(slant=slant, spaces=spaces):
                    upright = lines_block(BODY, top=780)
                    doc = read(*upright, TextLine(LINE, 545, 730, slant=slant), TextLine(BODY[1], 545, 700, 18, slant=slant), real_spaces=spaces)
                    self.assertEqual([t for t in doc.text.split("\n") if t], [*BODY, LINE, BODY[1]])
                    self.assertEqual(doc.unread, [])

    def test_a_slanted_word_keeps_its_place_in_an_upright_sentence(self):
        for slant in SLANTS:
            for spaces in (True, False):
                with self.subTest(slant=slant, spaces=spaces):
                    hebrew = run([("אמרנו לו ש", 0), ("הגן", slant), (" פתוח, ו", 0), ("השער הישן", slant), (" סגור.", 0)], 545, 780)
                    english = run([("We said the ", 0), ("old garden", slant), (" is open.", 0)], 50, 740, rtl=False)
                    doc = read(*hebrew, *english, real_spaces=spaces)
                    self.assertEqual([t for t in doc.text.split("\n") if t],
                                     ["אמרנו לו שהגן פתוח, והשער הישן סגור.", "We said the old garden is open."])
                    self.assertEqual(doc.unread, [])

    def test_boxes_are_those_of_the_upright_letters(self):
        upright, slanted = read(TextLine(LINE, 545, 780)), read(TextLine(LINE, 545, 780, slant=0.34))
        for a, b in zip(upright.blocks[0].bbox, slanted.blocks[0].bbox, strict=True):
            self.assertAlmostEqual(a, b, delta=0.6)

    def test_a_slanted_cell_stays_in_its_table(self):
        xs, ys = (100, 250, 400, 545), (780, 750, 720)
        rules = [(xs[0], y, xs[-1], y) for y in ys] + [(x, ys[-1], x, ys[0]) for x in xs]
        rows = [["שם", "תפקיד", "סכום"], ["ספק ראשון", "מנהל גן", "345.60"]]
        lines = [TextLine(text, xs[3 - c] - 4, ys[r] - 20, slant=0.34 * (r + c) % 0.68) for r, row in enumerate(rows) for c, text in enumerate(row)]
        doc = read(*lines, rules=rules)
        (table,) = [b for b in doc.blocks if b.kind == "table"]
        self.assertEqual([[c.text for c in row] for row in table.cells], rows)
        self.assertEqual(doc.unread, [])

    def test_rotated_text_is_still_reported_slanted_or_not(self):
        for slant in (0.0, *SLANTS):
            with self.subTest(slant=slant):
                doc = read(*lines_block(BODY, top=780), TextLine("באלכסון", 400, 500, slant=slant, angle=35))
                self.assertEqual([(u.reason, u.detail) for u in doc.unread], [("rotated_text_not_read", "7 characters drawn at an angle")])
                self.assertNotIn("באלכסון", doc.text)

    def test_a_slanted_vertical_note_is_read_as_one(self):
        for slant in (0.0, *SLANTS):
            with self.subTest(slant=slant):
                doc = read(*lines_block(BODY, top=780), TextLine("הערה ארוכה בשולי הדף", 40, 600, slant=slant, vertical=True), real_spaces=False)
                (note,) = [b for b in doc.blocks if "rotated_text" in b.flags]
                self.assertEqual(note.text, "הערה ארוכה בשולי הדף")

    def test_slanted_pages_stored_turned_are_read(self):
        for turn in (0, 90, 180, 270):
            with self.subTest(turn=turn):
                doc = read(*[TextLine(t, 545, 780 - 20 * n, slant=0.25) for n, t in enumerate([*BODY, LINE])], turn=turn, real_spaces=False)
                self.assertEqual([t for t in doc.text.split("\n") if t], [*BODY, LINE])


if __name__ == "__main__":
    unittest.main()
