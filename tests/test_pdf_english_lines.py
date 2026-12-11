"""English sentences with Hebrew in them, in PDF text layers: they run left to right (``lines._english_lines``)."""

import unittest

import heocr
from tests.synth.pdf import PdfPage, TextLine, make_pdf

SIZE = 10.0
LEADING = 14.0
LEFT, RIGHT = 60.0, 535.0


def page(*paragraphs: tuple[str, list[str]], gap: float = 20.0) -> PdfPage:
    """A page of paragraphs, each a direction and its lines, set at the margin it starts at."""
    lines, y = [], 780.0
    for direction, texts in paragraphs:
        for text in texts:
            rtl = direction == "rtl"
            lines.append(TextLine(text, RIGHT if rtl else LEFT, y, SIZE, rtl=rtl))
            y -= LEADING
        y -= gap
    return PdfPage(lines=lines)


def read(*paragraphs, **options) -> list[tuple[str, str]]:
    doc = heocr.extract(make_pdf([page(*paragraphs)]), ocr=False, **options)
    return [(line.text, line.direction) for block in doc.blocks for line in block.lines or []]


ENGLISH = [
    "The club met nine times this spring and planted more than three hundred",
    "seedlings along the river path. Most of them survived the dry week.",
]
HEBREW = [
    "הגן נפתח בבוקר, ושביל ארוך מוביל ממנו אל הבריכה הקטנה שליד השער.",
    "בערב סוגרים את השער, והשומר הולך הביתה לאורך הנחל.",
]
NAMES = [
    "Our partner group, גינת הנחל, sent twelve members to help us on the",
    "last weekend. They brought tools, seeds and a very good lemon cake.",
]
BRACKETS = [
    "Write to Dana Golan (דנה גולן) at garden@example.org, or leave a note",
    "in the box by the shed. The next meeting is on Tuesday, at 18:00.",
]


class EnglishLinesTest(unittest.TestCase):
    def same(self, *paragraphs) -> None:
        """Every line is read as it was set."""
        self.assertEqual(read(*paragraphs), [(text, direction) for direction, texts in paragraphs for text in texts])

    def test_an_english_page_with_hebrew_names(self) -> None:
        self.same(("ltr", ENGLISH), ("ltr", NAMES), ("ltr", BRACKETS))

    def test_one_paragraph_is_one_block(self) -> None:
        doc = heocr.extract(make_pdf([page(("ltr", ENGLISH), ("ltr", BRACKETS))]), ocr=False)
        self.assertEqual([(b.direction, b.text) for b in doc.blocks], [("ltr", "\n".join(ENGLISH)), ("ltr", "\n".join(BRACKETS))])
        self.assertEqual(heocr.validate(doc.to_dict()), [])

    def test_an_english_paragraph_in_a_hebrew_document(self) -> None:
        self.same(("rtl", HEBREW), ("ltr", NAMES), ("rtl", HEBREW), ("ltr", BRACKETS), ("rtl", HEBREW * 3))

    def test_hebrew_lines_with_english_stay_right_to_left(self) -> None:
        self.same(
            ("rtl", HEBREW),
            ("rtl", ["כתבו אל Dana Golan בכתובת garden@example.org, או השאירו פתק.", "התוכנה Garden Planner, מבית Green Fields, פועלת היטב."]),
            ("rtl", ["Garden Planner for Small Balconies, מדריך", "המהדורה של Almond Press and Sons יצאה באביב"]),
        )

    def test_a_mostly_english_hebrew_line_stays_right_to_left(self) -> None:
        # The comma and the full stop stand left of the text they end: a right-to-left line.
        lines = ["הספר The Slow Garden and Its Keeper, מאת Alice Ward."]
        self.same(("rtl", HEBREW * 3), ("rtl", lines))

    def test_an_english_line_ending_in_a_number_and_full_stop_runs_left_to_right(self) -> None:
        # The full stop stands right of "10:26" and right of "84.90 ₪": the end of a left-to-right line.
        for line in ("Archive 2: תיק ידני [Ref P-8] was copied at 10:26.",
                     "Notice (אזור ג) Route T-7 remains open until 18:02.",
                     "Survey 12: העתק (North Row 6) costs 84.90 ₪."):
            with self.subTest(line=line):
                self.same(("rtl", HEBREW * 3), ("ltr", [line]))

    def test_an_english_line_with_two_marks_and_a_longer_hebrew_phrase(self) -> None:
        self.same(("rtl", HEBREW * 3), ("ltr", ["Run Lab Q-5 (בדיקה חוזרת), with 3 readings."]))

    def test_a_hebrew_line_ending_in_a_number_and_full_stop_stays_right_to_left(self) -> None:
        self.same(("rtl", HEBREW * 3), ("rtl", ["הוגש לתיק Annex R-14 ביום שני בשעה 10:26."]))
        self.same(("rtl", HEBREW * 3), ("rtl", ["הקובץ Field Log Q-17 נשמר בעלות 84.90 ₪."]))

    def test_a_citation_wrapped_in_a_hebrew_paragraph_stays_right_to_left(self) -> None:
        self.same(("rtl", [HEBREW[0], "ראו Ward and Miller on the history of small gardens by the river", HEBREW[1]]))

    def test_a_right_to_left_citation_set_at_the_left_margin_stays(self) -> None:
        # Left-aligned Hebrew: the edges look like English ones, the full stop at the left end does not.
        texts = ["ראו Ward and Miller on the history of small gardens by the", "River, Almond Press."]
        lines = page(("rtl", HEBREW)).lines
        for k, text in enumerate(texts):
            width = sum(0.25 if ch == " " else 0.5 for ch in text) * SIZE
            lines.append(TextLine(text, LEFT + width, 700.0 - k * LEADING, SIZE))
        doc = heocr.extract(make_pdf([PdfPage(lines=lines)]), ocr=False)
        self.assertIn(texts[0], [line.text for block in doc.blocks for line in block.lines])

    def test_a_loose_full_stop_in_a_justified_hebrew_note_is_no_evidence(self) -> None:
        # On the page: "ןורמ םג . Stone, 2015; Alice Ward, The Garden 30", the stop apart from both its words.
        glyphs, x = [], LEFT
        for part, gap in (("ןורמ", 3.5), ("םג", 1.8), (".", 5.0), ("Stone,", 3.5), ("2015;", 3.5), ("Alice", 3.5), ("Ward,", 3.5),
                          ("The", 3.5), ("Garden", 3.5), ("30", 0.0)):
            for ch in part:
                glyphs.append((ch, x, 700.0))
                x += 6.0
            x += gap
        lines = [TextLine(HEBREW[0], x, 700.0 - k * LEADING, 12.0) for k in (1, 2)]
        doc = heocr.extract(make_pdf([PdfPage(glyphs=glyphs, lines=lines)]), ocr=False)
        self.assertEqual(doc.blocks[0].lines[0].direction, "rtl")
        self.assertTrue(doc.blocks[0].lines[0].text.startswith("Stone,"), doc.blocks[0].lines[0].text)

    def test_a_label_before_english_stays_right_to_left(self) -> None:
        self.same(("ltr", ENGLISH * 2), ("rtl", ["פרטים: Dana Golan, Head of Garden Development"]))

    def test_an_english_cell_in_a_hebrew_table(self) -> None:
        english = ["This paper is made by Dana", "(דנה גולן), of רחוב הדקל, and her", "two friends."]
        hebrew = ["הסכם זה נערך בין", "דנה ובין שני", "חברים."]
        lines = [TextLine(t, 70, 700 - i * LEADING, SIZE, rtl=False) for i, t in enumerate(english)]
        lines += [TextLine(t, 520, 700 - i * LEADING, SIZE) for i, t in enumerate(hebrew)]
        lines += [TextLine("כל צד שומר עותק.", 520, 640, SIZE), TextLine("Each side keeps a copy.", 70, 640, SIZE, rtl=False)]
        rules = [(60, y, 530, y) for y in (720, 660, 620)] + [(x, 620, x, 720) for x in (60, 295, 530)]
        doc = heocr.extract(make_pdf([PdfPage(lines=lines, rules=rules)]), ocr=False)
        table, = [b for b in doc.blocks if b.kind == "table"]
        self.assertIn("\n".join(english), [cell.text for row in table.cells for cell in row])
        self.assertIn("\n".join(hebrew), [cell.text for row in table.cells for cell in row])

    def test_a_number_beside_hebrew_in_an_english_line(self) -> None:
        self.same(("ltr", ENGLISH), ("ltr", ["The fair (רחוב הדקל 5) opens at noon, and the bus stops at the gate."]),
                  ("ltr", ["The song (שיר 12 לחורף) is sung at the end of the evening."]))

    def test_a_bracket_inside_a_hebrew_phrase(self) -> None:
        self.same(("ltr", ENGLISH), ("ltr", ["The sign says גן הפרחים (הישן) in large letters, and it is green."]))

    def test_a_bracket_before_a_closing_quote(self) -> None:
        from heocr.pdf.lines import logical_text
        from tests.test_pdf_lines import HUG, WORD_SPACE, visual

        # The library gives the mirrored "(" for the closing bracket.
        for closing, stored in (("”", "("), ('"', "("), ("“", ")")):
            with self.subTest(closing=closing, stored=stored):
                atoms = visual("She", WORD_SPACE, "said", WORD_SPACE, "“small", WORD_SPACE, "(", HUG, "ןטק", HUG, stored, HUG, closing, HUG, ";", WORD_SPACE, "then", WORD_SPACE, "left.")
                self.assertEqual(logical_text(atoms, ltr=True)[0], f"She said “small (קטן){closing}; then left.")
        opening = visual("See", WORD_SPACE, "(", HUG, '"', HUG, "ןטק", HUG, '"', HUG, ")", WORD_SPACE, "here")
        self.assertEqual(logical_text(opening, ltr=True)[0], 'See ("קטן") here')

    def test_a_bracket_after_a_full_stop(self) -> None:
        self.same(("ltr", ENGLISH), ("ltr", ["Alon, T. (n.d.). שבילי הגן. Read on 8 March 2027, from the library in town."]))

    def test_a_line_of_names_follows_the_document(self) -> None:
        self.same(("ltr", ENGLISH), ("ltr", ["Dana Golan (דנה גולן)"]))
        self.assertEqual(read(("rtl", HEBREW), ("rtl", ["דנה גולן (Dana Golan)"]))[-1][1], "rtl")

    def test_before_hebrew(self) -> None:
        glyphs, x = [], 60.0
        for word, gap in (("part", 2.6), ("of", 1.6), ("ןגה", 2.6), ("too", 0.0)):
            for ch in word:
                glyphs.append((ch, x, 700.0))
                x += 6.0
            x += gap
        english = [TextLine(text, 60, 660 - 14 * k, rtl=False) for k, text in enumerate(ENGLISH)]
        doc = heocr.extract(make_pdf([PdfPage(glyphs=glyphs, lines=english)]), ocr=False)
        self.assertIn("part of הגן too", [line.text for block in doc.blocks for line in block.lines])


if __name__ == "__main__":
    unittest.main()
