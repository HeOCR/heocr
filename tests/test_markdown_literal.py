"""Printed characters that Markdown would take for its own marks. Invented text only."""

import unittest

import heocr
from heocr.contract import Block, Cell, Document
from tests.synth.pdf import PdfPage, lines_block, make_pdf


def markdown(*blocks):
    return Document("0" * 64, 1, "docx", "synthetic", 0, [], list(blocks)).markdown


def text(value, **kw):
    return Block("text", value, source="office_xml", **kw)


class MarkdownLiteralTest(unittest.TestCase):
    def test_clause_numbers_and_a_minus_from_a_pdf(self):
        # A viewer shows "3." and "5." as 3 and 4, and turns the minus into a bullet.
        lines = ["3. המציע יגיש את הצעתו במועד", "5. ההצעה תוגש במעטפה סגורה", "- 1,500 יתרת זכות", "* המחיר אינו כולל מע״מ"]
        out = heocr.extract(make_pdf([PdfPage(lines=lines_block(lines, leading=40))]), ocr=False).markdown
        for line in ("3\\. המציע", "5\\. ההצעה", "\\- 1,500", "\\* המחיר"):
            self.assertIn("\n" + line, out)

    def test_marks_that_would_disappear(self):
        for value, expected in [
            ("השטח הוא 5*3*2 מטר", "השטח הוא 5\\*3\\*2 מטר"),
            ("קובץ __main__ כאן", "קובץ \\_\\_main\\_\\_ כאן"),
            ("ימולא על ידי <name> בלבד", "ימולא על ידי \\<name> בלבד"),
            ("הקלידו &lt; או &#35;", "הקלידו \\&lt; או \\&#35;"),
            ("הריצו `ls` ואז `cd`", "הריצו \\`ls\\` ואז \\`cd\\`"),
            (r"C:\_old\*", r"C:\\_old\\*"),
            ("ראו [כאן](עמוד 3)", "ראו \\[כאן](עמוד 3)"),
            ("[1]: הערה ידנית", "\\[1]: הערה ידנית"),
            ("# לא כותרת", "\\# לא כותרת"),
            ("> חץ", "\\> חץ"),
            ("שם\n________\nכתובת\n-----\n=====", "שם  \n\\________  \nכתובת  \n\\-----  \n\\====="),
        ]:
            with self.subTest(value=value):
                self.assertEqual(markdown(text(value)), expected + "\n")

    def test_ordinary_text_is_left_alone(self):
        for value in ("סכום: 1,250.50 ש\"ח", "5 * 3 = 15", "snake_case_name", "3 < 5 & 7 > 2", "12.3.2024 היה יום שלישי",
                      "סעיף (א) [ראו להלן]", "- פריט ברשימה", "C:\\תיקייה", "שם: ________", "שם: ____, גיל: ____"):
            with self.subTest(value=value):
                self.assertEqual(markdown(text(value)), value + "\n")

    def test_note_marks_cells_and_headings(self):
        ref = [{"kind": "footnote", "id": "1", "offset": 5}]
        self.assertEqual(markdown(text("5*3*2 מטר", note_refs=ref)), "5\\*3\\*2[^1] מטר\n")
        self.assertIn("| 5\\*3\\*2 | 3. א\\|ב |", markdown(Block("table", cells=[[Cell("5*3*2"), Cell("3. א|ב")]], source="office_xml")))
        self.assertEqual(markdown(Block("heading", "3. כללי *חשוב*", level=2, source="office_xml")), "## 3. כללי \\*חשוב\\*\n")


if __name__ == "__main__":
    unittest.main()
