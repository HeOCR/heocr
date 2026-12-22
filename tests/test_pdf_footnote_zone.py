import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import heocr
from heocr import cli
from heocr.pdf import document_roles
from tests.synth.pdf import PdfPage, TextLine, _advance, make_pdf

BODY = ["זהו משפט ראשון של הטקסט הרגיל בעמוד", "וזהו משפט שני שממשיך את הפסקה כאן", "והנה שורה שלישית של גוף הטקסט הזה"]
REFERENCES = [TextLine(str(i + 1), 544 - sum(map(_advance, BODY[i])) * 12 / 1000, 705 - 18 * i, 7) for i in (0, 1)]  # raised at the end of its line
NOTES = [TextLine("1 ראו את החוק הראשון, בעמוד 12.", 545, 300, 9), TextLine("שורת המשך של ההערה הראשונה.", 520, 286, 9),
         TextLine("2 ראו גם את הערה שנייה.", 545, 266, 9)]
RULE = (400, 320, 545, 320)


def _body(top=700):
    return [TextLine(text, 545, top - i * 18, 12) for i, text in enumerate(BODY)]


def _page(*lines, rules=(), references=REFERENCES):
    return PdfPage(lines=[*_body(), *references, *lines, TextLine("5", 300, 40)], rules=list(rules))


def _text(*rows, x=545, size=12):
    return [TextLine(text, x, y, size) for text, y in rows]


class FootnoteZoneTest(unittest.TestCase):
    def read(self, *pages, **kwargs):
        doc = heocr.extract(make_pdf(list(pages)), ocr=False, **kwargs)
        self.assertEqual(heocr.validate(doc.to_dict()), [])
        return doc

    def notes(self, doc, page=0):
        return [b for b in doc.blocks if b.page == page and "footnote_zone" in b.flags]

    def test_notes_below_a_drawn_rule_are_footnotes_one_per_note(self):
        doc = self.read(_page(*NOTES, rules=[RULE]))
        notes = self.notes(doc)
        self.assertEqual([b.text[:2] for b in notes], ["1 ", "2 "])
        self.assertTrue(all(b.role == "footnote" for b in notes))
        self.assertIn("שורת המשך", notes[0].text)
        self.assertTrue(any("משפט ראשון" in b.text for b in doc.blocks if b.role == "body"))
        self.assertNotIn("footnote", [b.role for b in doc.blocks if b.text.strip() == "5"])  # the page number
        self.assertEqual(doc.blocks[-1].text.strip(), "5")

    def test_a_percentage_or_a_decimal_is_not_a_note_number(self):
        for first, second in (("1.9%", "2.2%"), ("1,9", "2,2"), ("1%", "2%")):
            with self.subTest(first):
                rows = _text((first, 300), (second, 286), ("לפי נתוני סוף השנה", 266), size=9)
                self.assertEqual(self.notes(self.read(_page(*rows, rules=[RULE]))), [])
        for first in ("1. ראו את החוק הראשון", "1.ראו את החוק הראשון", "1, ראו את החוק הראשון"):
            with self.subTest(first):
                self.assertEqual(len(self.notes(self.read(_page(TextLine(first, 545, 300, 9), rules=[RULE])))), 1)

    def test_a_line_of_underscores_is_kept_as_its_own_block(self):
        doc = self.read(_page(TextLine("_" * 20, 545, 320), *NOTES))
        self.assertEqual([b.text for b in doc.blocks if "footnote_separator" in b.flags], ["_" * 20])
        self.assertEqual(len(self.notes(doc)), 2)

    def test_no_text_is_lost_or_repeated(self):
        data = make_pdf([_page(*NOTES, rules=[RULE])])
        words = [sorted(" ".join(b.text for b in heocr.extract(data, ocr=False, document_roles=on).blocks).split()) for on in (True, False)]
        self.assertEqual(*words)

    def test_a_page_whose_notes_only_go_on_uses_the_separator_proved_on_another(self):
        more = _text(("המשך ההערה מן העמוד הקודם", 300), ("ועוד שורה של אותה הערה", 286), size=9)
        doc = self.read(_page(*NOTES, rules=[RULE]), _page(*more, rules=[RULE], references=()))
        self.assertEqual(["\n".join(b.text for b in self.notes(doc, 1))], ["המשך ההערה מן העמוד הקודם\nועוד שורה של אותה הערה"])
        alone = self.read(_page(*more, rules=[RULE], references=()))
        self.assertEqual(self.notes(alone), [])

    def test_the_authors_starred_note_comes_before_the_first(self):
        star = _text(("* המחבר הוא חוקר בתחום", 306), size=9)
        self.assertEqual(self.notes(self.read(_page(*star, *[TextLine(n.text, n.x, n.y - 14, 9) for n in NOTES], rules=[RULE])))[0].text, star[0].text)
        form = _text(("* שדה חובה", 306), ("יש למלא את כל הפרטים", 290), size=9)
        self.assertEqual(self.notes(self.read(_page(*form, rules=[RULE]))), [])

    def test_a_rule_under_one_column_leaves_the_other_column_alone(self):
        words = ["טקסט רגיל בעמודה זו", "ממשיך כאן בשורה נוספת", "ועוד שורה של אותה עמודה"]
        for name, notes_x, other_x, rule in (("right", 545, 270, (450, 300, 545, 300)), ("left", 270, 545, (175, 300, 270, 300))):
            with self.subTest(name):
                column = [TextLine(words[i % 3], notes_x, 700 - 18 * i, 12) for i in range(21)]
                other = [TextLine("עמודה אחרת " + words[i % 3][:12], other_x, 700 - 18 * i, 12) for i in range(33)]
                calls = [TextLine(str(i + 1), notes_x - 1 - sum(map(_advance, words[i])) * 12 / 1000, 705 - 18 * i, 7) for i in (0, 1)]
                notes = [TextLine("1 ראו את החוק הראשון", notes_x, 286, 9), TextLine("2 ראו גם את השני", notes_x, 272, 9)]
                doc = self.read(PdfPage(lines=[*column, *other, *calls, *notes], rules=[rule]))
                self.assertEqual([b.text for b in self.notes(doc)], [n.text for n in notes])
                self.assertEqual(sum("עמודה אחרת" in line.text for b in doc.blocks if b.role == "body" for line in b.lines), 33)

    def test_an_underline_is_not_a_separator_even_above_a_cited_number(self):
        lines = _text(("תנאים כלליים", 324), ("1. המבקש ימסור את המסמכים", 300), ("2. המשרד ישיב בתוך חודש", 282))
        width = sum(map(_advance, "תנאים כלליים")) * 12 / 1000
        for y in (321, 325):  # under the letters, and through their foot
            with self.subTest(y):
                doc = self.read(_page(*lines, rules=[(545 - width, y, 545, y)]))
                self.assertEqual(self.notes(doc), [])

    def test_the_zone_ends_at_a_rule_across_the_page(self):
        box = _text(("כתבו: צוות המחלקה", 236), ("לפרטים נוספים יש לפנות למוקד", 220))
        frame = [(50, 250, 545, 250), (50, 212, 545, 212), (50, 212, 50, 250), (545, 212, 545, 250)]
        doc = self.read(_page(*NOTES, *box, rules=[RULE, *frame]))
        self.assertEqual([b.text[:2] for b in self.notes(doc)], ["1 ", "2 "])
        outside = "\n".join(b.text for b in doc.blocks if b.role != "footnote")
        self.assertTrue(all(line.text in outside for line in box))

    def test_a_link_underlined_across_the_page_does_not_end_the_zone(self):
        link = "www.example.org/" + "a" * 70
        width = sum(map(_advance, link)) * 9 / 1000
        self.assertGreater(width, .6 * 595)
        notes = [NOTES[0], TextLine(link, 545 - width, 286, 9, rtl=False), NOTES[2]]
        doc = self.read(_page(*notes, rules=[RULE, (545 - width, 287, 545, 287)]))
        found = "\n".join(b.text for b in self.notes(doc))
        self.assertTrue(all(note.text in found for note in notes), found)

    def test_a_page_number_above_the_bottom_margin_is_not_a_note(self):
        for number in ("| 9 |", "- 9 -", "9"):
            with self.subTest(number):
                doc = self.read(PdfPage(lines=[*_body(), *REFERENCES, *NOTES, TextLine(number, 440, 120, 9, rtl=False)], rules=[RULE]))
                self.assertEqual(len(self.notes(doc)), 2)
                self.assertNotIn("9", "".join(b.text for b in self.notes(doc)))

    def test_body_text_framed_by_a_rule_like_the_notes_rule_stays_body(self):
        framed = _text(("המשרד מעיר כי הדבר טעון תיקון", 300), ("ויש להשלים אותו בתוך שנה", 282))
        doc = self.read(_page(*NOTES, rules=[RULE]), _page(*framed, rules=[RULE], references=()))
        self.assertEqual(self.notes(doc, 1), [])

    def test_a_line_that_heads_no_notes_leaves_the_body_alone(self):
        blank = TextLine("_" * 24, 545, 320)
        items = _text(("1. המבקש ימסור את המסמכים", 300), ("2. המשרד ישיב בתוך חודש", 282), ("3. הערעור יוגש בכתב", 264))
        cases = {
            "signature line and labels": ([blank, *_text(("חתימת המבקש", 304), ("תאריך ההגשה", 288))], ()),
            "letter signature": ([*_text(("בכבוד רב,", 345)), blank, *_text(("ישראל ישראלי", 304), ("מנהל המחלקה", 288))], ()),
            "drawn letter signature": (_text(("בכבוד רב,", 345), ("ישראל ישראלי", 304), ("מנהל המחלקה", 288)), [RULE]),
            "signature line, then a number": ([blank, *_text(("חתימה", 304), ("12 ימים לאחר מכן יישלח אישור", 288))], ()),
            "underlined heading and text": (_text(("פרק שני", 324), ("הטקסט של הפרק מתחיל כאן", 300), ("וממשיך בשורה נוספת", 282)), [(480, 320, 545, 320)]),
            "underlined heading and list": ([*_text(("תנאים", 324)), *items], [(480, 320, 545, 320)]),
            "section divider and list": (items, [(445, 320, 545, 320)]),
            "letterhead rule and date": (_text(("22 בדצמבר 2026", 560), ("לכבוד", 540), ("משרד הפנים", 522)), [(300, 580, 545, 580)]),
        }
        for name, (lines, rules) in cases.items():
            with self.subTest(name):
                doc = self.read(_page(*lines, rules=rules, references=()))
                self.assertEqual([b.text for b in doc.blocks if b.role == "footnote"], [])

    def test_a_heading_line_above_real_notes_gives_only_the_notes(self):
        section = _text(("תנאים", 504), ("1. המבקש ימסור את המסמכים", 480), ("2. המשרד ישיב בתוך חודש", 462))
        doc = self.read(_page(*section, *NOTES, rules=[(480, 500, 545, 500), RULE]))
        self.assertEqual([b.text[:6] for b in self.notes(doc)], ["1 ראו ", "2 ראו "])

    def test_option_off_keeps_the_old_record(self):
        doc = self.read(_page(*NOTES, rules=[RULE]), document_roles=False)
        self.assertNotIn("footnote", {b.role for b in doc.blocks})

    def test_its_own_switch_leaves_the_other_roles_on(self):
        page = _page(*NOTES, rules=[RULE])
        self.assertEqual(len(self.notes(self.read(page))), 2)
        with patch("heocr.pdf.document_roles.apply", wraps=document_roles.apply) as roles:
            doc = self.read(page, footnote_zones=False)
        roles.assert_called_once()
        self.assertEqual(self.notes(doc), [])

    def test_the_command_line_has_the_switch(self):
        for arguments, count in (([], 2), (["--no-footnote-zones"], 0)):
            with self.subTest(arguments), tempfile.TemporaryDirectory() as folder:
                source = Path(folder, "a.pdf")
                source.write_bytes(make_pdf([_page(*NOTES, rules=[RULE])]))
                with patch("sys.stdout", new_callable=io.StringIO) as out:
                    cli.main([str(source), "--no-ocr", "--format", "json", *arguments])
                self.assertEqual(sum("footnote_zone" in block["flags"] for block in json.loads(out.getvalue())["blocks"]), count)


if __name__ == "__main__":
    unittest.main()
