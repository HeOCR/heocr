import unittest

import heocr
from tests.synth.pdf import PdfPage, TextLine, lines_block, make_pdf

BODY = ["זהו משפט ראשון של הטקסט הרגיל בעמוד", "וזהו משפט שני שממשיך את הפסקה כאן", "והנה שורה שלישית של גוף הטקסט הזה"]
NOTES = [TextLine("1 ראו את החוק הראשון, בעמוד 12.", 545, 300), TextLine("שורת המשך של ההערה הראשונה.", 520, 286),
         TextLine("2 ראו גם את הערה שנייה.", 545, 266)]


def _page(*, rules, notes=NOTES, extra=()):
    lines = lines_block(BODY, top=700) + [*notes, *extra, TextLine("5", 300, 40)]
    return make_pdf([PdfPage(lines=lines, rules=rules)])


class FootnoteZoneTest(unittest.TestCase):
    def read(self, data, **kwargs):
        doc = heocr.extract(data, ocr=False, **kwargs)
        self.assertEqual(heocr.validate(doc.to_dict()), [])
        return doc

    def test_notes_below_a_drawn_rule_are_footnotes_one_per_note(self):
        doc = self.read(_page(rules=[(400, 320, 545, 320)]))
        notes = [b for b in doc.blocks if b.role == "footnote"]
        self.assertEqual([b.text.split("\n")[0][:2] for b in notes], ["1 ", "2 "])
        self.assertIn("שורת המשך", notes[0].text)
        self.assertTrue(all("footnote_zone" in b.flags for b in notes))
        body = [b for b in doc.blocks if b.role == "body"]
        self.assertTrue(any("משפט ראשון" in b.text for b in body))
        self.assertFalse(any("ראו" in b.text for b in body))
        self.assertNotIn("footnote", [b.role for b in doc.blocks if b.text.strip() == "5"])  # the page number stays out of the notes
        self.assertEqual(doc.blocks[-1].text.strip(), "5")

    def test_a_line_of_underscores_is_kept_as_its_own_block(self):
        notes = [TextLine("_" * 20, 545, 320), *NOTES]
        doc = self.read(_page(rules=[], notes=notes))
        separators = [b for b in doc.blocks if "footnote_separator" in b.flags]
        self.assertEqual([b.text for b in separators], ["_" * 20])
        self.assertEqual(sum(1 for b in doc.blocks if "footnote_zone" in b.flags), 2)

    def test_a_rule_in_the_middle_of_text_without_notes_is_not_a_zone(self):
        plain = [TextLine("שורה רגילה אחת מתחת לקו", 545, 300), TextLine("ועוד שורה רגילה אחת", 545, 286)]
        doc = self.read(_page(rules=[(200, 320, 300, 320)], notes=plain))
        self.assertNotIn("footnote", {b.role for b in doc.blocks})

    def test_option_off_keeps_the_old_record(self):
        data = _page(rules=[(400, 320, 545, 320)])
        off = self.read(data, document_roles=False)
        self.assertNotIn("footnote", {b.role for b in off.blocks})


if __name__ == "__main__":
    unittest.main()
