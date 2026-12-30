import unittest

import heocr
from tests.synth.office_markdown import BODY, TITLE, box, deck, line, paragraph, word


class OfficeTitleTests(unittest.TestCase):
    prose = paragraph(BODY, 24, False, False)
    content = box(line(BODY, 2000), 180)

    def test_word_size_or_spacing(self):
        for title in (paragraph(), paragraph(size=24, spacing=240)):
            doc = heocr.extract(word(title, self.prose), ocr=False)
            self.assertEqual(doc.text, TITLE + "\n" + BODY + "\n")
            self.assertEqual(doc.markdown, "# " + TITLE + "\n\n" + BODY + "\n")
            self.assertIn("office_visual_title", doc.blocks[0].flags)

    def test_slide(self):
        doc = heocr.extract(deck(box(line(TITLE)) + self.content), ocr=False)
        self.assertEqual(doc.text, TITLE + "\n" + BODY + "\n")
        self.assertIn("# " + TITLE, doc.markdown)
        self.assertEqual([(b.kind, b.level) for b in doc.blocks], [("heading", 1), ("text", None)])

    def test_do_not_guess(self):
        for text in ("מה צבע העץ?", "תאריך מילוי השאלון", "12 בדצמבר 2031", "ג. סדר הפעולות בגינה",
                     "2. עצים בגינה", "שם בעל הגינה", "האם העץ ירוק", "פרטי המבקש:", "כתבו את התשובה", "תודה על הסיור בגינה"):
            for file in (word(paragraph(text), self.prose), deck(box(line(text)) + self.content)):
                with self.subTest(text=text):
                    self.assertNotIn("heading", [b.kind for b in heocr.extract(file, ocr=False).blocks])

    def test_require_clear_separation(self):
        slide = box(line(TITLE)) + self.content
        for file in (word(paragraph()), word(paragraph(center=False), self.prose),
                     word(paragraph(bold=False), self.prose), word(paragraph(size=24), self.prose),
                     word(paragraph(), paragraph("סיפורים מרחבי העולם"), self.prose),
                     word(paragraph(), self.prose, paragraph(), self.prose),
                     deck(slide, slide), deck(box(line(TITLE, 2000)) + self.content),
                     deck(box(line(TITLE)) + box(line("סיפורים מרחבי העולם"), 30) + self.content),
                     deck(box(line(TITLE), 160) + self.content)):
            self.assertNotIn("heading", [b.kind for b in heocr.extract(file, ocr=False).blocks])

    def test_explicit_level_has_priority(self):
        doc = heocr.extract(word(paragraph(extra='<w:outlineLvl w:val="2"/>'), self.prose), ocr=False)
        self.assertEqual(doc.blocks[0].level, 3)
        self.assertNotIn("office_visual_title", doc.blocks[0].flags)

    def test_do_not_promote_furniture_or_split_a_page(self):
        new_page = '<w:pageBreakBefore/>'
        doc = heocr.extract(word(paragraph(), self.prose, paragraph(extra=new_page), self.prose), ocr=False)
        self.assertEqual([b.kind for b in doc.blocks], ["text"] * 4)
        self.assertEqual(doc.text, (TITLE + "\n" + BODY + "\f") + TITLE + "\n" + BODY + "\n")
        slide = box(line(TITLE)) + box(line("קצב הצמיחה בגינה"), 90) + self.content
        self.assertNotIn("heading", [b.kind for b in heocr.extract(deck(slide), ocr=False).blocks])
