import unittest

import heocr
from tests.synth.office_markdown import BODY, TITLE, box, deck, line, numbering_parts, paragraph, word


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


class OfficeListTests(unittest.TestCase):
    @staticmethod
    def items(*labels, fmt="docx"):
        from heocr.contract import Block, Document

        doc = Document("", 0, fmt, "")
        doc.blocks = [Block(kind="list_item", source="office_xml", label=label, text="עלה ירוק", level=0)
                      for label in labels]
        return doc

    def test_decimal_siblings(self):
        doc = self.items("9.", "10.", "11.")
        self.assertEqual(doc.markdown, "9. עלה ירוק\n\n10. עלה ירוק\n\n11. עלה ירוק\n")
        self.assertEqual(doc.text, "9. עלה ירוק\n10. עלה ירוק\n11. עלה ירוק\n")

    def test_do_not_renumber(self):
        for labels in (("3.", "5."), ("1.", "2.", "1."), ("01.", "02."), ("1)", "2)"),
                       ("א.", "ב."), ("1.1.", "1.2."), ("✓", "➤"), ("7.",)):
            doc = self.items(*labels)
            view = doc.markdown
            doc._literal_labels = True
            self.assertEqual(view, doc.markdown)
        self.assertIn("3\\. ", self.items("3.", "5.").markdown)

    def test_continuations_and_marker_width(self):
        doc = self.items("10.", "•", "◦", "11.")
        doc.blocks[1].level = doc.blocks[2].level = 1
        doc.blocks[1].text = "עלה\nירוק"
        self.assertEqual(doc.markdown, "10. עלה ירוק\n\n    - עלה  \n      ירוק\n\n    - עלה ירוק\n\n11. עלה ירוק\n")

    def test_slide_intro_does_not_flatten_the_children(self):
        num = '<a:pPr><a:buAutoNum type="arabicPeriod"/></a:pPr>'
        bullet = '<a:pPr lvl="2"><a:buChar char="-"/></a:pPr>'
        intro = '<a:pPr lvl="1"><a:buNone/></a:pPr>'
        children = line("נענע", 1800, bullet) + line("זעתר", 1800, bullet)
        lines = line("תבלינים", 2000, num) + line("לדוגמה:", 1800, intro) + children + line("פרחים", 2000, num)
        data = deck(box(lines))
        doc = heocr.extract(data, ocr=False)
        literal = heocr.extract(data, ocr=False, literal_labels=True)
        self.assertEqual(doc.text, literal.text)
        self.assertEqual([b.level for b in doc.blocks[2:4]], [2, 2])
        self.assertIn("1. תבלינים\n\n   לדוגמה:\n\n   - נענע\n\n   - זעתר\n\n2. פרחים", doc.markdown)
        self.assertIn("1\\. תבלינים\n\nלדוגמה:\n\n- נענע\n\n- זעתר\n\n2\\. פרחים", literal.markdown)

    def test_word_xml_and_legacy_view(self):
        num = '<w:numPr><w:ilvl w:val="0"/><w:numId w:val="1"/></w:numPr>'
        parts = numbering_parts()
        data = word(paragraph(), paragraph(BODY, 24, False, False),
                    *(paragraph(t, 24, False, False, extra=num) for t in ("נענע", "זעתר")), **parts)
        doc = heocr.extract(data, ocr=False)
        literal = heocr.extract(data, ocr=False, literal_labels=True)
        self.assertEqual(literal.markdown, TITLE + "\n\n" + BODY + "\n\n• נענע\n\n• זעתר\n")
        self.assertEqual(doc.markdown, "# " + TITLE + "\n\n" + BODY + "\n\n- נענע\n\n- זעתר\n")
        self.assertEqual(doc.text, literal.text)

    def test_preserve_separators_and_other_readers(self):
        doc = self.items("•", "•")
        doc.blocks[0].flags.append("label_suffix_nothing")
        doc.blocks[1].text = "1. שורה"
        self.assertEqual(doc.markdown, "•עלה ירוק\n\n• 1. שורה\n")
        self.assertEqual(self.items("1.", "2.", fmt="pdf").markdown, "1\\. עלה ירוק\n\n2\\. עלה ירוק\n")

    def test_following_indented_text_is_not_a_child(self):
        from heocr.contract import Block

        doc = self.items("•", "•")
        doc.blocks.append(Block("text", text="\t* הערת שוליים"))
        self.assertEqual(doc.markdown, "• עלה ירוק\n\n• עלה ירוק\n\n\t* הערת שוליים\n")
