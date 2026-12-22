from collections import Counter
import unittest

import heocr
from heocr.contract import Block, Document, Line, Page
from heocr.pdf.document_roles import apply
from tests.synth.pdf import PdfPage, TextLine, make_pdf


class DocumentRolesTest(unittest.TestCase):
    def test_roles_and_docx_fields_are_on_by_default_and_can_be_turned_off(self):
        lines = [TextLine("כותרת עליונה", 520, 820), TextLine("שורת תוכן ראשונה", 520, 720), TextLine("שורת תוכן נוספת", 520, 695),
                 TextLine("1 הערה לדוגמה", 520, 65)]
        data = make_pdf([PdfPage(lines=lines), PdfPage(lines=lines[:3] + [TextLine("2 הערה אחרת", 520, 65)])])
        default = heocr.extract(data, ocr=False)
        self.assertEqual([b.role for b in default.blocks], [b.role for b in heocr.extract(data, ocr=False, document_roles=True).blocks])
        self.assertIn("header", [b.role for b in default.blocks])
        self.assertNotIn("footnote", {b.role for b in heocr.extract(data, ocr=False, document_roles=False).blocks})
        self.assertIn("footnote", {b.role for b in default.blocks})
        self.assertEqual(default.text, heocr.extract(data, ocr=False, document_roles=False).text)

    def test_pdf_api_tags_furniture_and_keeps_page_text_in_order(self):
        lines = [
            TextLine("כותרת המדגם", 520, 806),
            TextLine("שורת תוכן ראשונה", 520, 720),
            TextLine("שורת תוכן נוספת", 520, 695),
            TextLine("1 הערה לדוגמה", 520, 65),
            TextLine("מהדורה ניסיונית", 520, 24),
        ]
        data = make_pdf([PdfPage(lines=lines), PdfPage(lines=lines[:3] + [TextLine("2 הערה אחרת", 520, 65)] + lines[4:])])  # the running margin lines repeat; the notes differ
        baseline = heocr.extract(data, ocr=False, document_roles=False)
        candidate = heocr.extract(data, ocr=False, document_roles=True)
        self.assertNotIn("footnote", [b.role for b in baseline.blocks])  # the footnote role is this pass's
        self.assertEqual([b.role for b in candidate.blocks[:5]], ["header", "body", "body", "footnote", "footer"])
        self.assertEqual(candidate.text, baseline.text)
        self.assertEqual(candidate.pages[0].flags[-1], "document_roles_ordered")
        self.assertEqual(heocr.validate(candidate.to_dict()), [])

    def test_splits_geometry_lines_without_losing_the_original_log(self):
        lines = [Line("Footer", [20, 480, 90, 489], "ltr"),
                 Line("Body first", [20, 80, 90, 91], "ltr"),
                 Line("Heading", [20, 18, 90, 27], "ltr"),
                 Line("Body next", [20, 120, 90, 131], "ltr"),
                 Line("1 A note", [20, 457, 90, 466], "ltr")]
        mixed = Block(kind="text", text="\n".join(line.text for line in lines), page=0, source="ocr",
                      ocr={"status": "unverified"}, bbox=[20, 18, 90, 489], lines=lines,
                      checks={"test": True}, repairs=[{"rule": "fixture"}])
        again = Block(kind="text", text=mixed.text, page=1, source="ocr", ocr={"status": "unverified"}, bbox=list(mixed.bbox),
                      lines=[Line(l.text, list(l.bbox), l.direction) for l in lines])
        doc = Document("a"*64, 0, "png", "image", pages=[Page(0, 300, 500, "T5", "ocr"), Page(1, 300, 500, "T5", "ocr")], blocks=[mixed, again])
        plain = doc.text
        apply(doc)
        self.assertEqual(doc.text, plain)
        self.assertEqual(Counter(line.text for b in doc.blocks for line in b.lines),
                         Counter(line.text for line in lines + lines))
        first = [b for b in doc.blocks if b.page == 0]
        self.assertEqual([b.role for b in first], ["header", "body", "body", "footnote", "footer"])
        self.assertEqual([b.text for b in first], ["Heading", "Body first", "Body next", "1 A note", "Footer"])
        body = next(b for b in first if b.role == "body")
        self.assertEqual(body.checks, {"test": True})
        self.assertEqual(sum(len(b.repairs) for b in first), 1)
        self.assertTrue(all(b.ocr["status"] == "unverified" for b in doc.blocks))

    def test_header_needs_repetition_a_one_off_title_stays_body(self):
        body = [TextLine("שורת תוכן ראשונה", 520, 720), TextLine("שורת תוכן נוספת", 520, 695), TextLine("עוד שורת תוכן", 520, 670)]
        title_page = PdfPage(lines=[TextLine("כותרת המסמך", 520, 810)] + body)  # a title on page 1 only
        other = PdfPage(lines=body)
        doc = heocr.extract(make_pdf([title_page, other, other]), ocr=False)
        self.assertEqual({b.role for b in doc.blocks}, {"body"})

    def test_running_header_on_every_page_gets_its_role_even_with_changing_numbers(self):
        body = [TextLine("שורת תוכן ראשונה", 520, 720), TextLine("שורת תוכן נוספת", 520, 695), TextLine("עוד שורת תוכן", 520, 670)]
        pages = [PdfPage(lines=[TextLine(f"דוח שנתי עמוד {n}", 520, 810)] + body) for n in range(1, 4)]
        doc = heocr.extract(make_pdf(pages), ocr=False)
        self.assertEqual([b.text for b in doc.blocks if b.role == "header"], ["דוח שנתי עמוד 1", "דוח שנתי עמוד 2", "דוח שנתי עמוד 3"])

    def test_single_page_memo_gets_no_header_or_footer_from_geometry(self):
        lines = [TextLine("תזכיר פנימי", 520, 810), TextLine("שורת תוכן ראשונה", 520, 720), TextLine("שורת תוכן נוספת", 520, 695),
                 TextLine("עמוד 1", 520, 24)]
        doc = heocr.extract(make_pdf([PdfPage(lines=lines)]), ocr=False)
        self.assertEqual({b.role for b in doc.blocks}, {"body"})

    def test_top_body_title_keeps_original_order(self):
        data = make_pdf([PdfPage(lines=[TextLine("כותרת צמודה", 520, 806),
                                         TextLine("טקסט סמוך", 520, 787),
                                         TextLine("פסקה שניה", 520, 760)])])
        baseline = heocr.extract(data, ocr=False)
        candidate = heocr.extract(data, ocr=False, document_roles=True)
        self.assertEqual(candidate.to_dict(), baseline.to_dict())


    def test_declared_phone_is_skipped_even_with_margin_like_boxes(self):
        lines = [Line("Heading", [10, 10, 60, 24]), Line("Body", [10, 90, 70, 102]),
                 Line("Body again", [10, 120, 80, 135])]
        block = Block(kind="text", text="\n".join(line.text for line in lines), page=0, source="ocr",
                      ocr={"status": "unverified"}, bbox=[10, 10, 80, 135], lines=lines)
        doc = Document("a"*64, 0, "png", "image", pages=[Page(0,300,500,"T5","ocr")],
                       blocks=[block], _ocr_settings={"capture_type":"pixel"})
        before = doc.to_dict()
        apply(doc)
        self.assertEqual(doc.to_dict(), before)
