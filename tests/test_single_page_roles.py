"""One-page OCR. All readings and positions here are invented."""

from io import BytesIO
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import heocr
from heocr.contract import Block, Document, Line, Page
from heocr.ocr.single_page_roles import mark


def block(text, top, left=80, right=510, *, inset=0):
    lines = [Line(s, [left, top + 19*i, right - (inset if i else 0), top + 19*i + 12])
             for i, s in enumerate(text.split("\n"))]
    return Block("text", text, page=0, source="ocr", lines=lines, bbox=[left, top, right, lines[-1].bbox[3]],
                 flags=["ocr_unverified"], ocr={"engine": "crnn", "status": "unverified"})


def scan(*extra):
    body = [block("זו שורה רגילה בגוף המכתב שלנו", y) for y in range(410, 570, 25)]
    return Document("e" * 64, 0, "png", "image", page_count=1, pages=[Page(0, 600, 800, "T5", "ocr")],
                    blocks=[*extra, *body])


def item(n, y, inset=30):
    return block(f"{n} מביאים את כל הכלים אל הגינה\nבתום יום העבודה.", y, inset=inset)


class SinglePageRolesTest(unittest.TestCase):
    def test_complete_views_and_opt_out(self):
        def read(data, doc):
            page = scan(block("– 17 –", 22, 278, 320), block("הנדון: נטיעת עצים\nבגינת הכפר", 140, 180, 420),
                        item("2.3.4", 210), item("2.3.5", 265))
            doc.page_count, doc.pages, doc.blocks = 1, page.pages, page.blocks

        with patch("heocr.api._readers", return_value={"png": read}):
            data = b"\x89PNG\r\n\x1a\n" + bytes(60)
            base = heocr.extract(data, document_roles=False)
            doc = heocr.extract(data)
        self.assertTrue(all(b.kind == "text" and b.role == "body" for b in base.blocks))
        self.assertIn("נטיעת עצים", base.text)
        self.assertEqual(doc.text, base.text)
        self.assertTrue(doc.options["document_roles"])
        self.assertEqual(doc.blocks[0].role, "header")
        self.assertIn("page_furniture", doc.blocks[0].flags)
        self.assertEqual([(b.kind, b.level) for b in doc.blocks[1:4]],
                         [("heading", 1), ("list_item", 2), ("list_item", 2)])
        self.assertEqual(heocr.validate(doc.to_dict()), [])
        for old, new in zip(base.blocks, doc.blocks, strict=True):
            self.assertEqual((new.lines, new.text, new.bbox), (old.lines, old.text, old.bbox))
        self.assertIn("# הנדון: נטיעת עצים בגינת הכפר", doc.markdown)
        self.assertIn("\u2003\u20032.3.4 ", doc.markdown)
        with ZipFile(BytesIO(doc.to_docx())) as archive:
            xml = archive.read("word/document.xml").decode()
            self.assertIn("Heading1", xml)
            self.assertIn('w:start="1080"', xml)
            self.assertEqual(xml.count("2.3.4"), 1)
            self.assertIn("– 17 –", archive.read("word/header1.xml").decode())

    def test_footers_remain_literal(self):
        for text in ("48", "עמוד 3 מתוך 20"):
            doc = scan(block(text, 750, 255, 345) if len(text) > 3 else block(text, 750, 292, 308))
            plain = doc.text
            self.assertTrue(mark(doc))
            self.assertEqual(doc.blocks[0].role, "footer")
            self.assertEqual(doc.text, plain)
            self.assertEqual(doc.markdown.count(text), 1)
            self.assertFalse(mark(doc))

    def test_require_siblings_and_hanging_indent(self):
        for n, inset in [("2.8", 0), ("2.9", 32), ("3.8", 32), ("2.7", 32), ("2.8.1", 32)]:
            self.assertFalse(mark(scan(item("2.7", 180), item(n, 230, inset))))
        self.assertFalse(mark(scan(item("2.7", 180), block("ביניים", 223), item("2.8", 250))))
        self.assertFalse(mark(scan(block("2.7 סכום ראשון", 180), block("2.8 סכום שני", 230))))

    def test_leave_ambiguous_titles_notes_and_numbers_alone(self):
        for text in ("שיר לכבוד האביב", "פרק ג", "בברכה", "״הנדון: מסע קצר״", "2024", "(7)", "7.",
                     "עמוד 5 מתוך 3", "7 הערה קטנה", "0"):
            self.assertFalse(mark(scan(block(text, 24, 280, 320))))
        self.assertFalse(mark(scan(block("3", 30, 285, 315), block("תיאור השורה", 32, 400, 540))))
        self.assertFalse(mark(scan(block("3", 30, 285, 315), block("מילים סמוכות", 44))))
        self.assertFalse(mark(scan(block("3", 120, 285, 315))))
        self.assertFalse(mark(scan(block("3", 30, 65, 90))))
        self.assertFalse(mark(scan(block("הנדון: סיום הפעילות", 620, 160, 440))))

    def test_leave_other_routes_and_mixed_blocks_alone(self):
        for field, value in (("page_count", 2), ("_rtl", False), ("_ocr_settings", {"capture_type": "phone"})):
            doc = scan(block("2", 28, 290, 310))
            setattr(doc, field, value)
            self.assertFalse(mark(doc))
        for field, value in (("kind", "table"), ("source", "text_layer"), ("half", "left"), ("role", "footnote"),
                             ("ocr", {"engine": "other"}), ("text", "2\nעוד טקסט")):
            doc = scan(block("2", 28, 290, 310))
            setattr(doc.blocks[0], field, value)
            self.assertFalse(mark(doc))

    def test_outer_folio_and_centre_title_share_one_isolated_box(self):
        for text, left, right in [("47 הגינה", 233, 510), ("הגינה 47", 80, 367)]:
            head = block(text, 28, left, right)
            head.lines[0]._words = (("47", 91),)
            doc = scan(head)
            plain = doc.text
            self.assertTrue(mark(doc))
            self.assertEqual(doc.blocks[0].role, "header")
            self.assertEqual(doc.blocks[0].text, text)
            self.assertEqual(doc.text, plain)
        for text, seen, left, right in [("הגינה 47", "41", 80, 367), ("הגינה 47", "47", 80, 215),
                                         ("פרק 47", "47", 80, 367), ("הגינה 47", "47", 130, 367),
                                         ("הגינה", "47", 80, 367)]:
            head = block(text, 28, left, right)
            head.lines[0]._words = ((seen, 91),)
            self.assertFalse(mark(scan(head)))

    def test_no_body_no_folio_and_no_changes_to_existing_plain_view(self):
        top = block("33", 30, 287, 313)
        doc = scan(top)
        doc.blocks[1:] = [block("שיר קצר", y) for y in range(120, 320, 30)]
        self.assertFalse(mark(doc))
        doc = scan(top)
        doc._plain_blocks = tuple(reversed(doc.blocks))
        before = doc.text
        self.assertTrue(mark(doc))
        self.assertEqual(doc.text, before)

    def test_opening_above_a_byline_stays_in_the_body(self):
        title = block("שִׁיר הַבֹּקֶר", 142, 211, 389)
        title.lines[0].bbox[3] = title.bbox[3] = 167
        by = block("מאת", 184, 280, 320)
        author = block("ענן ירוק", 215, 240, 360)
        doc = scan(title, by, author)
        self.assertFalse(mark(doc))
        self.assertTrue(all(b.kind == "text" and b.role == "body" for b in doc.blocks))

    def test_only_recognised_subject_introducers_make_headings(self):
        for text in ("הנדון - ערב בגינה", "בעניין: ערב בגינה", "נושא: ערב בגינה", "Re: ערב בגינה",
                     "ערב בגינה", "הנדון: ערב"):
            with self.subTest(text=text):
                self.assertFalse(mark(scan(block(text, 142, 180, 420))))
