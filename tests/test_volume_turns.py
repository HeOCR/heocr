"""Invented pages. A page identifier belongs to ink, even after a Word join."""

from collections import Counter
from io import BytesIO
import unittest
from xml.etree import ElementTree as ET
from zipfile import ZipFile

import heocr
from heocr.contract import Block, Document, Line, Page
from heocr.pdf.document_roles import apply
from tests.synth.pdf import PdfPage, TextLine, make_pdf


def volume(n=6, **options):
    doc = Document("a" * 64, 0, "pdf", "synthetic", n)
    doc.pages = [Page(i, 600, 800, "T1", "text_layer") for i in range(n)]
    doc.options.update(options)
    return doc


def group(doc, i, rows, **kw):
    lines = [Line(t, [x, y, end, y + 12]) for t, x, y, end in rows]
    box = [min(l.bbox[0] for l in lines), rows[0][2], max(l.bbox[2] for l in lines), rows[-1][2] + 12]
    block = Block("text", "\n".join(l.text for l in lines), source="text_layer", page=i, bbox=box, lines=lines, **kw)
    doc.blocks.append(block)
    return block


def lines(doc):
    return Counter((b.page, l.text, tuple(l.bbox)) for b in doc.blocks for l in b.lines or [])


def packet(**options):
    doc = volume(**options)
    for i in range(6):
        group(doc, i, [("לשכת הגנים העירונית", 240, 82, 405),
                       ("העצים שניטעו בחלקה " + str(i), 70, 118, 520),
                       ("בצל האורנים מצאנו פרח " + str(i), 70, 630, 520),
                       (str(16 + i), 293, 706, 307)])
    return doc


def body(doc):
    with ZipFile(BytesIO(doc.to_docx())) as package:
        return ET.fromstring(package.read("word/document.xml"))


class VolumeLinesTest(unittest.TestCase):
    def test_independent_switches_keep_all_lines_and_the_opening(self):
        for running, folios in [(False, False), (False, True), (True, False), (True, True)]:
            doc = packet(running_lines=running, page_folios=folios)
            before, plain = lines(doc), doc.text
            apply(doc)
            self.assertEqual(lines(doc), before)
            self.assertEqual(doc.text, plain)
            self.assertEqual([b.page for b in doc.blocks if b.role == "header"], list(range(1, 6)) if running else [])
            self.assertEqual([b.text for b in doc.blocks if b.role == "footer"],
                             list(map(str, range(16, 22))) if folios else [])

    def test_a_bad_read_is_never_replaced_by_the_expected_folio(self):
        doc = packet(page_folios=True)
        b = doc.blocks[3]
        b.lines[-1].text = "89"
        b.text = "\n".join(l.text for l in b.lines)
        before = lines(doc)
        apply(doc)
        self.assertEqual(lines(doc), before)
        self.assertEqual([b.text for b in doc.blocks if b.role == "footer"], ["16", "17", "18", "20", "21"])
        self.assertIn("89", next(b.text for b in doc.blocks if b.page == 3))

    def test_repeated_form_and_changing_amounts_are_not_evidence(self):
        doc = volume(running_lines=True, page_folios=True)
        for i in range(6):
            group(doc, i, [("דוח מסכם", 250, 80, 370), ("מספר התכנית", 80, 160, 495),
                           ("חשבון", 80, 636, 495), (str(20 * i + 1), 284, 716, 318)])
        apply(doc)
        self.assertEqual({b.role for b in doc.blocks}, {"body"})

    def test_no_reassignment_of_annotated_or_ambiguous_lines(self):
        doc = packet(running_lines=True, page_folios=True)
        doc.blocks[1].half = "right"
        doc.blocks[2].note_refs = [{"kind": "footnote", "id": "1", "offset": 2}]
        doc.blocks[4].label = "א"
        apply(doc)
        self.assertTrue(all(b.role == "body" for b in doc.blocks))

    def test_margin_is_not_created_at_the_expense_of_the_only_table_anchor(self):
        doc = packet(running_lines=True, page_folios=True, join_tables=True)
        for i in range(6):
            doc.blocks.insert(2 * i + 1, Block("table", text="טבלה", page=i, bbox=[70, 480, 430, 540]))
        apply(doc)
        self.assertEqual({b.role for b in doc.blocks}, {"body"})

    def test_single_row_of_digits_and_standalone_line_counters(self):
        doc = packet(page_folios=True)
        for page in doc.pages:
            page.signals["margin_line_numbers"] = [{"text": "1", "bbox": [10, 200, 15, 216]}]
        apply(doc)
        self.assertFalse(any(b.role == "footer" for b in doc.blocks))

    def test_pdf_switches_are_off_by_default_and_respect_document_roles(self):
        pdf = make_pdf([PdfPage(lines=[TextLine("מועצת העצים", 480, 747),
                                       TextLine("גן ציבורי " + str(i), 480, 630),
                                       TextLine("שטח " + str(i), 480, 170),
                                       TextLine(str(i + 1), 310, 105)]) for i in range(5)])
        base = heocr.extract(pdf, ocr=False)
        on = heocr.extract(pdf, ocr=False, running_lines=True, page_folios=True)
        off = heocr.extract(pdf, ocr=False, document_roles=False, running_lines=True, page_folios=True)
        self.assertEqual(lines(base), lines(on))
        self.assertEqual(lines(base), lines(off))
        self.assertNotIn("running_lines", base.options)
        self.assertNotIn("page_folios", off.options)
        self.assertTrue(any(b.role == "footer" for b in on.blocks))
        self.assertFalse(any(b.role == "footer" for b in off.blocks))


def story():
    doc = volume(2, join_page_sentences=True)
    doc._join_paragraphs = True
    for i in range(2):
        group(doc, i, [(str(i + 5), 280, 54, 320)], role="header")
    for i, parts in enumerate([
        ["כאשר ירד הערב מצאנו את השביל הישן לאורך הנחל, ומשם המשכנו",
         "דרומה עם המדריכה עד אשר הגענו לשורת האורנים, סמוך למבנה",
         "האבן. מאחורי החלון הפתוח שמענו את קול הרוח שנשבה בשדות",
         "ואחר כך ביקשנו מן השומר שיראה לנו את השביל המוביל אל",
         "השער הצפוני של הגן, במקום שבו צמחו שני העצים הגדולים של"],
        ["המשפחה אשר גרה ליד הגן בימים שבהם עוד עברה הרכבת במקום.",
         "כשחזרנו לבתים ירדה החשכה ובכל החלונות כבר דלקו האורות.",
         "מרחוק אפשר היה לשמוע את קולות הילדים ואת צעדי העוברים",
         "בשביל המוביל לכיכר. התעכבנו ליד העץ שניצב במרכז הרחבה",
         "ולאחר מנוחה קצרה המשכנו לשוחח על מראה העיר בשנים ההן."],
    ]):
        for j, text in enumerate(parts):
            y = (500 if not i else 96) + 22 * j
            group(doc, i, [(text, 70, y, 530)])
    group(doc, 1, [("שביל נוסף נפתח באביב.", 280, 330, 530)])
    doc.blocks.sort(key=lambda b: b.page)
    return doc


class PageTurnTest(unittest.TestCase):
    def test_bookmark_separates_runs_but_not_paragraphs(self):
        doc = story()
        before = lines(doc)
        root = body(doc)
        bookmarks = root.findall(".//{*}bookmarkStart")
        self.assertEqual(len(bookmarks), 1)
        self.assertIn("HeOCRPage_2", bookmarks[0].attrib.values())
        self.assertEqual(len(root.findall(".//{*}sectPr")), 2)
        text = ["".join(t.text or "" for t in p.findall(".//{*}t")) for p in root.findall(".//{*}p")]
        self.assertTrue(any("הגדולים של המשפחה" in p for p in text))
        self.assertEqual(before, lines(doc))
        doc.options.clear()
        self.assertFalse(body(doc).findall(".//{*}bookmarkStart"))

    def test_required_anchor_and_paragraph_switch(self):
        doc = story()
        doc._join_paragraphs = False
        self.assertFalse(body(doc).findall(".//{*}bookmarkStart"))
        doc._join_paragraphs = True
        doc.blocks.pop()
        self.assertFalse(body(doc).findall(".//{*}bookmarkStart"))

    def test_short_verse_lines_are_not_joined(self):
        doc = story()
        for b in doc.blocks:
            if b.role == "body":
                b.text = b.lines[0].text = b.text[:14]
                b.lines[0].bbox[0] = 412
        self.assertFalse(body(doc).findall(".//{*}bookmarkStart"))

    def test_do_not_cross_notes_speaker_changes_or_numbered_clauses(self):
        for prefix in ("נועה: ", "2. ", "(א) ", "הערה"):
            doc = story()
            if prefix == "הערה":
                group(doc, 0, [("הערה למטה", 120, 700, 450)], role="footnote")
            else:
                block = next(b for b in doc.blocks if b.page == 1 and b.role == "body")
                block.text = block.lines[0].text = prefix + block.text
            self.assertFalse(body(doc).findall(".//{*}bookmarkStart"), prefix)
