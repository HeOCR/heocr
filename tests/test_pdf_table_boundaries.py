"""Text in the space above or between ruled grids on a native PDF page."""

import unittest
from io import BytesIO
from zipfile import ZipFile
from xml.etree import ElementTree

import heocr
from tests.synth.pdf import PdfPage, TextLine, make_pdf
from tests.test_pdf_columns import XS, ruled_rows, tables_of


def grid(top, header):
    rules, ys = ruled_rows(top, 2)
    lines = [TextLine(text, XS[4 - col] - 8, ys[r] - 20)
             for r, row in enumerate((header, ["ענן", "יער", "סתיו", "מים"]))
             for col, text in enumerate(row)]
    return rules, lines


def extract(lines, rules, images=()):
    page = PdfPage(lines=lines, rules=rules, images=list(images))
    return heocr.extract(make_pdf([page]), ocr=False)


def worksheets(doc):
    with ZipFile(BytesIO(doc.to_xlsx())) as archive:
        return [ElementTree.fromstring(archive.read(name)) for name in archive.namelist()
                if name.startswith("xl/worksheets/sheet") and name.endswith(".xml")]


class TableBoundariesTest(unittest.TestCase):
    header = ["גן", "אזור*", "עונה**", "משקה"]

    def between(self, lower_header=None, detail=False):
        top, a = grid(710, self.header)
        bottom, b = grid(576, lower_header or self.header)
        lines = [TextLine("פתיחה", 530, 780), TextLine("מסמך", 164, 780), *a,
                 TextLine("*אזורים לדוגמה", 537, 634), TextLine("**עונות לדוגמה", 537, 614),
                 TextLine("גנים נוספים", 537, 594), *b,
                 TextLine("*נספח חדש", 537, 500), TextLine("פרק", 537, 480), TextLine("מבוא", 320, 480)]
        if detail:
            lines.append(TextLine("מזרח", 320, 614))
        return extract(lines, top + bottom)

    def test_notes_between_grids_precede_the_new_table(self):
        doc = self.between()
        self.assertEqual(len(tables_of(doc)), 2)
        first, last = tables_of(doc)
        self.assertEqual([len(t.cells) for t in (first, last)], [2, 2])
        self.assertIn("נספח חדש", doc.text.split("מים")[-1])
        self.assertEqual(len(worksheets(doc)), 2)
        for text in ("אזורים לדוגמה", "עונות לדוגמה", "גנים נוספים"):
            self.assertEqual(doc.text.count(text), 1)
            self.assertIn(text, doc.markdown)
            self.assertFalse(any("|" in line for line in doc.markdown.splitlines() if text in line))
            self.assertTrue(any(text in b.text for b in doc.blocks[doc.blocks.index(first) + 1:doc.blocks.index(last)]))
        self.assertNotIn("coverage_mismatch", doc.pages[0].flags)
        with ZipFile(BytesIO(doc.to_docx())) as archive:
            root = ElementTree.fromstring(archive.read("word/document.xml"))
            self.assertEqual(len(root.findall(".//{*}tbl")), 2)
            self.assertIn("גנים נוספים", "".join(t.text or "" for t in root.findall(".//{*}body/{*}p//{*}t")))

    def test_starred_row_inside_the_frame_stays_merged(self):
        rules, ys = ruled_rows(710, 3)
        rules = [(x, y, u, ys[2] if x == u and x in XS[1:-1] else v) for x, y, u, v in rules]
        _, lines = grid(710, self.header)
        lines.append(TextLine("*הסבר בתוך המסגרת", 537, ys[2] - 20))
        other, contents = grid(570, self.header)
        doc = extract(lines + contents, rules + other)
        first, last = tables_of(doc)
        self.assertEqual(len(last.cells), 2)
        self.assertEqual(first.cells[2][0].colspan, 4)
        self.assertIn("הסבר", first.cells[2][0].text)

    def test_ordinary_continuation_and_new_data_stay_in_the_grid(self):
        for doc in (self.between(["גן", "אזור אחר", "חורף", "תה"]), self.between(detail=True)):
            self.assertEqual(len(tables_of(doc)), 1)
            self.assertIn("table_rows_unruled", tables_of(doc)[0].flags)

    def masthead(self, *, logo=True, mail=True, top=810, issued=False):
        rules, lines = grid(590, self.header)
        for i, (right, left) in enumerate([("מרכז הגנים", "בית הפרחים"), ("צוות תכנון", "המחלקה הצפונית"),
                                           ("מחוז החוף", "office@example.org" if mail else "קיץ")]):
            if issued:
                right = ["נערך בתאריך 05.04.2040", "בשעה 08:12", "עותק למשרד"][i]
                left = ["ארכיון", "צוות", "דיווח"][i]
            lines += [TextLine(right, 550, top - i * 23), TextLine(left, 178, top - i * 23)]
        lines.append(TextLine("בחירת פרחים לעיר", 340, 617))
        images = [(285, top - 43, 70, 52)] if logo else []
        return extract(lines, rules, images)

    def test_letterhead_does_not_get_its_own_sheet(self):
        doc = self.masthead()
        self.assertEqual(len(worksheets(doc)), 1)
        self.assertEqual(len(tables_of(doc)), 1)
        self.assertEqual(len(tables_of(self.masthead(issued=True))), 1)
        self.assertEqual(doc.text.count("מרכז הגנים"), 1)
        self.assertLess(doc.text.index("מרכז הגנים"), doc.text.index("ענן"))
        self.assertNotIn("coverage_mismatch", doc.pages[0].flags)

    def test_an_all_latin_row_keeps_the_table_reading_order(self):
        rules, lines = grid(590, self.header)
        for i, (right, left) in enumerate([("צוות", "מדור"), ("אביב", "מרכז"), ("Garden office", "info@example.org")]):
            lines += [TextLine(right, 550, 810 - i * 23), TextLine(left, 178, 810 - i * 23)]
        lines.append(TextLine("מבחר פרחים", 340, 617))
        before = extract(lines, rules)
        after = extract(lines, rules, [(277, 760, 65, 62)])
        self.assertEqual(len(tables_of(before)), 2)
        self.assertEqual(len(tables_of(after)), 1)
        self.assertEqual(before.text.replace("|", " ").split(), after.text.replace("|", " ").split())

    def test_ambiguous_rows_keep_their_cells(self):
        for doc in (self.masthead(logo=False), self.masthead(mail=False), self.masthead(top=690)):
            self.assertIn("unruled_table", tables_of(doc)[0].flags)
            self.assertEqual(len(tables_of(doc)), 2)
