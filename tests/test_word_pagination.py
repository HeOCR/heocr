"""Exercise the editable Word layout without a renderer or installed fonts."""

from io import BytesIO
import unittest
from xml.etree import ElementTree as ET
from zipfile import ZipFile

from heocr.contract import Block, Cell
from tests.synth.word_pagination import captioned, doc, grid, wide


def body(record):
    with ZipFile(BytesIO(record.to_docx())) as z:
        return ET.fromstring(z.read("word/document.xml")).find("{*}body")


def sections(b):
    groups = []
    blocks = []
    for child in b:
        if child.tag.endswith("}tbl"):
            blocks.append("TABLE")
        elif child.tag.endswith("}p"):
            text = "".join(t.text or "" for t in child.iterfind(".//{*}t"))
            if text:
                blocks.append(text)
        size = child.find(".//{*}pgSz")
        if size is not None:
            groups.append(("landscape" in size.attrib.values(), blocks))
            blocks = []
    return groups


class WordPagination(unittest.TestCase):
    def test_title_units_and_note_inside_landscape(self):
        d = captioned()
        before = d.to_dict(), d.text, d.markdown, d.to_xlsx()
        self.assertEqual(sections(body(d)), [
            (False, [d.blocks[0].text]),
            (True, [d.blocks[1].text, d.blocks[2].text, "TABLE", d.blocks[4].text]),
            (False, [d.blocks[5].text]),
        ])
        self.assertEqual(before, (d.to_dict(), d.text, d.markdown, d.to_xlsx()))

    def test_first_table_and_adjacent_tables(self):
        d = captioned()
        self.assertEqual(sections(body(doc(*d.blocks[1:5], wide()))),
                         [(True, [d.blocks[1].text, d.blocks[2].text, "TABLE", d.blocks[4].text]),
                          (True, ["TABLE"])])

    def test_unrelated_text_and_other_pages(self):
        for line in (Block("heading", "Table A", page=2),
                     Block("text", "Table A", page=0, bbox=[34, 8, 240, 20]),
                     Block("text", "An ordinary sentence.", page=0)):
            self.assertEqual(sections(body(doc(line, wide()))), [(False, [line.text]), (True, ["TABLE"])])

    def test_no_new_section_for_small_table(self):
        d = captioned()
        d.blocks[3] = grid([18, 190, 150], ["משלוחים", "תיאור", "מחיר"], 4)
        b = body(d)
        self.assertEqual(len(sections(b)), 1)
        self.assertFalse(sections(b)[0][0])
        self.assertIsNone(b.find(".//{*}pageBreakBefore"))
        widths = [int(next(iter(col.attrib.values()))) for col in b.iterfind(".//{*}gridCol")]
        self.assertEqual(sum(widths), 9026)
        self.assertGreater(widths[0], 900)
        self.assertGreater(widths[1], widths[2])

    def test_header_property_does_not_copy_rows(self):
        table = grid([100, 120, 100], ["שם", "תיאור", "מחיר"], 50)
        b = body(doc(table))
        self.assertEqual(len(b.findall(".//{*}tr")), 51)
        self.assertEqual(len(b.findall(".//{*}tblHeader")), 1)
        self.assertIsNotNone(b.find(".//{*}tr/{*}trPr/{*}tblHeader"))
        table.cells[0][0].text = "10"
        self.assertIsNone(body(doc(table)).find(".//{*}tblHeader"))

    def test_merged_rows_respect_the_header_boundary(self):
        table = grid([120, 120, 120], ["א", "ב", "ג"], 4, headers=2)
        table.cells[0] = [Cell("כותרת", rowspan=2), Cell("קבוצה", colspan=2)]
        table.cells[1] = [Cell("א"), Cell("ב")]
        self.assertEqual(len(body(doc(table)).findall(".//{*}tblHeader")), 2)
        table.header_rows = 1
        self.assertIsNone(body(doc(table)).find(".//{*}tblHeader"))

    def test_year_groups_and_column_names_repeat_together(self):
        table = grid([90] * 4, ["Item", "Amount", "Item", "Amount"], 20)
        table.cells.insert(0, [Cell("2030", colspan=2), Cell("2031", colspan=2)])
        self.assertEqual(len(body(doc(table)).findall(".//{*}tblHeader")), 2)
        table.cells[1][0].text = "123"
        self.assertIsNone(body(doc(table)).find(".//{*}tblHeader"))

    def test_field_values_and_unmarked_lists_are_not_headers(self):
        for labels in (["Name:", "Sample"], ["North", "East"], ["", "Amount"]):
            table = grid([110, 140], labels, 20)
            self.assertIsNone(body(doc(table)).find(".//{*}tblHeader"))

    def test_oversize_token_cannot_force_landscape_or_smaller_type(self):
        table = grid([50, 300], ["X" * 150, "Cost"], 3)
        b = body(doc(table))
        self.assertEqual(sections(b), [(False, ["TABLE"])])
        self.assertFalse(any("24" not in sz.attrib.values() for sz in b.iterfind(".//{*}sz")))

    def test_numeric_floor_survives_a_narrow_label(self):
        table = grid([50, 250, 50], ["תקבולים", "תיאור", "מחיר"], 8)
        table.cells[1][2].text = "4,123,456"
        b = body(doc(table))
        widths = [int(next(iter(col.attrib.values()))) for col in b.iterfind(".//{*}gridCol")]
        self.assertGreater(widths[2], 1250)
        self.assertGreater(widths[0], 900)
        self.assertIsNotNone(b.find(".//{*}noWrap"))
