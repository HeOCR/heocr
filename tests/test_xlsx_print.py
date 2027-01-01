"""Print-only metadata. All grids and page links here are invented."""

import contextlib
import io
from pathlib import Path
import re
import tempfile
import unittest
import zipfile

from defusedxml import ElementTree

import heocr
from heocr.cli import main
from heocr.contract import Block, Cell, Document


def table(n=15, rows=47, *, header=True):
    data = [[Cell(f"Item {i}")] + [Cell(str(i * 100 + j)) for j in range(1, n)] for i in range(1, rows + 1)]
    if header:
        data.insert(0, [Cell("סעיף")] + [Cell(f"Month {j}") for j in range(1, n)])
    return Block("table", cells=data, direction="rtl", page=0)


def book(*blocks):
    doc = Document(sha256="0" * 64, size=1, format="pdf", format_evidence="test")
    doc.blocks = list(blocks)
    return doc


def parts(data):
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        return {n: z.read(n) for n in z.namelist()}


def titles(data):
    workbook = ElementTree.fromstring(parts(data)["xl/workbook.xml"])
    return {int(node.get("localSheetId")): node.text for node in workbook.findall(".//{*}definedName")
            if node.get("name") == "_xlnm.Print_Titles"}


class PrintTitles(unittest.TestCase):
    def test_local_names_and_only_print_xml_changes(self):
        doc = book(table(3, 4), table(), table(3))
        old = parts(doc.to_xlsx(print_titles=False))
        new = parts(doc.to_xlsx())
        self.assertEqual(titles(doc.to_xlsx()), {
            1: "'Table 2 p1'!$A:$A,'Table 2 p1'!$1:$1",
            2: "'Table 3 p1'!$1:$1",
        })
        self.assertEqual(old.keys(), new.keys())
        for name, xml in new.items():
            self.assertEqual(re.sub(rb"<definedNames>.*?</definedNames>|<pageSetup [^>]*/>", b"", xml), old[name])
        self.assertNotIn(b"pageSetup", new["xl/worksheets/sheet3.xml"])
        sheet = new["xl/worksheets/sheet2.xml"]
        self.assertIn(b'rightToLeft="1"', sheet)
        self.assertIn(b'orientation="landscape"', sheet)
        self.assertIn(b'pageOrder="overThenDown"', sheet)
        self.assertNotIn(b"fitTo", sheet)
        self.assertNotIn(b"scale=", sheet)

    def test_no_guess_for_text_or_data_only_grid(self):
        block = table(3, header=False)
        self.assertEqual(titles(book(block).to_xlsx()), {})
        for row in block.cells:
            row[1:] = [Cell("north"), Cell("east")]
        self.assertEqual(titles(book(block).to_xlsx()), {})
        block.header_rows = 2
        self.assertEqual(titles(book(block).to_xlsx()), {0: "'Table 1 p1'!$1:$2"})

    def test_reader_link_and_joined_parts(self):
        a, b = table(3), table(3)
        for i, block in enumerate((a, b)):
            block.checks = {"table_continuation": {"group": "g", "part": i, "repeated_header_rows": i}}
            for row in block.cells[1:]:
                row[1:] = [Cell("up"), Cell("down")]
        doc = book(a, b)
        self.assertEqual(titles(doc.to_xlsx()), {0: "'Table 1 p1'!$1:$1", 1: "'Table 2 p1'!$1:$1"})
        doc.options["join_tables"] = True
        self.assertEqual(titles(doc.to_xlsx()), {0: "'Table 1 p1'!$1:$1"})
        self.assertIsNone(a.header_rows)

    def test_sparse_or_repeated_labels_do_not_repeat(self):
        for dense in (False, True):
            block = table()
            for i, row in enumerate(block.cells[1:]):
                row[0] = Cell("weekly" if dense else (f"{i}/2/2040" if i % 8 == 0 else ""))
            self.assertEqual(titles(book(block).to_xlsx()), {0: "'Table 1 p1'!$1:$1"})

    def test_matching_unit_and_a_sparse_measurement(self):
        block = table(2)
        block.cells[0][1].text = "litres"
        for i, row in enumerate(block.cells[1:]):
            row[1].text = f"{i} litres"
        self.assertEqual(titles(book(block).to_xlsx()), {0: "'Table 1 p1'!$1:$1"})
        block.cells[0][1].text = "colour"
        self.assertFalse(titles(book(block).to_xlsx()))
        for i, row in enumerate(block.cells[1:]):
            row[1].text = str(i) if i % 4 == 0 else ""
        self.assertFalse(titles(book(block).to_xlsx()))

    def test_near_complete_key_and_repeated_second_column(self):
        block = table()
        block.cells[2][0].text = ""
        block.cells[0][1].text = "Code"
        for i, row in enumerate(block.cells[1:]):
            row[1].text = f"P{i // 2}"
        self.assertEqual(titles(book(block).to_xlsx()), {0: "'Table 1 p1'!$A:$A,'Table 1 p1'!$1:$1"})

    def test_wide_ltr_and_no_header(self):
        block = table(header=False)
        block.direction = "ltr"
        data = book(block).to_xlsx()
        self.assertEqual(titles(data), {0: "'Table 1 p1'!$A:$A"})
        sheet = parts(data)["xl/worksheets/sheet1.xml"]
        self.assertNotIn(b'rightToLeft="1"', sheet)
        self.assertIn(b'pageOrder="overThenDown"', sheet)

    def test_no_merge_is_split_by_a_band(self):
        block = table(14)
        block.cells.insert(0, [Cell("Group", colspan=2) for _ in range(7)])
        self.assertEqual(titles(book(block).to_xlsx()), {0: "'Table 1 p1'!$1:$2"})
        for i, row in enumerate(block.cells[2:]):
            row[1] = Cell(f"U{i}")
        self.assertEqual(titles(book(block).to_xlsx()), {0: "'Table 1 p1'!$A:$B,'Table 1 p1'!$1:$2"})
        narrow = table(3)
        narrow.header_rows = 1
        narrow.cells[0][0].rowspan = 2
        narrow.cells[1][0] = Cell("", flags=["merged_above"])
        self.assertEqual(titles(book(narrow).to_xlsx()), {})

    def test_skip_banner_and_review_cells(self):
        block = table()
        block.cells.insert(0, [Cell("Winter", colspan=15)])
        self.assertEqual(titles(book(block).to_xlsx()), {0: "'Table 1 p1'!$2:$2"})
        block.cells[1][1].flags = ["number_disagreement"]
        self.assertEqual(titles(book(block).to_xlsx()), {})

    def test_cli_and_write_helper(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "a.xlsx"
            target = Path(tmp) / "b.xlsx"
            heocr.write_xlsx(book(table()), source, print_titles=False)
            self.assertFalse(titles(source.read_bytes()))
            with contextlib.redirect_stderr(io.StringIO()):
                for extra in ([], ["--no-xlsx-print-titles"]):
                    self.assertEqual(main([str(source), "--no-ocr", "-o", str(target), *extra]), 0)
                    self.assertEqual(bool(titles(target.read_bytes())), not extra)
