"""Optional page context and conservative accounting formats. All examples are invented."""

import contextlib
from copy import deepcopy
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import zipfile

from defusedxml import ElementTree

import heocr
from heocr.cli import main
from heocr.contract import Block, Cell
from tests.test_table_export import S, _doc, _read_back


def sheet(blob, i=1):
    with zipfile.ZipFile(io.BytesIO(blob)) as package:
        return ElementTree.fromstring(package.read(f"xl/worksheets/sheet{i}.xml"))


def cells(blob, i=1):
    return {c.get("r"): c for c in sheet(blob, i).iter(S + "c")}


def rates():
    doc = _doc()
    doc.blocks = [Block("table", page=0, cells=[
        [Cell("Amount"), Cell("Change %")],
        [Cell("(800)"), Cell("(7)%")],
        [Cell("(400)"), Cell("%(8)")],
        [Cell("(125)"), Cell("% (9)")],
        [Cell("3,127 "), Cell("04/12/2022")],
    ])]
    return doc


class ContextTest(unittest.TestCase):
    def test_text_is_literal_and_scoped_to_physical_table_pages(self):
        doc = _doc()
        doc.page_count = 3
        doc.blocks.extend([
            Block("text", page=1, text="=1+1\n007\n3,127 ", flags=["number_readers_differ"]),
            Block("text", page=2, text="unrelated page"),
            Block("text", text="no page"),
        ])
        before = deepcopy(doc.blocks), doc.tables_csv(), doc.to_xlsx()
        blob = doc.to_xlsx(page_text=True, padded_amounts=True)
        self.assertEqual(before, (doc.blocks, doc.tables_csv(), doc.to_xlsx()))
        self.assertEqual(doc.to_xlsx(page_text=False), before[2])
        self.assertIn("Page text", sheet(blob).find(".//" + S + "dataValidation").get("prompt"))
        self.assertEqual(sheet(blob, 3).find(".//" + S + "sheetView").get("rightToLeft"), "1")
        rows = cells(blob, 3)
        self.assertEqual([x.findtext(S + "is/" + S + "t") for x in rows.values()],
                         ["p1", "לפני הטבלה", "p2", "=1+1", "p2", "007", "p2", "3,127 "])
        self.assertTrue(all(x.get("t") == "inlineStr" for x in rows.values()))
        self.assertEqual(rows["B2"].get("s"), "2")
        self.assertIsNone(sheet(blob, 3).find(".//" + S + "f"))

    def test_long_line_survives_and_absent_context_keeps_old_workbook(self):
        doc = rates()
        self.assertEqual(doc.to_xlsx(), doc.to_xlsx(page_text=True))
        doc.blocks.insert(0, Block("text", page=0, text="אבל " * 100))
        values = cells(doc.to_xlsx(page_text=True), 2)
        self.assertEqual("".join(c.findtext(S + "is/" + S + "t") for ref, c in values.items()
                                 if ref.startswith("B")), doc.blocks[0].text)
        doc.blocks.pop()
        self.assertEqual(doc.to_xlsx(), doc.to_xlsx(page_text=True))


class NumberTest(unittest.TestCase):
    def test_independent_switches_keep_numeric_values_and_source_display(self):
        doc = rates()
        default = cells(doc.to_xlsx())
        self.assertEqual([default[ref].get("t") for ref in ("B2", "B3", "B4", "A5")], ["inlineStr"] * 4)
        pad = cells(doc.to_xlsx(padded_amounts=True))
        self.assertEqual(pad["A5"].findtext(S + "v"), "3127")
        self.assertEqual(pad["B2"].get("t"), "inlineStr")
        pct = cells(doc.to_xlsx(accounting_percent=True))
        self.assertEqual([pct[ref].findtext(S + "v") for ref in ("B2", "B3", "B4")], ["-0.07", "-0.08", "-0.09"])
        self.assertEqual(pct["A5"].get("t"), "inlineStr")
        blob = doc.to_xlsx(accounting_percent=True, padded_amounts=True)
        self.assertEqual(_read_back(blob).tables_csv(), doc.tables_csv())

    def test_no_sign_inferred_without_complete_evidence(self):
        for a, b in [
            (Cell("800"), Cell("(7)%")),
            (Cell("(800)", flags=["table_cell_unconfirmed"]), Cell("(7)%")),
            (Cell("(800)", colspan=2), Cell("(7)%")),
            (Cell("(800)"), Cell("(7)%", flags=["table_figures_unconfirmed"])),
            (Cell("(800)"), Cell("(7)%", rowspan=2)),
            (Cell("(800)"), Cell("%(7)%")),
            (Cell("(800)"), Cell("(0)%")),
            (Cell("(800)"), Cell("(07)%")),
            (Cell("(800)"), Cell("(-7)%")),
        ]:
            with self.subTest(pair=(a, b)):
                doc = rates()
                doc.blocks[0].cells[1] = [a, b]
                result = cells(doc.to_xlsx(accounting_percent=True))
                self.assertEqual(result["C2" if a.colspan == 2 else "B2"].get("t"), "inlineStr")

    def test_guard_headers_codes_and_unsupported_padding(self):
        for label in [Cell("id %"), Cell("Change"), Cell("%", flags=["table_cell_garbled"]), Cell("15%")]:
            doc = rates()
            doc.blocks[0].cells[0][1] = label
            self.assertEqual(doc.to_xlsx(accounting_percent=True), doc.to_xlsx())
        doc = rates()
        doc.blocks[0].cells = [[Cell("Amount"), Cell("Code")]] + [
            [Cell(t), Cell("1,100 ")] for t in ("003 ", "1,12 ", "1,200  ", "1,100\n", "123 ", "1,234,567,890,123,456 ")
        ] + [[Cell("3,127 ", flags=["table_cell_unconfirmed"]), Cell("")]]
        self.assertEqual(doc.to_xlsx(padded_amounts=True), doc.to_xlsx())

    def test_header_and_row_boundaries_stop_rate_conversion(self):
        doc = rates()
        table = doc.blocks[0]
        table.header_rows = 2
        table.cells[2] = [Cell(""), Cell("(8)%")]
        table.cells[3] = [Cell("(300)"), Cell("")]
        table.cells[4] = [Cell(""), Cell("(9)%")]
        self.assertEqual(doc.to_xlsx(accounting_percent=True), doc.to_xlsx())

    def test_csv_rejects_xlsx_settings(self):
        with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
            main(["-", "-f", "csv", "--xlsx-page-text"])

    def test_cli_and_file_writer_match(self):
        doc = rates()
        doc.blocks.append(Block("text", page=0, text="Notes"))
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "output.xlsx"
            heocr.write_xlsx(doc, out, page_text=True, accounting_percent=True, padded_amounts=True)
            expected = out.read_bytes()
            out.unlink()
            source = Path(tmp) / "source.xlsx"
            source.write_bytes(doc.to_xlsx())
            with patch("heocr.cli.extract", return_value=doc), contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(main([str(source), "-o", str(out), "--xlsx-page-text",
                                       "--xlsx-accounting-percent", "--xlsx-padded-amounts"]), 0)
            self.assertEqual(out.read_bytes(), expected)
