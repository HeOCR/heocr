"""Table export (D3g): each table as CSV, all tables as one XLSX workbook, read back by heocr's own XLSX reader.

All text here is invented for the tests.
"""

import contextlib
import csv
import io
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest import mock

from defusedxml import ElementTree

import heocr
from heocr.cli import main
from heocr.contract import Block, Cell, Document
from heocr.table_export import table_grid, to_csv

S = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"


def _doc() -> Document:
    doc = Document(sha256="0" * 64, size=1, format="pdf", format_evidence="test", page_count=2)
    doc.blocks = [
        Block(kind="text", text="לפני הטבלה", page=0, direction="rtl"),
        Block(kind="table", page=0, direction="rtl", cells=[
            [Cell("שם", colspan=2), Cell("סכום", rowspan=2)],
            [Cell("א"), Cell("שורה\nשנייה"), Cell("", flags=["merged_above"])],
            [Cell("ב"), Cell("007"), Cell("1,250")],
        ]),
        Block(kind="table", page=1, direction="ltr", cells=[
            [Cell("Code"), Cell("Date")],
            [Cell("TR-905"), Cell("12.3.1980")],
        ]),
    ]
    return doc


def _read_back(data: bytes) -> Document:
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "back.xlsx"
        path.write_bytes(data)
        return heocr.extract(path, ocr=False, convert=False)


class GridTest(unittest.TestCase):
    def test_spans_give_a_full_grid_and_merges(self) -> None:
        grid, merges = table_grid(_doc().blocks[1])
        self.assertEqual(grid, [["שם", "", "סכום"], ["א", "שורה\nשנייה", ""], ["ב", "007", "1,250"]])
        self.assertEqual(merges, [(0, 0, 1, 2), (0, 2, 2, 1)])

    def test_a_rowspan_listed_without_placeholders_keeps_the_grid(self) -> None:
        block = Block(kind="table", cells=[[Cell("א", rowspan=2), Cell("ב")], [Cell("ג")]])
        grid, merges = table_grid(block)
        self.assertEqual(grid, [["א", "ב"], ["", "ג"]])
        self.assertEqual(merges, [(0, 0, 2, 1)])

    def test_short_rows_are_padded(self) -> None:
        grid, _ = table_grid(Block(kind="table", cells=[[Cell("א"), Cell("ב"), Cell("ג")], [Cell("ד")]]))
        self.assertEqual(grid, [["א", "ב", "ג"], ["ד", "", ""]])


class CsvTest(unittest.TestCase):
    def test_csv_is_the_grid_as_text(self) -> None:
        text = to_csv(_doc().blocks[1])
        self.assertTrue(text.endswith("\r\n"))
        rows = list(csv.reader(io.StringIO(text, newline="")))
        self.assertEqual(rows, [["שם", "", "סכום"], ["א", "שורה\nשנייה", ""], ["ב", "007", "1,250"]])
        self.assertEqual(len(_doc().tables_csv()), 2)


class XlsxTest(unittest.TestCase):
    def test_workbook_reads_back_cell_for_cell(self) -> None:
        data = _doc().to_xlsx()
        self.assertEqual(data, _doc().to_xlsx())  # byte-stable
        back = _read_back(data)
        tables = [b for b in back.blocks if b.kind == "table"]
        self.assertEqual(len(tables), 2)
        self.assertEqual(tables[0].direction, "rtl")
        # The reader's record: a spanning cell once, with its spans (the record's own convention, as written).
        self.assertEqual([[c.text for c in row] for row in tables[0].cells],
                         [["שם", "סכום"], ["א", "שורה\nשנייה", ""], ["ב", "007", "1,250"]])
        self.assertEqual((tables[0].cells[0][0].colspan, tables[0].cells[0][1].rowspan), (2, 2))
        self.assertEqual(table_grid(tables[0]), table_grid(_doc().blocks[1]))
        self.assertEqual([[c.text for c in row] for row in tables[1].cells], [["Code", "Date"], ["TR-905", "12.3.1980"]])
        self.assertNotEqual(tables[1].direction, "rtl")

    def test_sheets_are_named_by_table_and_page(self) -> None:
        with zipfile.ZipFile(io.BytesIO(_doc().to_xlsx())) as package:
            workbook = ElementTree.fromstring(package.read("xl/workbook.xml"))
            sheet = ElementTree.fromstring(package.read("xl/worksheets/sheet1.xml"))
        self.assertEqual([s.get("name") for s in workbook.iter(f"{S}sheet")], ["Table 1 p1", "Table 2 p2"])
        self.assertEqual([m.get("ref") for m in sheet.iter(f"{S}mergeCell")], ["A1:B1", "C1:C2"])
        cells = {c.get("r"): c for c in sheet.iter(f"{S}c")}
        self.assertEqual(cells["B3"].get("t"), "inlineStr")
        self.assertEqual(cells["C3"].findtext(f"{S}v"), "1250")

    def test_amounts_keep_their_display_and_formulas_stay_inert(self):
        numbers = ["1,234.50", "(350)", "−4", "5.00-", "12.40%", "₪ 200", "45 €", "+3.20"]
        strings = ["=1+1", "+SUM(A1)", "-A1", "@name", "1/2", "3-5", "007", "1.2.3",
                   "12.3.1980", "0541234567", "1234567890123456", "1,2", "-0", "1E3", "65+"]
        block = Block("table", cells=[[Cell("Amount")]] + [[Cell(t)] for t in numbers + strings])
        doc = _doc()
        doc.blocks = [block]
        before = doc.to_json(), doc.text, doc.markdown, doc.tables_csv()
        data = doc.to_xlsx()
        self.assertEqual(before, (doc.to_json(), doc.text, doc.markdown, doc.tables_csv()))
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            sheet = ElementTree.fromstring(z.read("xl/worksheets/sheet1.xml"))
        self.assertIsNone(sheet.find(f".//{S}f"))
        cells = list(sheet.iter(f"{S}c"))[1:]
        self.assertEqual([float(c.findtext(f"{S}v")) for c in cells[:len(numbers)]],
                         [1234.5, -350, -4, -5, .124, 200, 45, 3.2])
        self.assertTrue(all(c.get("t") == "inlineStr" for c in cells[len(numbers):]))
        table = next(b for b in _read_back(data).blocks if b.kind == "table")
        self.assertEqual(table_grid(table), table_grid(block))

    def _budget(self, *, rows=None, heads=("תקציב 2031", "ביצוע\n2031"), source="text_layer"):
        def row(name, a, b):
            return [Cell(name), Cell(a, colspan=2), Cell(b, colspan=2)]
        cells = [row("תכנית", *heads), row("חוג", "830", "650"), row("ציוד", "", "150"),
                 row("הסעות", "420", "390"), row("סיכום", "1,250", "1,190")]
        if rows:
            cells.extend(rows)
        doc = _doc()
        doc.blocks = [Block("table", cells=cells, source=source, flags=["ruled_table"])]
        return doc

    def _xlsx_cells(self, doc):
        with zipfile.ZipFile(io.BytesIO(doc.to_xlsx())) as z:
            sheet = ElementTree.fromstring(z.read("xl/worksheets/sheet1.xml"))
        return {c.get("r"): c for c in sheet.iter(f"{S}c")}

    def test_paired_budget_subtotals_set_the_scale_without_removing_merges(self):
        doc = self._budget()
        before = doc.to_json(), doc.tables_csv()
        cells = self._xlsx_cells(doc)
        self.assertEqual(cells["B5"].findtext(f"{S}v"), "1250")
        self.assertEqual(cells["D5"].findtext(f"{S}v"), "1190")
        self.assertEqual(cells["B2"].get("t"), "n")
        self.assertNotIn("B3", cells)
        self.assertEqual(cells["D1"].get("t"), "inlineStr")
        with zipfile.ZipFile(io.BytesIO(doc.to_xlsx())) as z:
            sheet = ElementTree.fromstring(z.read("xl/worksheets/sheet1.xml"))
            styles = ElementTree.fromstring(z.read("xl/styles.xml"))
        merges = {m.get("ref") for m in sheet.iter(f"{S}mergeCell")}
        self.assertIn("B5:C5", merges)
        self.assertIn("D3:E3", merges)
        formats = {f.get("numFmtId"): f.get("formatCode") for f in styles.iter(f"{S}numFmt")}
        style = styles.find(f"{S}cellXfs")[int(cells["B5"].get("s"))]
        self.assertEqual(formats[style.get("numFmtId")], "#,##0")
        self.assertEqual(before, (doc.to_json(), doc.tables_csv()))

    def test_merged_amounts_need_uniform_spans_plain_digits_and_matching_scale(self):
        for text in ("12/3", "001", "2031", "1.250", "0541234567", "6.3.1", "89 ח", "-8",
                     "1,234,567,890,123,456", "=27"):
            with self.subTest(text=text):
                doc = self._budget(rows=[[Cell("שורה"), Cell(text, colspan=2), Cell("5", colspan=2)]])
                self.assertEqual(self._xlsx_cells(doc)["B2"].get("t"), "inlineStr")
        for doc in (self._budget(heads=("קוד", "ביצוע 2031")),
                    self._budget(heads=("תקציב 2031", "ביצוע 2030")),
                    self._budget(source="ocr"),
                    self._budget(rows=[[Cell("חדש"), Cell("1"), Cell("4"), Cell("", colspan=2)]]),
                    self._budget(rows=[[Cell("חדש"), Cell("7", colspan=2, flags=["table_cell_unconfirmed"]),
                                        Cell("8", colspan=2)]])):
            self.assertEqual(self._xlsx_cells(doc)["B2"].get("t"), "inlineStr")

    def test_one_sum_or_sums_consistent_with_decimal_commas_do_not_decide(self):
        doc = self._budget()
        doc.blocks[0].cells[-1][-1].text = "1,191"
        self.assertEqual(self._xlsx_cells(doc)["B5"].get("t"), "inlineStr")
        for row, text in zip(doc.blocks[0].cells[1:], ("1,400", "1,800", "2,100", "5,300")):
            row[1].text = row[2].text = text
        self.assertEqual(self._xlsx_cells(doc)["B5"].get("t"), "inlineStr")

    def test_quantities_and_range_labels(self):
        from decimal import localcontext

        doc = _doc()
        doc.blocks = [Block("table", cells=[
            [Cell("Age"), Cell("Tel Aviv"), Cell("מספר עובדים"), Cell("מחיר")],
            [Cell("3-5"), Cell("1,876.10"), Cell("300"), Cell("15,000 ₪ ")],
            [Cell("+60"), Cell("(2)"), Cell("001"), Cell("12.34%")],
        ])]
        with localcontext() as context:
            context.prec = 2
            data = doc.to_xlsx()
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            sheet = ElementTree.fromstring(z.read("xl/worksheets/sheet1.xml"))
        cells = {c.get("r"): c for c in sheet.iter(f"{S}c")}
        for address in ("A2", "A3", "B3", "C3"):
            self.assertEqual(cells[address].get("t"), "inlineStr")
        for address, value in [("B2", "1876.10"), ("C2", "300"), ("D2", "15000"), ("D3", "0.1234")]:
            self.assertEqual(cells[address].findtext(f"{S}v"), value)

    def test_identifiers_warnings_and_source_message(self):
        doc = _doc()
        doc.blocks = [Block("heading", "דוח שנתי", page=0), Block("table", page=0, slide=4, cells=[
            [Cell("סעיף"), Cell("ID"), Cell("Phone"), Cell("Amount")],
            [Cell("1.2"), Cell("3984"), Cell("5432109"), Cell("57", flags=["table_cell_unconfirmed"])],
            [Cell("טקסט ארוך " * 12), Cell("007"), Cell("1-2"), Cell("", flags=["ocr_empty_with_ink"])],
        ])]
        with zipfile.ZipFile(io.BytesIO(doc.to_xlsx())) as z:
            sheet = ElementTree.fromstring(z.read("xl/worksheets/sheet1.xml"))
            styles = ElementTree.fromstring(z.read("xl/styles.xml"))
        cells = {c.get("r"): c for c in sheet.iter(f"{S}c")}
        self.assertTrue(all(cells[col + "2"].get("t") == "inlineStr" for col in "ABCD"))
        self.assertEqual(cells["D2"].get("s"), cells["D3"].get("s"))
        xf = styles.find(f"{S}cellXfs")[int(cells["D2"].get("s"))]
        self.assertEqual(xf.get("fillId"), "2")
        self.assertEqual(xf.find(f"{S}alignment").get("wrapText"), "1")
        self.assertGreater(float(sheet.find(f".//{S}col").get("width")), 20)
        tip = sheet.find(f".//{S}dataValidation")
        self.assertEqual(tip.get("sqref"), "A1")
        self.assertIn("Tables only", tip.get("prompt"))
        self.assertIn("דוח שנתי", tip.get("prompt"))
        self.assertIn("s4", tip.get("promptTitle"))

    def test_no_tables_gives_one_empty_sheet(self) -> None:
        doc = Document(sha256="0" * 64, size=1, format="pdf", format_evidence="test")
        self.assertEqual([b for b in _read_back(doc.to_xlsx()).blocks if b.kind == "table"], [])


class CliTest(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        self.input = self.dir / "in.xlsx"
        self.input.write_bytes(_doc().to_xlsx())

    def test_xlsx_by_suffix(self) -> None:
        out = self.dir / "out.xlsx"
        with contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(main([str(self.input), "--no-ocr", "-o", str(out)]), 0)
        self.assertEqual(len([b for b in _read_back(out.read_bytes()).blocks if b.kind == "table"]), 2)

    def test_csv_writes_one_file_per_table(self) -> None:
        out = self.dir / "t.csv"
        with contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(main([str(self.input), "--no-ocr", "-o", str(out)]), 0)
        self.assertFalse(out.exists())
        first = (self.dir / "t-1.csv").read_bytes().decode("utf-8")
        self.assertTrue(first.startswith("שם,,סכום\r\n"))
        self.assertTrue((self.dir / "t-2.csv").exists())

    def test_csv_of_two_inputs_never_overwrites_one_file(self) -> None:
        # "a" has two tables (a-1.csv, a-2.csv); "a-1" has one (a-1.csv too).
        def page(*names: str) -> str:
            return "<html><body>" + "<p>טקסט</p>".join(
                f"<table><tr><td>{n}</td><td>ערך</td></tr></table>" for n in names) + "</body></html>"

        two, one = self.dir / "a.html", self.dir / "a-1.html"
        two.write_text(page("ראשונה", "שנייה"), encoding="utf-8")
        one.write_text(page("אחרת"), encoding="utf-8")
        for order, kept in (((two, one), {"a-1.csv": "ראשונה,ערך", "a-2.csv": "שנייה,ערך"}), ((one, two), {"a-1.csv": "אחרת,ערך"})):
            with self.subTest(first=order[0].name):
                out = self.dir / f"out-{order[0].stem}"
                err = io.StringIO()
                with contextlib.redirect_stderr(err):
                    status = main([str(order[0]), str(order[1]), "-f", "csv", "-o", str(out)])
                self.assertEqual({p.name: p.read_text(encoding="utf-8").strip() for p in out.iterdir()}, kept)
                self.assertEqual(status, 1)
                self.assertIn("a-1.csv", err.getvalue())

    def test_csv_to_standard_output_keeps_crlf(self) -> None:
        buffer = io.BytesIO()
        stdout = mock.Mock(buffer=buffer, isatty=lambda: False)
        with mock.patch("sys.stdout", stdout), contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(main([str(self.input), "--no-ocr", "-f", "csv"]), 0)
        text = buffer.getvalue().decode("utf-8")
        self.assertTrue(text.startswith("שם,,סכום\r\n"))
        self.assertNotIn("\r\r", text)
        self.assertIn("\r\n\r\nCode,Date\r\n", text)  # tables separated by an empty line


if __name__ == "__main__":
    unittest.main()
