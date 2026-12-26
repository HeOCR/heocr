"""A scanned table that came out with several printed rows in one of its rows is read again as one number sheet: a scripted
first reading and engine, invented text only."""
from io import BytesIO
import unittest
from unittest.mock import Mock, patch

import heocr
from heocr.contract import Block, Cell, Page, Unread
from heocr.ocr.tesseract import OcrLine, OcrResult, OcrWord
from heocr.pdf import numeric_grid, reader
from tests.synth.numeric_scan import header_sheet

COLUMNS = [" ".join(str(100 + 10 * i + j) for i in range(10)) for j in range(4)]  # what header_sheet prints, column by column
HEADS = ["Label0", "Label1", "Label2", "Label3"]


def first_reading(cells, *, text="", direction="ltr", flags=(), signals=(), unread=()):
    def read(doc, index, page, width, height, page_class, page_signals, page_text, page_flags, *rest, **options):
        ocr = {"status": "unverified", "mean_confidence": 90.0}
        doc.blocks.append(Block(kind="table", page=index, bbox=[5.0, 5.0, 90.0, 60.0], source="ocr", direction=direction,
                                flags=list(flags), cells=[[Cell(value) for value in row] for row in cells], ocr=ocr))
        if text:
            doc.blocks.append(Block(kind="text", text=text, page=index, bbox=[5.0, 62.0, 90.0, 70.0], source="ocr", ocr=ocr))
        doc.unread.extend(Unread(scope="page", reason=reason, page=index) for reason in unread)
        doc.pages.append(Page(index, width, height, page_class, "ocr", {**page_signals, **dict(signals)},
                              {"chars_total": 0, "chars_read": 60}, list(page_flags)))

    return read


class StackedRowsTest(unittest.TestCase):
    def read(self, once, *, turn=0, short=False, **options):
        page, result = header_sheet()
        stream = BytesIO()
        page.save(stream, "PNG", dpi=(300, 300))
        engine = Mock(lang="heb", psm=3, version="invented", route=None, failures=0)
        engine.recognize.return_value = result
        with (
            patch.object(reader, "engine_for", return_value=engine),
            patch.object(reader, "_ocr_page_once", once),
            patch.object(reader, "short_for_ink", return_value=(short, .4)),
            patch.object(reader, "_read_misread_tables_by_pieces"),
            patch("heocr.ocr.table_turns.numeric_turn", return_value=turn) as probe,
            patch("heocr.pdf.numeric_lattice.bundled", return_value=None),
        ):
            doc = heocr.extract(stream.getvalue(), check_numbers=False, ocr_try_turns=False, **options)
        self.assertEqual(heocr.validate(doc.to_dict()), [])
        self.assertEqual(len(doc.pages), 1)
        return doc, probe.call_count

    def assertKept(self, doc, rows):
        table, = [block for block in doc.blocks if block.kind == "table"]
        self.assertEqual(len(table.cells), rows)
        self.assertNotIn("ocr_sheet_for_stacked_rows", doc.pages[0].flags)
        self.assertNotIn("numeric_grid", {k for k, v in doc.options["ocr"].items() if v is True and k == "numeric_grid"})

    def test_the_sheet_takes_the_place_of_the_stacked_table(self):
        doc, _ = self.read(first_reading([HEADS, COLUMNS], unread=["ocr_short_for_ink"]))
        self.assertIn("ocr_sheet_for_stacked_rows", doc.pages[0].flags)
        table, = [block for block in doc.blocks if block.kind == "table"]
        rows = [[cell.text for cell in row] for row in table.cells]
        for i in range(10):
            self.assertIn([str(100 + 10 * i + j) for j in range(4)], rows)
        self.assertEqual(doc.unread, [])  # what the replaced reading reported goes with it

    def test_one_table_takes_its_place_also_when_two_lists_would_be_told(self):
        with patch.object(numeric_grid, "two_lists", side_effect=lambda table: [table, table]):
            doc, _ = self.read(first_reading([HEADS, COLUMNS]))
        self.assertIn("ocr_sheet_for_stacked_rows", doc.pages[0].flags)
        self.assertEqual(len([block for block in doc.blocks if block.kind == "table"]), 1)

    def test_the_columns_run_as_in_the_first_reading(self):
        doc, _ = self.read(first_reading([HEADS[::-1], COLUMNS[::-1]], direction="rtl"))
        table, = [block for block in doc.blocks if block.kind == "table"]
        self.assertEqual(table.direction, "rtl")
        self.assertIn(["103", "102", "101", "100"], [[cell.text for cell in row] for row in table.cells])

    def test_ink_left_unread_is_still_reported(self):
        doc, _ = self.read(first_reading([HEADS, COLUMNS]), short=True)
        self.assertIn("ocr_sheet_for_stacked_rows", doc.pages[0].flags)
        self.assertIn("ocr_short_for_ink", doc.pages[0].flags)
        self.assertEqual([entry.reason for entry in doc.unread], ["ocr_short_for_ink"])

    def test_other_tables_are_not_read_again(self):
        for name, cells, flags in (
            ("one full cell", [HEADS, [COLUMNS[0], "a note", "", ""]], ()),
            ("a figure or two in a cell", [HEADS, ["12 13", "14 15", "16 17", "18"]], ()),
            ("a timetable", [HEADS, ["8:00-9:45 class 18+ from 8:15", "9:00-10:45 pool 16+ from 9:30", "", ""]], ()),
            ("a number sheet", [HEADS, COLUMNS], ("ocr_numeric_grid",)),
        ):
            with self.subTest(name):
                doc, probes = self.read(first_reading(cells, flags=flags))
                self.assertEqual(probes, 0)
                self.assertKept(doc, 2)

    def test_a_page_with_two_tables_is_not_made_one_sheet(self):
        def two(doc, *args, **options):
            first_reading([HEADS, COLUMNS])(doc, *args, **options)
            doc.blocks.append(Block(kind="table", page=0, bbox=[5.0, 70.0, 90.0, 80.0], source="ocr", direction="ltr",
                                    cells=[[Cell("a"), Cell("b")], [Cell("c"), Cell("d")]], ocr={"status": "unverified"}))

        doc, probes = self.read(two)
        self.assertEqual(probes, 0)
        self.assertEqual([len(block.cells) for block in doc.blocks], [2, 2])

    def test_the_first_reading_stays_when_the_sheet_loses_text(self):
        doc, probes = self.read(first_reading([HEADS, COLUMNS], text="a long paragraph under the table " * 5))
        self.assertEqual(probes, 1)
        self.assertKept(doc, 2)
        self.assertEqual(len(doc.blocks), 2)

    def test_the_first_reading_stays_when_there_is_no_grid_or_no_more_rows(self):
        with patch("heocr.pdf.numeric_grid.reconstruct", return_value=None):
            doc, _ = self.read(first_reading([HEADS, COLUMNS]), turn=90)
        self.assertKept(doc, 2)
        self.assertNotIn("ocr_page_turned", doc.pages[0].flags)
        rows = [HEADS, *[["1", "2", "3", "4"]] * 20, COLUMNS]
        doc, _ = self.read(first_reading(rows))
        self.assertKept(doc, 22)

    def test_boxes_and_the_option_keep_the_first_reading(self):
        doc, probes = self.read(first_reading([HEADS, COLUMNS]), ocr_numeric_grid=False)
        self.assertEqual(probes, 0)
        self.assertKept(doc, 2)
        doc, probes = self.read(first_reading([HEADS, COLUMNS], signals={reader.BOX_SIGNALS[0]: {}}.items()))
        self.assertEqual(probes, 0)
        self.assertKept(doc, 2)


class WordyNamesTest(unittest.TestCase):
    def test_long_names_outvote_the_figures_only_until_a_table_is_known(self):
        lines = []
        for i in range(10):
            y = 30 * i
            words = [OcrWord(str(100 + 10 * i + j), [100 * j, y, 100 * j + 30, y + 14], 94) for j in range(3)]
            words += [OcrWord("מילה", [400 + 36 * k, y, 430 + 36 * k, y + 14], 94) for k in range(12)]
            lines.append(OcrLine(" ".join(word.text for word in words), [0, y, 840, y + 14], [94] * len(words), ("1", str(i)), words))
        result = OcrResult(lines)
        self.assertIsNone(numeric_grid.reconstruct(result, 900, default_rtl=True))
        table, _ = numeric_grid.reconstruct(result, 900, default_rtl=True, wordy=True)
        self.assertEqual(len(table.rows), 10)

    def test_entries_count_a_name_once_and_every_figure(self):
        words = [OcrWord(text, [x, 0, x + 30, 14], 94) for text, x in (("12", 0), ("34", 36), ("שם", 100), ("ארוך", 136), ("אחר", 300))]
        self.assertEqual(numeric_grid._entries(OcrResult([OcrLine("", [0, 0, 330, 14], [94] * 5, ("1", "0"), words)])), 4)


if __name__ == "__main__":
    unittest.main()
