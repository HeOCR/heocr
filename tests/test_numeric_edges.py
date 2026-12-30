"""Invented number sheets with nearby print on either side of a rule."""

from io import BytesIO
import unittest
from unittest.mock import Mock, patch

import heocr
from heocr.ocr.tesseract import OcrWord
from heocr.pdf import numeric_grid
from tests.synth.numeric_scan import edge_sheet


class TableEdgeTest(unittest.TestCase):
    def test_scan_and_image_only_pdf_keep_the_same_numbers_between_the_title_and_note(self):
        for fmt in ("PNG", "PDF"):
            image, result = edge_sheet()
            stream = BytesIO()
            image.convert("RGB").save(stream, fmt, dpi=(300, 300), resolution=300)
            engine = Mock(lang="heb", psm=3, version="invented", route=None, failures=0)
            engine.recognize.return_value = result
            with (
                self.subTest(fmt=fmt),
                patch("heocr.pdf.reader.engine_for", return_value=engine),
                patch("heocr.ocr.table_turns.numeric_turn", return_value=0),
                patch("heocr.pdf.scantables.page_boxes", return_value=[]),
                patch("heocr.pdf.numeric_lattice.bundled", return_value=None),
            ):
                doc = heocr.extract(stream.getvalue(), check_numbers=False, ocr_numeric_headers=False)
                self.assertEqual(heocr.validate(doc.to_dict()), [])
                self.assertEqual([b.kind for b in doc.blocks], ["text", "table", "text"])
                title, table, note = doc.blocks
                self.assertEqual(title.text, "Table 3 Rainfall\n(2017–2020)")
                self.assertEqual(note.text, "Note: provisional totals")
                self.assertEqual([[c.text for c in row] for row in table.cells],
                                 [[str(100 + 10 * i + j) for j in reversed(range(4))] for i in range(10)])
                self.assertLessEqual(title.bbox[3], table.bbox[1])
                self.assertLessEqual(table.bbox[3], note.bbox[1])

    def parts(self, **options):
        from heocr.pdf.numeric_edges import parts

        image, result = edge_sheet(**options)
        table, _ = numeric_grid.reconstruct(result, image.width, default_rtl=False)
        return [(len(p.rows), text) for p, text in parts(table, image)]

    def test_no_edge_internal_rules_and_horizontal_lines_alone_change_nothing(self):
        for options in (dict(frame=False), dict(inside=True), dict(vertical=False)):
            with self.subTest(options=options):
                self.assertEqual(self.parts(**options), [(13, False)])

    def test_caption_between_two_grids_stays_between_them(self):
        self.assertEqual(self.parts(stacked=True), [(2, True), (10, False), (1, True), (10, False), (1, True)])

    def test_no_cut_through_a_rowspan_crossing_word_or_real_subtotal(self):
        from heocr.pdf.numeric_edges import parts

        for case in ("span", "word", "amount", "shared line"):
            image, result = edge_sheet()
            table, _ = numeric_grid.reconstruct(result, image.width, default_rtl=False)
            if case == "span":
                table.rowspans[1, 1] = 2
            elif case == "word":
                result.lines[1].words[0].bbox[3] = 90
            elif case == "amount":
                from heocr.pdf.ocrrows import Piece

                total = OcrWord("506", [300, 55, 330, 67], 90)
                table.rows[1][-1].append(Piece(result.lines[1], [total]))
            else:
                table.rows[2][0][0].line = result.lines[1]
            with self.subTest(case=case):
                self.assertFalse(parts(table, image)[0][1])

    def test_caption_keeps_its_warning_number_check_and_unread_location(self):
        from heocr.contract import Block, Cell, Unread
        from heocr.pdf.numeric_edges import as_text, parts

        image, result = edge_sheet()
        table, _ = numeric_grid.reconstruct(result, image.width, default_rtl=False)
        title, outside = parts(table, image)[0]
        self.assertTrue(outside)
        cells = [[Cell("\n".join(p.text for p in cell)) for cell in row] for row in title.rows]
        cells[0][1].flags.append("number_readers_differ")
        box = result.lines[0].words[0].bbox
        check = dict(first="Table 8", second="Table 3", row=0, column=1, bbox=box)
        block = Block(kind="table", cells=cells, checks={"number_readings": [check]}, flags=["ocr_unverified"])
        warning = Unread("block", "number_readers_differ", bbox=box, detail="row 0, column 1: check figure")
        other = Unread("block", "number_readers_differ", bbox=result.lines[2].bbox, detail="row 0, column 1: check figure")
        text = as_text(title, block, 1, [warning, other])
        self.assertIn("number_readers_differ", text.flags)
        self.assertIn("number_readers_differ", text.lines[0].flags)
        self.assertNotIn("number_readers_differ", text.lines[1].flags)
        self.assertEqual(text.checks["number_readings"], [dict(first="Table 8", second="Table 3", bbox=box)])
        self.assertEqual((warning.detail, warning.bbox), ("check figure", box))
        self.assertEqual(other.detail, "row 0, column 1: check figure")

    def test_english_and_hebrew_on_one_baseline_each_keep_their_own_direction(self):
        from heocr.pdf.numeric_edges import _lines

        pieces = [([10, 0, 50, 15], "Table 4", []), ([65, 1, 100, 16], "Totals\u200f", []),
                  ([130, 0, 170, 15], "נתונים", []), ([180, 0, 215, 15], "לוח 4", [])]
        self.assertEqual([line.text for line in _lines(pieces, 1, True)], ["לוח 4 נתונים", "Table 4 Totals\u200f"])

    def test_scanned_table_detector_keeps_score_on_table_and_returns_margin_text_once(self):
        image, result = edge_sheet()
        stream = BytesIO()
        image.save(stream, "PNG", dpi=(300, 300))
        engine = Mock(lang="heb", psm=3, version="invented", route=None, failures=0)
        engine.recognize.return_value = result
        table, _ = numeric_grid.reconstruct(result, image.width, default_rtl=True)
        table.detector_score = .91
        table.horizontal_rules = True
        with (
            patch("heocr.pdf.reader.engine_for", return_value=engine),
            patch("heocr.pdf.scantables.page_boxes", return_value=[(.91, [0, 0, *image.size])]),
            patch("heocr.pdf.scantables.find", return_value=([table], [.91])),
            patch("heocr.pdf.scantables.sign"),
        ):
            doc = heocr.extract(stream.getvalue(), check_numbers=False, ocr_numeric_grid=False)
        self.assertEqual(heocr.validate(doc.to_dict()), [])
        title, body, note = doc.blocks
        self.assertEqual([title.text, note.text], ["Table 3 Rainfall\n(2017–2020)", "Note: provisional totals"])
        self.assertEqual(len(body.cells), 10)
        self.assertEqual(body.checks["scan_table"]["score"], .91)
        for text in (title, note):
            self.assertNotIn("scan_table_detected", text.flags)
            self.assertNotIn("scan_table", text.checks or {})

    def test_notes_on_one_baseline_use_their_own_direction_even_when_the_table_runs_the_other_way(self):
        from heocr.pdf.numeric_edges import _lines

        pieces = [([10, 10, 110, 25], "(2) ללא דמי משלוח", []), ([215, 11, 340, 26], "(1) במחירים קבועים", [])]
        self.assertEqual([line.text for line in _lines(pieces, 1, False)], ["(1) במחירים קבועים", "(2) ללא דמי משלוח"])
        pieces = [([10, 10, 110, 25], "(1) Excluding fees", []), ([215, 11, 340, 26], "(2) Final", [])]
        self.assertEqual([line.text for line in _lines(pieces, 1, True)], ["(1) Excluding fees", "(2) Final"])

    def test_parallel_translations_read_down_each_side_before_a_shared_date(self):
        from heocr.pdf.numeric_edges import _lines

        pieces = [([10, 10, 110, 25], "Table 4", []), ([215, 11, 340, 26], "לוח 4", []),
                  ([10, 31, 105, 46], "Annual totals", []), ([200, 32, 340, 47], "סיכום שנתי", []),
                  ([145, 55, 205, 70], "(2000–2010)", [])]
        self.assertEqual([line.text for line in _lines(pieces, 1, False)],
                         ["Table 4", "Annual totals", "לוח 4", "סיכום שנתי", "(2000–2010)"])

    def test_figure_inside_a_note_needs_close_words_on_both_sides(self):
        from heocr.pdf.numeric_edges import _outside
        from heocr.pdf.ocrrows import Piece

        _, result = edge_sheet()
        line = result.lines[-1]
        words = [OcrWord(text, box, 94) for text, box in [
            ("Note: parcels over", [10, 10, 115, 24]), ("5.5", [121, 10, 149, 24]), ("kg only", [155, 10, 195, 24])]]
        row = [[Piece(line, [word])] for word in words]
        self.assertTrue(_outside([row], title=False))
        words[-1].bbox = [230, 10, 270, 24]
        self.assertFalse(_outside([row], title=False))

    def test_deskewed_title_inside_table_envelope_does_not_trigger_a_new_page_read(self):
        from heocr.contract import Block, Line
        from heocr.ocr.apart import columns_apart

        # When turned back to page coordinates the two rectangles can overlap.
        table = Block("table", bbox=[10, 90, 600, 440], flags=["unruled_table"])
        title = Block("text", lines=[Line("Roads", [500, 96, 560, 104]), Line("1999", [310, 88, 350, 96])])
        self.assertTrue(columns_apart([title, table]))
        title.flags.append("outside_table_rule")
        self.assertFalse(columns_apart([title, table]))

    def test_warning_on_one_piece_of_a_multiline_cell_only_follows_that_line(self):
        from heocr.contract import Block, Cell
        from heocr.pdf.numeric_edges import as_text
        from heocr.pdf.ocrrows import Piece, TableRows

        _, result = edge_sheet()
        held = [Piece(line, line.words) for line in result.lines[:2]]
        held[0].words[0].unconfirmed = True
        part = TableRows(rows=[[held]])
        cell = Cell("\n".join(p.text for p in held), flags=["number_readers_differ", "table_figures_unconfirmed"])
        entry = dict(first="2011", second="2017", row=0, column=0, bbox=[v / 2 for v in held[1].bbox])
        block = Block(kind="table", cells=[[cell]], checks={"number_readings": [entry]})
        text = as_text(part, block, 2, [])
        self.assertEqual([line.flags for line in text.lines], [["table_figures_unconfirmed"], ["number_readers_differ"]])
        self.assertEqual([line.text for line in text.lines], [p.text for p in held])
