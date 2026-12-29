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
