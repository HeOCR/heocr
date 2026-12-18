"""Faint grids and split rows on synthetic Hebrew scans."""

import csv
import io
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import heocr
from heocr.contract import Block
from heocr.ocr.tesseract import OcrLine, OcrResult
from heocr.pdf import ocrtables, table_continuations, table_edges
from heocr.pdf.reader import _flag_cells_out_of_column, _garbled_cell, _ocr_tables
from heocr.pdf.table_edges import faint_forms, sparse_form
from tests.synth.pale_forms import draw_grid, part, sheet, split_form


def recover(image, doc=None):
    return faint_forms(image, 1, doc or SimpleNamespace(pages=[]), int(doc is not None), 600, 800)


class FaintFormsTest(unittest.TestCase):
    def test_two_grids_keep_the_separating_prose_outside(self):
        image = draw_grid(sheet(), (100, 155, 210, 265))
        draw_grid(image, (380, 435, 490, 545))
        tables = sorted(recover(image), key=lambda t: t.bbox[1])
        self.assertEqual([t.bbox[1::2] for t in tables], [[100, 265], [380, 545]])
        self.assertEqual([[len(row) for row in t.rows] for t in tables], [[3] * 3, [3] * 3])
        self.assertFalse(recover(draw_grid(sheet(), (100, 155, 210), border=245)))

    def test_open_first_row_needs_matching_rails_on_the_preceding_page(self):
        image = draw_grid(sheet(), (90, 220, 260, 300), open_top=True)
        self.assertFalse(recover(image))
        doc = split_form()
        table, = recover(image, doc)
        self.assertIn("table_open_top_matched", table.flags)
        self.assertEqual(table.rows[0][1]["box"], [220, 90, 380, 220])
        shifted = draw_grid(sheet(), (90, 220, 260, 300), xs=(60, 220, 405, 540), open_top=True)
        self.assertFalse(recover(shifted, doc))

    def test_single_open_row_needs_matching_tracks_and_text_inside_a_cell(self):
        doc = split_form()
        page = draw_grid(sheet(), (90, 135), open_top=True)
        line = SimpleNamespace(bbox=[400, 100, 475, 118], text="בפינה השמאלית")

        def head(image, lines):
            return table_edges.recover(image, 1, [], lines, doc, 1, 600, 800)

        row, = head(page, [line])
        self.assertIn("table_open_top_matched", row.flags)
        self.assertIn("table_page_edge_head", row.flags)
        self.assertEqual(row.rows[0][1]["box"], [220, 90, 380, 135])
        self.assertFalse(head(page, []))
        self.assertFalse(head(page, [SimpleNamespace(bbox=[10, 95, 42, 118])]))
        self.assertFalse(head(draw_grid(sheet(), (90, 135), xs=(60, 220, 400, 540), open_top=True), [line]))
        self.assertFalse(head(draw_grid(sheet(), (90, 135)), [line]))
        doc.blocks[0].flags.remove("table_open_bottom")
        self.assertFalse(head(page, [line]))

    def test_short_open_foot_uses_a_local_grid_and_rejects_an_extra_track(self):
        page = draw_grid(sheet(), (100, 155, 210))
        grids = recover(page)
        draw_grid(page, (680, 710), open_bottom=True)
        line = SimpleNamespace(bbox=[400, 685, 475, 700], text="איזה צבע נבחר")
        row, = table_edges.recover(page, 1, grids, [line], split_form(), 0, 600, 800)
        self.assertIn("table_open_bottom", row.flags)
        self.assertIn("table_page_edge_tail", row.flags)
        draw_grid(page, (680, 710), xs=(60, 220, 300, 380, 540), open_bottom=True)
        self.assertFalse(table_edges.recover(page, 1, grids, [line], split_form(), 0, 600, 800))

    def test_one_wrapped_row_keeps_its_three_cells(self):
        table, = recover(draw_grid(sheet(), (200, 234)))
        self.assertEqual([c["col"] for c in table.rows[0]], [0, 1, 2])

    def test_join_split_answer_without_mutating_page_evidence(self):
        doc = split_form()
        first, second = doc.blocks
        doc.blocks.extend([
            Block("text", "דף 4 מתוך 8", page=0, bbox=[255, 760, 345, 772]),
            Block("text", "דף 5 מתוך 8", page=1, bbox=[255, 760, 345, 772]),
        ])
        table_continuations.mark(doc)
        self.assertIn("table_row_continuation", second.flags)
        data, = doc.tables_csv()
        rows = list(csv.reader(io.StringIO(data)))
        self.assertEqual(len(rows), 5)
        self.assertEqual(rows[2], ["אילו שינויים נעשו", "המדפים נצבעו\nונוספו גלגלים", "מחסן צפוני"])
        self.assertEqual(rows[3], ["האם הדלת פתוחה", "לא", "מפתח במגירה"])
        self.assertEqual(first.cells[-1][1].text, "המדפים נצבעו")
        self.assertEqual(second.cells[0][1].text, "ונוספו גלגלים")
        self.assertEqual(doc.tables_csv(), [data])

    def test_split_note_and_question_preserve_all_three_columns_in_order(self):
        doc = split_form()
        doc.blocks[0].cells[-1][1].text = ""
        doc.blocks[0].cells[-1][2].text = "יש לבדוק גם"
        table_continuations.mark(doc)
        data, = doc.tables_csv()
        self.assertEqual(list(csv.reader(io.StringIO(data)))[2],
                         ["אילו שינויים נעשו", "ונוספו גלגלים", "יש לבדוק גם\nמחסן צפוני"])

        doc = split_form()
        doc.blocks[0] = part(0, (675, 710), [("מה צבע הדלת", "כחול", "ליד השער")],
                             ["table_open_bottom", "table_page_edge_tail"])
        doc.blocks[1].flags = ["ruled_table", "table_open_top"]
        for cell, value in zip(doc.blocks[1].cells[0], ("במחסן החדש", "", "")):
            cell.text = value
        table_continuations.mark(doc)
        data, = doc.tables_csv()
        self.assertEqual(list(csv.reader(io.StringIO(data)))[0],
                         ["מה צבע הדלת\nבמחסן החדש", "כחול", "ליד השער"])
        self.assertEqual(doc.blocks[0].cells[0][0].text, "מה צבע הדלת")

    def test_one_finishing_word_requires_verified_standalone_head(self):
        for flags, word, joined in (([], "החדשה", False), (["table_page_edge_head"], "123", False),
                                    (["table_page_edge_head"], "החדשה", True)):
            with self.subTest(flags=flags, word=word):
                doc = split_form()
                doc.blocks[0].cells[-1][0].text = "מה צבע הדלת"
                doc.blocks[1] = part(1, (90, 125), [(word, "", "")], ["table_open_top_matched", *flags])
                table_continuations.mark(doc)
                self.assertEqual("table_row_continuation" in doc.blocks[1].flags, joined)

    def test_faint_frame_fallback_reuses_the_rule_search(self):
        page = draw_grid(sheet(), (100, 155, 210), border=219)
        with patch.object(ocrtables, "image_rulings", wraps=ocrtables.image_rulings) as search:
            table, = ocrtables.tables_in(page, 1)
        self.assertEqual(len(table.rows), 2)
        frame_level = 255 - ocrtables.FAINT_RULE_DELTA
        self.assertEqual(sum(call.args[2:] == (frame_level,) for call in search.call_args_list), 1)

    def test_small_timed_forms_batch_both_engines_only_with_time_to_spare(self):
        image = draw_grid(sheet(), (100, 155, 210), filled=True)
        grid, = recover(image)
        grid.flags.clear()
        doc = split_form()
        doc._deadline = 140
        engine = Mock(lang="heb", route=None, version="fixture")
        engine.recognize.return_value = OcrResult([OcrLine("צבע", [8, 8, 30, 18], [99])])
        numbers = Mock()
        with (patch("heocr.pdf.reader._cells_ahead") as batch,
              patch("heocr.contract._now", return_value=10) as clock):
            _ocr_tables(doc, 0, engine, image, 1, [grid], numbers)
            batch.assert_called_once_with(engine, numbers, image, 1, [grid], None, ())
            batch.reset_mock()
            clock.return_value = 125
            _ocr_tables(doc, 0, engine, image, 1, [grid], numbers)
            batch.assert_not_called()

    def test_intervening_text_and_complete_answers_are_not_swallowed(self):
        doc = split_form()
        doc.blocks.append(Block("text", "פרק נפרד", page=1, bbox=[310, 45, 520, 70]))
        table_continuations.mark(doc)
        self.assertEqual(len(doc.tables_csv()), 2)
        doc = split_form()
        doc.blocks[0].cells[-1][0].text = "מה נצבע"
        doc.blocks[1].cells[0][2].text = ""
        table_continuations.mark(doc)
        self.assertNotIn("table_row_continuation", doc.blocks[1].flags)
        self.assertEqual(len(doc.tables_csv()[0].splitlines()), 6)

    def test_orientation_shortcut_leaves_dense_sheets_alone(self):
        small = draw_grid(sheet(), (100, 155, 210), filled=True)
        self.assertTrue(sparse_form(recover(small), small, 1))
        full = draw_grid(sheet(), list(range(100, 601, 50)), filled=True)
        self.assertTrue(recover(full))
        self.assertFalse(sparse_form(recover(full), full, 1))
        self.assertFalse(sparse_form([], full, 1))

    def test_disabled_scan_tables_skip_the_faint_form_probe(self):
        buf = io.BytesIO()
        draw_grid(sheet(), (100, 155, 210), filled=True).save(buf, "PNG", dpi=(72, 72))
        engine = Mock(lang="heb", psm=3, version="fixture", route=None, failures=0)
        engine.recognize.return_value = OcrResult([])
        with (patch("heocr.pdf.reader.engine_for", return_value=engine),
              patch("heocr.pdf.table_edges.faint_forms", return_value=[]) as probe):
            heocr.extract(buf.getvalue(), ocr_scan_tables=False, ocr_try_turns=False,
                          ocr_photo_pieces=False, ocr_line_reader=False, check_numbers=False)
        engine.recognize.assert_called()
        probe.assert_not_called()

    def test_scan_skips_orientation_and_reads_independent_cells(self):
        page = draw_grid(sheet(), (100, 155, 210), filled=True)
        draw_grid(page, (355, 410, 465), filled=True)
        buf = io.BytesIO()
        page.save(buf, "PNG", dpi=(72, 72))
        engine = Mock(lang="heb", psm=3, version="fixture", route=None, failures=0)
        engine.recognize.side_effect = lambda crop, **kw: (
            OcrResult([OcrLine("תוכן", [8, 8, 30, 18], [99])]) if crop.width > crop.height else OcrResult([]))
        with (patch("heocr.pdf.reader.engine_for", return_value=engine),
              patch("heocr.pdf.scantables.available", return_value=False),
              patch("heocr.pdf.reader._automatic_sheet", return_value=False) as probe):
            doc = heocr.extract(buf.getvalue(), ocr_scan_tables=True, ocr_try_turns=False,
                                ocr_photo_pieces=False, ocr_line_reader=False, check_numbers=False)
        probe.assert_not_called()
        tables = [b for b in doc.blocks if b.cells]
        self.assertEqual([len(b.cells) for b in tables], [2, 2])
        self.assertEqual([c.text for b in tables for row in b.cells for c in row], ["תוכן"] * 12)
        self.assertEqual(heocr.validate(doc.to_dict()), [])

    def test_footnote_and_prose_with_digits_are_not_garbled_amounts(self):
        self.assertFalse(_garbled_cell("האם נצבעו כל הקירות (כולל המבואה)*"))
        self.assertTrue(_garbled_cell("אב*ג"))
        self.assertTrue(_garbled_cell("האם נצבעו כל הקירות (כולל המבואה)**"))
        doc = split_form()
        block = doc.blocks[0]
        block.cells[0][1].text = "תשובה"
        block.cells[1][1].text = "השער סגור כבר 4 ימים"
        block.cells[2][1].text = "לא"
        block.cells.append(block.cells[1])
        grid, = recover(draw_grid(sheet(), (100, 155, 210, 265, 320)))
        _flag_cells_out_of_column(doc, 0, grid, block.cells, (0, 0))
        self.assertFalse(doc.unread)
