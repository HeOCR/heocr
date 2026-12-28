"""Header grammar on invented OCR words. No OCR executable or weights."""
from io import BytesIO
import unittest
from unittest.mock import Mock, patch

from PIL import Image, ImageDraw

import heocr
from heocr.cli import _parser
from heocr.ocr.tesseract import OcrLine, OcrResult, OcrWord
from heocr.pdf.numeric_grid import reconstruct
from heocr.pdf.numeric_headers import recover
from heocr.table_export import table_grid
from tests.synth.numeric_scan import header_sheet


def sheet(rtl=False, **kwargs):
    image, result = header_sheet(**kwargs)
    table, direction = reconstruct(result, image.width, default_rtl=rtl)
    assert direction == rtl
    return table, image


def words(table):
    return [id(w) for row in table.rows for cell in row for piece in cell for w in piece.words]


class NumericHeadersTest(unittest.TestCase):
    def test_nested_labels_preserve_body_pieces_and_logical_order(self):
        for rtl in (False, True):
            for wrap in (False, True):
                with self.subTest(rtl=rtl, wrap=wrap):
                    table, image = sheet(rtl, wrap=wrap)
                    out = recover(table, image, rtl, lambda: False)
                    self.assertIsNotNone(out)
                    self.assertEqual(len(out.rows), 12)
                    self.assertEqual(out.spans, {(0, 0): 2, (0, 1): 2})
                    self.assertEqual([cell[0].text for cell in out.rows[0]],
                                     ["East", "West"] if rtl else ["West", "East"])
                    self.assertEqual(len(out.rows[1]), 4)
                    self.assertEqual(len(out.rows[1][0]), 2 if wrap else 1)
                    self.assertCountEqual(words(out), words(table))
                    self.assertIs(out.rows[2], table.rows[2 + wrap])
                    self.assertIs(out.cell_boxes[2], table.cell_boxes[2 + wrap])
                    left, right = sorted(out.cell_boxes[0])
                    self.assertEqual(left[2], right[0])
                    self.assertEqual(out.cell_boxes[0][0], right if rtl else left)
                    self.assertEqual(out.cell_boxes[1][0][3], out.cell_boxes[2][0][1])

    def test_vertical_stub_and_covered_slots(self):
        for rtl in (False, True):
            table, image = sheet(rtl, stub=True)
            out = recover(table, image, rtl, lambda: False)
            col = 0 if rtl else 2
            self.assertEqual(out.rowspans, {(0, col): 2})
            self.assertEqual(out.rows[0][col][0].text, "Code")
            self.assertEqual(out.cell_boxes[0][col][3], out.cell_boxes[1][0][3])
            self.assertEqual(len(out.rows[1]), 4)
            self.assertCountEqual(words(out), words(table))

    def test_repeated_titles_preserve_hebrew_order(self):
        table, image = sheet(titles=2, ruled=False)
        out = recover(table, image, False, lambda: False)
        self.assertEqual(out.spans, {(0, 0): 4, (1, 0): 4})
        self.assertEqual(out.rows[0][0][0].text, "שנת דוח")
        self.assertCountEqual(words(out), words(table))
        self.assertIs(out.rows[2], table.rows[2])

    def test_ambiguous_or_stopped_keeps_original(self):
        table, image = sheet(titles=0, ruled=False)
        self.assertIsNone(recover(table, image, False, lambda: False))
        table, image = sheet(titles=1, ruled=False)  # only the words of the title come together
        out = recover(table, image, False, lambda: False)
        self.assertEqual((len(out.rows[0]), out.rows[1:], out.rowspans), (1, table.rows[1:], {}))
        table, image = sheet()
        self.assertIsNone(recover(table, image, False, lambda: True))
        self.assertIsNone(recover(table, image, False, Mock(side_effect=[False, True, True])))
        self.assertFalse(table.spans)
        self.assertFalse(table.rowspans)

    def test_cli_and_validation(self):
        self.assertIsNone(_parser().parse_args(["t.pdf"]).ocr_numeric_headers)
        self.assertTrue(_parser().parse_args(["--ocr-numeric-headers", "t.pdf"]).ocr_numeric_headers)
        with self.assertRaisesRegex(ValueError, "require the numeric grid"):
            heocr.extract(b"", ocr_numeric_headers=True, ocr_numeric_grid=False)

    def test_opt_in_reader_flags_and_export(self):
        for enabled, ruled in [(False, True), (True, False), (True, True)]:
            with self.subTest(enabled=enabled, ruled=ruled):
                image, result = header_sheet(ruled=ruled, stub=True)
                buf = BytesIO()
                image.save(buf, "PNG", dpi=(300, 300))
                engine = Mock(lang="heb", psm=3, version="invented", route=None, failures=0)
                engine.recognize.return_value = result
                proposer = Mock(record={"name": "tableformer"})
                proposer.page_tables.return_value = []
                with (
                    patch("heocr.pdf.reader.engine_for", return_value=engine),
                    patch("heocr.tableformer.TableFormerProposer", return_value=proposer),
                    patch("heocr.ocr.table_turns.table_turn", return_value=0) as turn,
                ):
                    doc = heocr.extract(
                        buf.getvalue(), tables="tableformer", tables_models="unused",
                        ocr_numeric_grid=True, ocr_numeric_headers=enabled,
                        ocr_scan_tables=False, ocr_try_turns=False, ocr_photo_pieces=False,
                        ocr_line_reader=False, check_numbers=False,
                    )
                self.assertEqual(turn.called, enabled)
                self.assertFalse(proposer.page_tables.called)
                self.assertEqual(heocr.validate(doc.to_dict()), [])
                self.assertIs(doc.options["ocr"]["numeric_headers"], enabled)
                block, = [b for b in doc.blocks if b.kind == "table"]
                for obj in (doc.pages[0], block):
                    self.assertIn("ocr_numeric_grid", obj.flags)
                    self.assertEqual("ocr_numeric_headers" in obj.flags, enabled and ruled)
                grid, merges = table_grid(block)
                self.assertEqual({len(row) for row in grid}, {5})
                if enabled and ruled:
                    self.assertEqual(sorted(x[2:] for x in merges), [(1, 2), (1, 2), (2, 1)])
                    self.assertTrue(all(c.bbox for row in block.cells for c in row))
                else:
                    self.assertEqual(merges, [])

    def test_a_note_beside_the_column_names_is_not_lost(self):
        """A page number on the same OCR line as names that stand apart above the figures. #828 took the line's names for the
        header and lost the rest of the line, with nothing said."""
        for rtl in (False, True):
            with self.subTest(rtl=rtl):
                places = range(1300, 499, -200) if rtl else range(300, 1101, 200)
                note = [(140, "Sheet"), (60, "12")] if rtl else [(1260, "Sheet"), (1340, "12")]
                rows = [(100, [*zip(places, ("Homes", "Flats", "Rent", "Price", "Total")), *note]),
                        (134, [*zip(places, ("new", "let", "paid", "asked", "known"))])]
                rows += [(208 + 42 * i, [(x, f"{1003 + 37 * i + 211 * k:,}") for k, x in enumerate(places)]) for i in range(18)]
                image = Image.new("L", (1600, 1200), 255)
                draw = ImageDraw.Draw(image)
                lines = []
                for y, row in rows:
                    found = [OcrWord(text, [x - 7 * len(text), y, x + 7 * len(text), y + 20], 94) for x, text in sorted(row)]
                    for word in found:
                        draw.rectangle(word.bbox, outline=0, width=3)
                    lines.append(OcrLine(" ".join(w.text for w in found), [found[0].bbox[0], y, found[-1].bbox[2], y + 20],
                                         [94] * len(found), ("1", str(y)), found))
                buf = BytesIO()
                image.save(buf, "PNG", dpi=(150, 150))
                engine = Mock(lang="heb", psm=3, version="invented", route=None, failures=0)
                engine.recognize.return_value = OcrResult(lines)
                with patch("heocr.pdf.reader.engine_for", return_value=engine), patch("heocr.ocr.table_turns.table_turn", return_value=0):
                    doc = heocr.extract(buf.getvalue(), ocr_numeric_grid=True, ocr_scan_tables=False, ocr_try_turns=False,
                                        ocr_photo_pieces=False, ocr_line_reader=False, check_numbers=False)
                self.assertIn("ocr_numeric_grid", doc.pages[0].flags)
                self.assertCountEqual(doc.text.replace("|", " ").split(), [w.text for line in lines for w in line.words])
