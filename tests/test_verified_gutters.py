"""Invented scans for geometry-only splits."""

from inspect import signature
from io import BytesIO
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from PIL import Image, ImageDraw

from heocr import extract
from heocr.cli import _parser
from heocr.contract import Block, Cell, Line
from heocr.models import LINE_READER
from heocr.ocr.beside import in_items as original_margin
from heocr.ocr.crnn import LineReading
from heocr.ocr.tesseract import OcrLine, OcrResult, OcrWord
from heocr.pdf.ocrrows import Piece, TableRows
from heocr.pdf.verified_gutters import locate_table, note_seams, split_line_crops, split_notes, split_table
from tests.test_ocr_order import FAKE, PdfPage, make_pdf


def word(text, x, y, width=25):
    return OcrWord(text, [x, y, x + width, y + 10], 90)


def reading(words):
    return OcrLine(" ".join(w.text for w in words),
                   [min(w.bbox[0] for w in words), min(w.bbox[1] for w in words),
                    max(w.bbox[2] for w in words), max(w.bbox[3] for w in words)],
                   words=words)


def regulation():
    body = []
    for n, y in enumerate((20, 34, 48, 71, 85, 99, 122, 136, 150)):
        words = [word("סעיף", 400, y), word("בדיקה", 362, y),
                 word("מסמך", 322, y), word("+2.25", 284, y)]
        if n % 3 == 0:
            words.append(word("הערה", 517, y, 37))
        body.append(reading(words))
    return body


def budget():
    data, grid, lines = [], [], []
    for n in range(4):
        y = 14 * n
        label = [word("תקציב", 314, y), word("אזורי", 282, y)]
        amount = word(f"-{n + 2}.50", 206, y, 33)
        code = word("סעיף", 380, y)
        line = reading([code, *label, amount])
        grid.append([[Piece(line, [code])], [Piece(line, [*label, amount])]])
        data.append([Cell(code.text), Cell(" ".join(w.text for w in [*label, amount]))])
        lines.append(line)
    return Block("table", direction="rtl", cells=data), TableRows(grid, lines)


class VerifiedGuttersTests(unittest.TestCase):
    def test_opt_in_in_api_and_cli(self):
        self.assertIs(signature(extract).parameters["ocr_verified_gutters"].default, False)
        self.assertFalse(_parser().parse_args(["invented.png"]).ocr_verified_gutters)
        self.assertTrue(_parser().parse_args(["invented.png", "--ocr-verified-gutters"]).ocr_verified_gutters)

    def test_extract_reuses_the_scan_reading(self):
        raster = Image.new("L", (600, 800), 255)
        draw = ImageDraw.Draw(raster)
        tsv = ["level page_num block_num par_num line_num word_num left top width height conf text".replace(" ", "\t")]
        scale = 300 / 72
        for rank, line in enumerate(regulation(), 1):
            for k, item in enumerate(line.words, 1):
                left, top, right, bottom = item.bbox
                top, bottom = top + 210, bottom + 210
                draw.rectangle((left, top, right, bottom), fill=0)
                coords = [round(v * scale) for v in (left, top, right - left, bottom - top)]
                tsv.append("\t".join(map(str, [5, 1, 1, 1, rank, k, *coords, 90, item.text])))
        pdf = make_pdf([PdfPage(width=600, height=800, rasters=[(0, 0, 600, 800, raster)])])
        with TemporaryDirectory() as temp:
            folder = Path(temp)
            (folder / "heb.traineddata").write_bytes(b"invented model")
            fixture = folder / "notes.tsv"
            fixture.write_text("\n".join(tsv), encoding="utf-8")
            opts = dict(ocr_model="heb", tesseract=FAKE, reading_order="rules", check_numbers=False,
                        ocr_recover_lines=False, ocr_line_reader=False, ocr_try_turns=False,
                        ocr_tick_boxes=False, ocr_digit_boxes=False,
                        # The official-scan reviews split some gutters first; test this step alone.
                        ocr_ink_gap_split=False, ocr_wrapped_rule_tables=False, ocr_official_order=False, ocr_numeric_alternatives=False)
            with patch.dict(os.environ, {"FAKE_TESSDATA": temp, "FAKE_TSV": str(fixture)}):
                os.environ.pop("TESSDATA_PREFIX", None)
                baseline = extract(pdf, **opts)
                with patch("heocr.ocr.beside.in_items", return_value=None) as ordinary_margin:
                    # Exercise real corroboration inside the opt-in step, and
                    # keep the fixture's later ordinary margin pass inert.
                    def verified_only(lines, *args, **options):
                        return original_margin(lines, *args, **options) if options.get("keep_splits") else None
                    ordinary_margin.side_effect = verified_only
                    opt = extract(pdf, ocr_verified_gutters=True, **opts)
        self.assertNotIn("ocr_verified_note_gutter", baseline.pages[0].flags)
        self.assertIn("ocr_verified_note_gutter", opt.pages[0].flags)
        self.assertCountEqual(opt.text.split(), baseline.text.split())

    def test_right_margin_split_preserves_signed_number_and_coordinates(self):
        lines = regulation()
        seams = note_seams(lines, 600)
        self.assertEqual(len(seams), 15)
        records = [Line(line.text, [v / 2 for v in line.bbox]) for line in lines]
        old = records[0]
        start = old.text.index("+2.25")
        old.number_boxes = [{"text": "+2.25", "start": start, "end": start + 5,
                             "bbox": [v / 2 for v in lines[0].words[-2].bbox]}]
        block = Block("text", source="ocr", text="\n".join(line.text for line in records), lines=records)
        mappings = {id(record): raw for record, raw in zip(records, lines)}
        self.assertEqual(split_notes([block], mappings, seams, 2), 3)
        self.assertEqual(block.lines[0].text, "הערה")
        self.assertEqual(block.lines[0].bbox, [258.5, 10, 277, 15])
        self.assertEqual(block.lines[1].text, "סעיף בדיקה מסמך +2.25")
        self.assertEqual(block.lines[1].to_dict()["number_boxes"][0]["text"], "+2.25")
        self.assertCountEqual(block.text.split(), " ".join(line.text for line in lines).split())

    def test_revised_recognition_and_plain_lines_are_preserved(self):
        lines = regulation()
        revised = Line(lines[0].text.replace("בדיקה", "הבדיקה"), lines[0].bbox)
        block = Block("text", source="ocr", text=revised.text, lines=[revised])
        self.assertEqual(split_notes([block], {id(revised): lines[0]}, note_seams(lines, 600), 1), 0)
        self.assertIs(block.lines[0], revised)
        self.assertFalse(note_seams([line for line in lines if len(line.words) == 4], 600))

    def test_crop_split_keeps_the_section_number_with_its_body(self):
        body = word("סעיף", 320, 20, 45)
        amount = word("−2.25", 270, 20)
        number = word("3.", 395, 20, 14)
        note = word("הגדרות", 510, 20, 48)
        line = reading([note, number, body, amount])
        seams = {id(number): 380}
        parts, count = split_line_crops([line], seams)
        self.assertEqual(count, 1)
        self.assertEqual(seams, {})
        self.assertEqual([part.text for part in parts], ["הגדרות", "3. סעיף −2.25"])
        self.assertEqual([part.bbox for part in parts], [[510, 20, 558, 30], [270, 20, 409, 30]])
        only_number = reading([number, body, amount])
        self.assertEqual(split_line_crops([only_number], {id(number): 380}), ([only_number], 0))
        line.number_readings = [{"first": "−2.25", "second": "+2.25"}]
        self.assertEqual(split_line_crops([line], {id(number): 380}), ([line], 0))

    def test_gutter_opt_in_passes_separate_crops_to_the_line_reader(self):
        lines = regulation()
        image = Image.new("L", (600, 220), 255)
        draw = ImageDraw.Draw(image)
        for line in lines:
            for item in line.words:
                draw.rectangle(item.bbox, fill=0)
        raster = BytesIO()
        image.save(raster, "PNG", dpi=(300, 300))
        for enabled in (False, True):
            with self.subTest(enabled=enabled):
                engine = Mock(lang="heocr_modern_measured", route=None, version="tesseract fixture", psm=3)
                engine.recognize.return_value = OcrResult(lines)
                model = Mock(sha256=LINE_READER.sha256, alphabet=tuple("".join(line.text for line in lines)),
                             version="line reader fixture", settles_words=False)
                model.read_many.side_effect = lambda crops, **opts: [LineReading("")] * len(crops)

                def verified_only(lines, *args, **options):
                    return original_margin(lines, *args, **options) if options.get("keep_splits") else None

                with (patch("heocr.pdf.reader.engine_for", return_value=engine),
                      patch("heocr.ocr.crnn.line_reader_for", return_value=model),
                      patch("heocr.ocr.beside.in_items", side_effect=verified_only),
                      patch("heocr.pdf.reader._taken_by_camera", return_value=False),
                      patch("heocr.pdf.reader.short_for_ink", return_value=(False, 0))):
                    doc = extract(raster.getvalue(), ocr_gutter_reread=enabled, reading_order="rules",
                                  ocr_recover_lines=False, check_numbers=False, ocr_try_turns=False,
                                  ocr_ink_gap_split=False, ocr_wrapped_rule_tables=False, ocr_official_order=False, ocr_numeric_alternatives=False)
                self.assertEqual(doc.pages[0].signals.get("ocr_gutter_reread", 0), 3 if enabled else 0)
                widths = [crop.width for crop in model.read_many.call_args.args[0]]
                self.assertEqual(len(widths), len(lines) + (3 if enabled else 0))
                self.assertEqual(sum(w < 50 for w in widths), 3 if enabled else 0)
        self.assertTrue(_parser().parse_args(["invented.png", "--ocr-gutter-reread"]).ocr_gutter_reread)

    def test_repeated_gutter_splits_cells_without_new_readings(self):
        block, table = budget()
        self.assertEqual(split_table(block, table, 2), 4)
        self.assertEqual([c.text for c in block.cells[0]], ["סעיף", "תקציב אזורי", "-2.50"])
        self.assertEqual(block.cells[0][-1].bbox, [103, 0, 119.5, 5])
        self.assertEqual(block.cells[-1][-1].text, "-5.50")

    def test_verified_row_cells_keep_geometry_without_changing_text(self):
        block, table = budget()
        before = [[cell.text for cell in row] for row in block.cells]
        self.assertEqual(locate_table(block, table, 2), 0)
        table.horizontal_rules = True
        self.assertEqual(locate_table(block, table, 2), 8)
        self.assertEqual([[cell.text for cell in row] for row in block.cells], before)
        self.assertEqual(block.cells[0][0].bbox, [190, 0, 202.5, 5])
        self.assertEqual(locate_table(block, table, 2), 0)

    def test_unsupported_gap_and_signed_number_evidence_are_preserved(self):
        block, table = budget()
        block.cells[0][1].flags.append("as_printed")
        self.assertEqual(split_table(block, table, 2), 0)
        self.assertIn("-2.50", block.cells[0][1].text)
        block, table = budget()
        table.rows[0][1][0].words[-1].bbox = [273, 0, 303, 10]
        self.assertEqual(split_table(block, table, 2), 0)
        self.assertEqual(len(block.cells[0]), 2)


if __name__ == "__main__":
    unittest.main()
