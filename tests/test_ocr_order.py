"""Reading-order fixtures with invented text and geometry."""

from io import BytesIO
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from PIL import Image, ImageDraw

import heocr
from heocr.contract import Block, Line
from heocr.pdf.furniture import order_isolated_ocr_footer, order_official_folio
from heocr.pdf.ocrorder import order_across_disjoint_gaps
from heocr.pdf.reader import _OcrLineRecords, _order_ocr_gaps
from tests.synth.pdf import PdfPage, make_pdf
from tests.test_ocr import FAKE


def paragraph(left, right, *tops, text="מסלול מוצל"):
    lines = [Line(text, [left, top, right, top + 10]) for top in tops]
    return Block("text", text="\n".join(line.text for line in lines), page=1,
                 bbox=[left, min(tops), right, max(tops) + 10], lines=lines, source="ocr",
                 ocr={"status": "unverified", "words": len(lines) * 2})


class FooterOrderTest(unittest.TestCase):
    def test_detached_footer_follows_both_body_columns(self):
        prior = paragraph(40, 410, 90, text="דף קודם")
        first = paragraph(310, 510, 100, 115)
        footer = paragraph(40, 180, 725, text="סוף העמוד")
        left = paragraph(30, 240, 105, 120)
        blocks = [prior, first, footer, left]
        self.assertTrue(order_isolated_ocr_footer(blocks, 1, 600, 800))
        self.assertEqual(blocks, [prior, first, left, footer])
        self.assertIs(blocks[-1], footer)
        self.assertFalse(order_isolated_ocr_footer(blocks, 1, 600, 800))

    def test_connected_bottom_text_and_tables_keep_their_order(self):
        first = paragraph(310, 510, 100)
        footer = paragraph(40, 180, 725)
        near = paragraph(30, 550, 710)
        blocks = [first, footer, near]
        self.assertFalse(order_isolated_ocr_footer(blocks, 0, 600, 800))
        table = Block("table", page=1, bbox=[30, 105, 240, 150], source="ocr")
        blocks = [first, footer, table]
        self.assertFalse(order_isolated_ocr_footer(blocks, 0, 600, 800))


class OfficialFolioOrderTest(unittest.TestCase):
    def test_scan_pdf_moves_the_folio_by_default_and_records_the_choice(self):
        fields = "level page_num block_num par_num line_num word_num left top width height conf text".split()
        rows = ["\t".join(fields)]
        for block, (x, y, width, words) in enumerate((
            (1100, 700, 250, ("מבוא", "לדוגמה")),
            (2230, 3125, 45, ("17",)),
            (220, 3125, 85, ("קובץ", "התקנות", "42")),
        ), 1):
            for word, content in enumerate(words, 1):
                left = x + (len(words) - word) * (width + 20)
                rows.append(f"5\t1\t{block}\t1\t1\t{word}\t{left}\t{y}\t{width}\t30\t90\t{content}")
        image = Image.new("L", (600, 800), 255)
        ImageDraw.Draw(image).rectangle((50, 150, 375, 185), fill=0)
        pdf = make_pdf([PdfPage(width=600, height=800, rasters=[(0, 0, 600, 800, image)])])
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder / "heb.traineddata").write_bytes(b"invented OCR model")
            fixture = folder / "order.tsv"
            fixture.write_text("\n".join(rows), encoding="utf-8")
            with patch.dict(os.environ, {"FAKE_TESSDATA": tmp, "FAKE_TSV": str(fixture)}):
                os.environ.pop("TESSDATA_PREFIX", None)
                options = dict(ocr_model="heb", tesseract=FAKE, reading_order="rules", check_numbers=False,
                               ocr_recover_lines=False, ocr_line_reader=False, ocr_try_turns=False,
                               ocr_tick_boxes=False, ocr_digit_boxes=False)
                before = heocr.extract(pdf, ocr_official_order=False, **options)
                after = heocr.extract(pdf, ocr_official_order=True, **options)
                default = heocr.extract(pdf, **options)
        self.assertNotIn("ocr_official_folio_order", before.pages[0].flags)
        self.assertEqual(default.text, after.text)
        self.assertNotIn("official_order", default.options["ocr"])
        self.assertIs(before.options["ocr"]["official_order"], False)
        self.assertIn("ocr_official_folio_order", after.pages[0].flags)
        self.assertEqual([block.text for block in after.blocks],
                         ["מבוא לדוגמה", "קובץ התקנות 42", "17"])
        self.assertCountEqual([block.bbox for block in before.blocks], [block.bbox for block in after.blocks])
        self.assertEqual(heocr.validate(after.to_dict()), [])

    def test_detached_folio_follows_imprint_and_colophon_on_either_side(self):
        prior = paragraph(40, 410, 90, text="דף קודם")
        right = paragraph(310, 510, 100, 115)
        left = paragraph(30, 240, 105, 120)
        colophon = paragraph(150, 410, 765, text="הודפס במיוחד")
        for folio_left, imprint_left in ((540, 50), (48, 310)):
            with self.subTest(folio_left=folio_left):
                folio = paragraph(folio_left, folio_left + 12, 740, text="17")
                imprint = paragraph(imprint_left, imprint_left + 150, 741,
                                    text="קובץ התקנות 42, יום דמיוני")
                blocks = [prior, right, left, folio, imprint, colophon]
                self.assertTrue(order_official_folio(blocks, 1, 600, 800))
                self.assertEqual(blocks, [prior, right, left, imprint, colophon, folio])
                self.assertIs(blocks[-1], folio)
                self.assertFalse(order_official_folio(blocks, 1, 600, 800))

    def test_ambiguous_folios_and_unrelated_numbers_remain_in_place(self):
        imprint = paragraph(230, 370, 740, text="ספר החוקים 42, יום דמיוני")
        folio = paragraph(540, 552, 740, text="17")
        other = paragraph(48, 60, 740, text="18")
        ordinary = paragraph(50, 200, 740, text="מספר משלוח 42")
        adjacent = paragraph(400, 536, 740, text="ספר החוקים 42")
        higher = paragraph(50, 200, 650, text="ספר החוקים 42")
        for blocks in ([folio, other, imprint], [folio, ordinary],
                       [folio, adjacent], [folio, higher]):
            with self.subTest(blocks=[block.text for block in blocks]):
                original = blocks[:]
                self.assertFalse(order_official_folio(blocks, 0, 600, 800))
                self.assertEqual(blocks, original)

    def test_table_blocks_and_number_rows_read_as_prose_keep_their_order(self):
        imprint = paragraph(50, 200, 740, text="ספר החוקים 42, יום דמיוני")
        folio = paragraph(540, 552, 740, text="17")
        table = Block("table", page=1, bbox=[30, 120, 415, 180], source="ocr")
        plain_rows = [paragraph(32 + i, 410 - i, 120 + 15 * i, text=f"כמות {i} 12 34") for i in range(3)]
        for body in ([table], plain_rows):
            blocks = [*body, folio, imprint]
            self.assertFalse(order_official_folio(blocks, 0, 600, 800))
            self.assertEqual(blocks, [*body, folio, imprint])


class ParagraphOrderTest(unittest.TestCase):
    def test_reconnects_a_column_and_keeps_every_line_and_owner(self):
        first = paragraph(310, 510, 100, 115)
        side = paragraph(30, 240, 105, 120)
        continuation = paragraph(320, 510, 130, 145)
        next_side = paragraph(35, 240, 135)
        blocks = [first, side, continuation, next_side]
        ordered = order_across_disjoint_gaps(blocks)
        expected = [(index, line) for index in (0, 2, 1, 3) for line in blocks[index].lines]
        self.assertEqual(ordered, expected)
        for (_, actual), (_, line) in zip(ordered, expected):
            self.assertIs(actual, line)

    def test_a_spanning_header_prevents_the_move(self):
        first = paragraph(310, 510, 100)
        heading = paragraph(30, 540, 115)
        continuation = paragraph(320, 510, 125)
        self.assertIsNone(order_across_disjoint_gaps([first, heading, continuation]))

    def test_skips_ambiguous_neighbors(self):
        first = paragraph(310, 510, 100)
        side = paragraph(30, 240, 105)
        close = paragraph(320, 510, 125)
        ambiguous = paragraph(320, 508, 127)
        self.assertIsNone(order_across_disjoint_gaps([first, side, close, ambiguous]))

    def test_does_not_pull_a_line_across_an_overlapping_track(self):
        first = paragraph(310, 510, 100)
        side = paragraph(30, 318, 105)
        continuation = paragraph(320, 510, 125)
        self.assertIsNone(order_across_disjoint_gaps([first, side, continuation]))


    def test_keeps_attached_clause_numbers_with_their_lines(self):
        blocks = [paragraph(300, 490, 100), paragraph(30, 240, 105), paragraph(305, 490, 124)]
        self.assertIsNotNone(order_across_disjoint_gaps(blocks))
        original = blocks[:]
        records = _OcrLineRecords(attached={1})
        self.assertFalse(_order_ocr_gaps(blocks, 0, 1, None, 1, records))
        self.assertEqual(blocks, original)


class ScannedParagraphOrderTest(unittest.TestCase):
    def test_scan_pdf_reorders_and_keeps_box_and_pass_provenance(self):
        from tests.test_scan_behind_layer import garbage, rows as hidden_rows

        rows = ["level\tpage_num\tblock_num\tpar_num\tline_num\tword_num\tleft\ttop\twidth\theight\tconf\ttext"]
        # The last engine paragraph contains one line in each track.
        paragraphs = (
            ((1300, 400, "מבוא קצר", 90), (1300, 465, "הדלת נסגרת", 90)),
            ((180, 420, "שלט מקומי", 88), (180, 483, "נקודת מפגש", 88)),
            ((180, 525, "עלייה במדרגות", 96), (1320, 530, "והשביל פנוי", 67)),
        )
        for block, lines in enumerate(paragraphs, 1):
            for row, (x, y, text, confidence) in enumerate(lines, 1):
                for word, content in enumerate(text.split(), 1):
                    left = x + 360 * (2 - word)
                    rows.append(f"5\t1\t{block}\t1\t{row}\t{word}\t{left}\t{y}\t300\t35\t{confidence}\t{content}")
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder / "heb.traineddata").write_bytes(b"invented OCR model")
            fixture = folder / "order.tsv"
            fixture.write_text("\n".join(rows), encoding="utf-8")
            image = Image.new("L", (595, 842), 255)
            draw = ImageDraw.Draw(image)
            draw.rectangle((35, 65, 150, 81), fill=0)
            pdf = make_pdf([PdfPage(rasters=[(0, 0, 595, 842, image)])])
            png = BytesIO()
            image.save(png, format="PNG")
            with patch.dict(os.environ, {"FAKE_TESSDATA": tmp, "FAKE_TSV": str(fixture)}):
                os.environ.pop("TESSDATA_PREFIX", None)
                options = {"ocr_model": "heb", "tesseract": FAKE, "check_numbers": False}
                doc = heocr.extract(pdf, **options)
                raster = heocr.extract(png.getvalue(), **options)
                layered = make_pdf([PdfPage(lines=hidden_rows(garbage()), invisible=True, rasters=[(0, 0, 595, 842, image)])])
                with patch("heocr.ocr.inkgaps.split_boxes") as split:
                    scan = heocr.extract(layered, ocr_ink_gap_split=True, **options)
                split.assert_not_called()
        self.assertEqual(scan.pages[0].page_class, "T4")
        self.assertEqual([b.text for b in scan.blocks], [b.text for b in raster.blocks])
        self.assertNotIn("reading_order_ocr_disjoint_gaps_unverified", scan.pages[0].flags)
        self.assertEqual([b.text for b in doc.blocks], [
            "מבוא קצר\nהדלת נסגרת", "והשביל פנוי", "שלט מקומי\nנקודת מפגש", "עלייה במדרגות",
        ])
        self.assertIn("reading_order_ocr_disjoint_gaps_unverified", doc.pages[0].flags)
        self.assertEqual([b.ocr["words"] for b in doc.blocks], [4, 2, 4, 2])
        self.assertEqual([b.ocr["mean_confidence"] for b in doc.blocks], [90, 67, 88, 96])
        self.assertEqual([b.text for b in raster.blocks],
                         ["\n".join(line[2] for line in group) for group in paragraphs])
        self.assertNotIn("reading_order_ocr_disjoint_gaps_unverified", raster.pages[0].flags)
        self.assertEqual(heocr.validate(doc.to_dict()), [])
        self.assertEqual(heocr.validate(raster.to_dict()), [])
