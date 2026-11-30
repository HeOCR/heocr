"""Unruled tables on OCR pages (heocr.pdf.ocrrows): cells given back in rows. Values invented."""

import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import heocr
from heocr.ocr.tesseract import OcrLine, OcrWord
from heocr.pdf.ocrrows import table_rows

SCALE = 300 / 72  # pixels per point at 300 dpi
H = 40  # a line's height in pixels


def line(words: list[tuple[str, float, float]], top: float, block: str) -> OcrLine:
    """One OCR line of (text, left, right) words, Tesseract's order kept."""
    ws = [OcrWord(text, [x0, top, x1, top + H], 90.0) for text, x0, x1 in words]
    return OcrLine(" ".join(w.text for w in ws), [min(w.bbox[0] for w in ws), top, max(w.bbox[2] for w in ws), top + H],
                   [90.0] * len(ws), (block, "1"), ws)


# Three columns, read by Tesseract as three blocks, one after the other (right to left, the RTL order).
ROWS = [("17", "02.05.2021", "4,310"), ("23", "11.08.2021", "980"), ("31", "29.12.2021", "12,045"), ("42", "06.03.2022", "57")]
X = {0: (2000, 2080), 1: (1500, 1760), 2: (1000, 1150)}  # right column first


def column_major() -> list[OcrLine]:
    out = []
    for col in range(3):
        for r, row in enumerate(ROWS):
            out.append(line([(row[col], *X[col])], 300 + 80 * r, str(col + 1)))
    return out


class OcrRowsTest(unittest.TestCase):
    def test_columns_read_one_after_another_come_back_in_rows(self) -> None:
        lines = column_major()
        tables = table_rows(lines, SCALE, rtl=True)
        self.assertEqual(len(tables), 1)
        table = tables[0]
        texts = [[" ".join(p.text for p in cell) for cell in row] for row in table.rows]
        self.assertEqual(texts, [list(row) for row in ROWS])
        self.assertEqual(len(table.lines), len(lines))
        self.assertEqual(table.duplicates, 0)

    def test_left_to_right_document_reads_columns_left_first(self) -> None:
        table = table_rows(column_major(), SCALE, rtl=False)[0]
        self.assertEqual([" ".join(p.text for p in cell) for cell in table.rows[0]], list(reversed(ROWS[0])))

    def test_a_number_given_twice_is_dropped_once(self) -> None:
        # A number split over two blocks is read again whole, and both pieces then carry it and its box.
        lines = column_major()
        lines += [line([(row[1], *X[1])], 300 + 80 * r, "9") for r, row in enumerate(ROWS)]
        table = table_rows(lines, SCALE, rtl=True)[0]
        self.assertEqual([[" ".join(p.text for p in cell) for cell in row] for row in table.rows], [list(row) for row in ROWS])
        self.assertEqual(table.duplicates, len(ROWS))
        self.assertEqual(len(table.lines), len(lines))

    def test_a_table_read_row_by_row_keeps_tesseracts_order(self) -> None:
        # Each row is one Tesseract line, its cells a wide gap apart: Tesseract read the rows in order already.
        lines = [line([(row[0], *X[0]), (row[1], *X[1]), (row[2], *X[2])], 300 + 80 * r, "1") for r, row in enumerate(ROWS)]
        self.assertEqual(table_rows(lines, SCALE, rtl=True), [])

    def test_a_number_split_over_two_blocks_keeps_its_whole_reading(self) -> None:
        # One piece keeps its part of the date ("02.05."), inside the box of the whole reading the other got.
        lines = column_major()
        lines = [line([(row[1][:6], 1500, 1640)], 300 + 80 * r, "0") for r, row in enumerate(ROWS)] + lines
        table = table_rows(lines, SCALE, rtl=True)[0]
        self.assertEqual([[" ".join(p.text for p in cell) for cell in row] for row in table.rows], [list(row) for row in ROWS])
        self.assertEqual(table.duplicates, len(ROWS))

    def test_leftover_marks_inside_a_number_are_dropped(self) -> None:
        lines = column_major()
        lines = [line([("1.", 1640, 1750)], 300 + 80 * r, "0") for r in range(len(ROWS))] + lines
        table = table_rows(lines, SCALE, rtl=True)[0]
        self.assertEqual([[" ".join(p.text for p in cell) for cell in row] for row in table.rows], [list(row) for row in ROWS])

    def test_overlapping_short_labels_are_not_discarded_as_numeric_marks(self) -> None:
        lines = column_major()
        lines += [line([("אב", 1640, 1750)], 300 + 80 * r, "9") for r in range(len(ROWS))]
        # The overlap leaves two distinct pieces in one band, so reconstruction must
        # decline the ambiguous table and preserve the original OCR lines.
        self.assertEqual(table_rows(lines, SCALE, rtl=True), [])

    def test_prose_in_two_columns_is_not_a_table(self) -> None:
        words_right = [("אחת", 2100, 2160), ("שתיים", 1990, 2080), ("שלוש", 1890, 1970), ("ארבע", 1790, 1870), ("חמש", 1700, 1770)]
        words_left = [("שש", 1300, 1350), ("שבע", 1200, 1280), ("שמונה", 1090, 1180), ("תשע", 1000, 1070), ("עשר", 900, 980)]
        lines = [line(words_right, 300 + 80 * r, "1") for r in range(5)] + [line(words_left, 300 + 80 * r, "2") for r in range(5)]
        self.assertEqual(table_rows(lines, SCALE, rtl=True), [])

    def test_two_rows_are_not_a_table(self) -> None:
        lines = [ln for ln in column_major() if ln.bbox[1] < 300 + 80 * 2]
        self.assertEqual(table_rows(lines, SCALE, rtl=True), [])

    def test_a_row_with_two_pieces_in_one_column_leaves_the_page_as_read(self) -> None:
        lines = column_major()
        # A second piece in the middle column's band of one row, longer than leftover marks and not part
        # of that row's date: the columns are not stable.
        lines.append(line([("QX-418", 1640, 1700)], 300 + 80 * 1, "4"))
        self.assertEqual(table_rows(lines, SCALE, rtl=True), [])

    def test_a_long_aligned_cell_does_not_end_the_table(self) -> None:
        words = [(text, 2000 + i*16, 2012 + i*16) for i, text in enumerate("ערך ארוך בתוך תא אחד".split())]
        extra = [line(words, 620, "1"), line([("12.08.2022", *X[1])], 620, "2"),
                 line([("100", *X[2])], 620, "3")]
        table, = table_rows(column_major() + extra, SCALE, rtl=True)
        self.assertEqual(len(table.rows), 5)
        self.assertEqual(len(table.lines), 15)

    def test_a_neighbor_continuing_a_lane_prevents_a_partial_claim(self) -> None:
        extra = line([("תפריט המשך", *X[0])], 620, "1")
        self.assertEqual(table_rows(column_major() + [extra], SCALE, rtl=True), [])

    def test_a_large_gutter_between_independent_lists_is_not_a_table(self) -> None:
        coords = [(300, 360), (420, 480), (1150, 1210), (1270, 1330)]
        lines = [
            line([(str(r + 10 * c), x0, x1)], 300 + 80 * r, str(c))
            for c, (x0, x1) in enumerate(coords)
            for r in range(4)
        ]
        self.assertEqual(table_rows(lines, SCALE, rtl=True), [])

    def budget(self):
        coords = [(300, 360), (420, 480), (1150, 1210), (1270, 1390)]
        rows = [[str(r), str(10 + r), str(20 + r), "סעיף"] for r in range(4)]
        lines = [line([(row[c], *bounds)], 300 + 80 * r, str(c))
                 for c, bounds in enumerate(coords) for r, row in enumerate(rows)]
        return lines, rows

    def test_amount_columns_can_be_set_apart_from_a_label_column(self) -> None:
        lines, rows = self.budget()
        table, = table_rows(lines, SCALE, rtl=True)
        self.assertEqual([[cell[0].text for cell in row] for row in table.rows], [r[::-1] for r in rows])

    def test_a_wrapped_label_does_not_discard_complete_budget_rows(self) -> None:
        lines, rows = self.budget()
        # The label's next baseline stays available to the body reader.
        wrap = line([("המשך", 1310, 1390)], 610, "3")
        table, = table_rows([*lines, wrap], SCALE, rtl=True)
        self.assertEqual(len(table.rows), len(rows))
        self.assertCountEqual([id(ln) for ln in table.lines], [id(ln) for ln in lines])

    def test_a_line_crossing_the_table_edge_keeps_the_page_as_read(self) -> None:
        lines = column_major()
        # A long caption line under the table whose first words sit in the table's last row band.
        lines.append(line([("סהכ", 2000, 2080), ("לתשלום", 1500, 1600), ("בשקלים", 1380, 1490), ("כולל", 1290, 1370), ("מעמ", 1200, 1280)], 300 + 80 * 3, "5"))
        tables = table_rows(lines, SCALE, rtl=True)
        for table in tables:
            taken = {id(w) for row in table.rows for cell in row for p in cell for w in p.words}
            for ln in table.lines:
                self.assertTrue(all(id(w) in taken for w in ln.words))



class OcrRowsReaderTest(unittest.TestCase):
    """A scanned page through the reader, with the fake Tesseract reading the table column by column."""

    FAKE = [sys.executable, str(Path(__file__).parent / "synth" / "fake_tesseract.py")]

    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        tessdata = Path(tmp.name) / "tessdata"
        tessdata.mkdir()
        (tessdata / "heb.traineddata").write_bytes(b"fake heb model")
        rows = ["level\tpage_num\tblock_num\tpar_num\tline_num\tword_num\tleft\ttop\twidth\theight\tconf\ttext"]
        # A title line, then the table's three columns as three blocks, one after the other.
        for n, (word, x0, x1) in enumerate([("סיכום", 1900, 2080), ("תשלומים", 1600, 1860), ("לשנה", 1400, 1560)], start=1):
            rows.append(f"5\t1\t1\t1\t1\t{n}\t{x0}\t300\t{x1 - x0}\t{H}\t92.0\t{word}")
        for col in range(3):
            x0, x1 = X[col]
            for r, row in enumerate(ROWS):
                rows.append(f"5\t1\t{col + 2}\t1\t{r + 1}\t1\t{x0}\t{500 + 80 * r}\t{x1 - x0}\t{H}\t90.0\t{row[col]}")
        self.tsv = Path(tmp.name) / "columns.tsv"
        self.tsv.write_text("\n".join(rows) + "\n", encoding="utf-8")
        patcher = mock.patch.dict(os.environ, {"FAKE_TESSDATA": str(tessdata), "FAKE_TSV": str(self.tsv)})
        patcher.start()
        self.addCleanup(patcher.stop)
        os.environ.pop("TESSDATA_PREFIX", None)

    def extract(self):
        from tests.synth.pdf import PdfPage, make_pdf

        pdf = make_pdf([PdfPage(images=[(0, 0, 595, 842)], image_gray=0xFF)])
        return heocr.extract(pdf, tesseract=self.FAKE, ocr_model="heb", check_numbers=False)

    def test_the_table_comes_back_in_rows_after_the_title(self) -> None:
        doc = self.extract()
        self.assertEqual([b.kind for b in doc.blocks], ["text", "table"])
        self.assertEqual(doc.blocks[0].text, "סיכום תשלומים לשנה")
        table = doc.blocks[1]
        self.assertEqual([[c.text for c in row] for row in table.cells], [list(row) for row in ROWS])
        self.assertIn("unruled_table", table.flags)
        self.assertEqual((table.source, table.direction), ("ocr", "rtl"))
        self.assertIn("unruled_tables", doc.pages[0].flags)
        self.assertEqual(doc.text, "סיכום תשלומים לשנה\n" + "\n".join(" | ".join(row) for row in ROWS) + "\n")
        self.assertEqual(heocr.validate(doc.to_dict()), [])

    def test_table_claim_leaves_outside_ink_eligible_for_recovery(self) -> None:
        from PIL import Image, ImageDraw

        from heocr.ocr.tesseract import OcrResult
        from tests.synth.pdf import PdfPage, make_pdf

        with self.tsv.open("a", encoding="utf-8") as tsv:
            tsv.write("5\t1\t9\t1\t1\t1\t1400\t940\t200\t40\t90.0\tסוף\n")
        raster = Image.new("L", (595, 842), 255)
        draw = ImageDraw.Draw(raster)
        draw.rectangle((365, 124, 375, 135), fill=0)
        draw.rectangle((35, 109, 55, 119), fill=0)
        pdf = make_pdf([PdfPage(rasters=[(0, 0, 595, 842, raster)])])

        def recover(engine, gray, body, scale, outside_share, **options):
            self.assertEqual(len(body.lines), 2)
            self.assertEqual(gray.getpixel((1540, 540)), 255)
            self.assertEqual(gray.crop((0, 300, 500, 720)).getextrema()[0], 0)
            outside = line([("שורה שהושלמה", 153, 240)], 440, "7")
            inside = line([("הכפלה", 1500, 1600)], 550, "8")
            return OcrResult([body.lines[0], outside, inside, body.lines[1]])

        with mock.patch("heocr.pdf.reader.recover_pixel_lines", side_effect=recover) as patched:
            doc = heocr.extract(pdf, tesseract=self.FAKE, ocr_model="heb", check_numbers=False)
        self.assertEqual(doc.pages[0].coverage["ocr_pixel_lines_recovered"], 1)
        self.assertIn("שורה שהושלמה", doc.text)
        self.assertNotIn("הכפלה", doc.text)
        table, = (b for b in doc.blocks if b.kind == "table")
        self.assertEqual([[c.text for c in row] for row in table.cells], [list(r) for r in ROWS])
        patched.assert_called_once()

    def test_detached_clause_numbers_rejoin_only_unique_lines_in_a_margin_track(self) -> None:
        header = self.tsv.read_text(encoding="utf-8").splitlines()[0]
        items = [
            (1, 1, 554, 230, 8, 6, "19"), (2, 1, 555, 330, 8, 6, "21"),
            (3, 1, 579, 460, 8, 6, "8"),
            (4, 1, 300, 205, 219, 10, "מבוא להוראות התחנה"),
            (4, 2, 300, 228, 219, 10, "הציוד יישאר בתוך הארגז"),
            (5, 1, 300, 328, 220, 10, "הדלת תיסגר בשעות הערב"),
            (6, 1, 300, 458, 233, 10, "הארגז יוצב ליד העמוד"),
        ]
        for ambiguous in (False, True):
            with self.subTest(ambiguous=ambiguous):
                rows = [header]
                extra = [(7, 1, 299, 328, 221, 10, "שורה נוספת חופפת לחלוטין")] if ambiguous else []
                for b, l, x, y, w, h, content in items + extra:
                    dims = "\t".join(str(round(v * SCALE)) for v in (x, y, w, h))
                    rows.append(f"5\t1\t{b}\t1\t{l}\t1\t{dims}\t90.0\t{content}")
                self.tsv.write_text("\n".join(rows) + "\n", encoding="utf-8")
                doc = self.extract()
                flagged = [b for b in doc.blocks if "reading_order_ocr_margin_numbers_unverified" in b.flags]
                if ambiguous:
                    self.assertEqual(flagged, [])
                    self.assertEqual([b.text for b in doc.blocks[:3]], ["19", "21", "8"])
                else:
                    self.assertEqual([b.text for b in flagged], [
                        "מבוא להוראות התחנה\n19\nהציוד יישאר בתוך הארגז", "21\nהדלת תיסגר בשעות הערב",
                    ])
                    self.assertEqual(doc.blocks[0].text, "8")
                self.assertEqual(heocr.validate(doc.to_dict()), [])

    def test_a_full_width_rule_keeps_upper_columns_ahead_of_the_lower_section(self) -> None:
        from PIL import Image, ImageDraw
        from tests.synth.pdf import PdfPage, make_pdf

        rows = [self.tsv.read_text(encoding="utf-8").splitlines()[0]]
        paragraphs = [
            (330, 140, "טור ימני"), (330, 485, "מודעה ימנית"),
            (55, 145, "טור שמאלי"), (55, 485, "מודעה שמאלית"),
        ]
        for b, (x, y, text) in enumerate(paragraphs, 1):
            for l in range(1, 4):
                for n, word in enumerate((text + " מתוך מסמך מודפס לדוגמה").split(), 1):
                    dims = "\t".join(str(round(v * 300 / 72)) for v in (x + 210 - 35 * n, y + 18 * l, 28, 10))
                    rows.append(f"5\t1\t{b}\t1\t{l}\t{n}\t{dims}\t90.0\t{word}")
        self.tsv.write_text("\n".join(rows) + "\n", encoding="utf-8")

        for right_edge, expected in ((560, (0, 2, 1, 3)), (280, (0, 1, 2, 3))):
            with self.subTest(right_edge=right_edge):
                raster = Image.new("L", (595, 842), 255)
                ImageDraw.Draw(raster).line((35, 390, right_edge, 390), fill=0, width=3)
                pdf = make_pdf([PdfPage(rasters=[(0, 0, 595, 842, raster)])])
                doc = heocr.extract(pdf, tesseract=self.FAKE, ocr_model="heb", check_numbers=False)
                self.assertEqual([b.lines[0].text for b in doc.blocks],
                                 [paragraphs[i][2] + " מתוך מסמך מודפס לדוגמה" for i in expected])
                self.assertEqual("reading_order_ocr_bands_unverified" in doc.pages[0].flags, right_edge == 560)
                self.assertEqual(heocr.validate(doc.to_dict()), [])

    def test_switched_off_the_page_keeps_tesseracts_order(self) -> None:
        with mock.patch("heocr.pdf.reader.OCR_TABLE_ROWS", False):
            doc = self.extract()
        self.assertNotIn("table", [b.kind for b in doc.blocks])
        self.assertNotIn("unruled_tables", doc.pages[0].flags)
        # Column by column: every cell of the first column comes before any of the second.
        self.assertLess(doc.text.index(ROWS[-1][0]), doc.text.index(ROWS[0][1]))

    def test_a_late_paragraph_in_the_same_column_is_put_above_the_following_text(self) -> None:
        self.write_paragraphs([
            (1500, 590, "שורת פתיחה"), (1500, 700, "המשך הטקסט"), (1510, 430, "כותרת מקומית"),
            (300, 390, "טור נוסף"), (300, 460, "המשך הטור"),
        ])
        doc = self.extract()
        self.assertEqual([b.text for b in doc.blocks], ["כותרת מקומית", "שורת פתיחה", "המשך הטקסט", "טור נוסף", "המשך הטור"])
        self.assertIn("reading_order_ocr_adjusted_unverified", doc.pages[0].flags)
        self.assertEqual(heocr.validate(doc.to_dict()), [])

    def test_overlapping_paragraph_boxes_keep_engine_order(self) -> None:
        self.write_paragraphs([(1500, 590, "קטע ראשון"), (1510, 580, "קטע חופף")])
        doc = self.extract()
        self.assertEqual([b.text for b in doc.blocks], ["קטע ראשון", "קטע חופף"])
        self.assertNotIn("reading_order_ocr_adjusted_unverified", doc.pages[0].flags)

    def test_repeated_scan_header_keeps_its_fragment_and_ocr_provenance(self) -> None:
        from tests.synth.pdf import PdfPage, make_pdf

        rows = [self.tsv.read_text(encoding="utf-8").splitlines()[0]]
        # Engine emits a body line first, then the left fragment of the header, then its anchor.
        for n, (x, y, width, text) in enumerate([
            (1600, 550, 620, "הוראות שימוש"), (910, 146, 130, "שנתי"),
            (1048, 144, 415, "עלון התחנה"), (1770, 145, 120, "עמוד"),
        ], 1):
            rows.append(f"5\t1\t{n}\t1\t1\t1\t{x}\t{y}\t{width}\t{H}\t90.0\t{text}")
        self.tsv.write_text("\n".join(rows) + "\n", encoding="utf-8")
        pdf = make_pdf([PdfPage(images=[(0, 0, 595, 842)], image_gray=0xFF) for _ in range(3)])
        doc = heocr.extract(pdf, tesseract=self.FAKE, ocr_model="heb", check_numbers=False)
        for page in range(3):
            blocks = [b for b in doc.blocks if b.page == page]
            self.assertEqual([(b.text, b.role) for b in blocks], [
                ("עלון התחנה", "header"), ("שנתי", "header"), ("הוראות שימוש", "body"), ("עמוד", "body"),
            ])
            self.assertTrue(all(b.ocr and b.ocr["mean_confidence"] == 90.0 for b in blocks))
        self.assertEqual(heocr.validate(doc.to_dict()), [])
        short = heocr.extract(pdf, tesseract=self.FAKE, ocr_model="heb", check_numbers=False, max_pages=2)
        self.assertTrue(all(b.role == "body" for b in short.blocks))

    def write_paragraphs(self, paragraphs) -> None:
        rows = [self.tsv.read_text(encoding="utf-8").splitlines()[0]]
        for n, (x, y, text) in enumerate(paragraphs, 1):
            rows.append(f"5\t1\t{n}\t1\t1\t1\t{x}\t{y}\t700\t{H}\t90.0\t{text}")
        self.tsv.write_text("\n".join(rows) + "\n", encoding="utf-8")


if __name__ == "__main__":
    unittest.main()
