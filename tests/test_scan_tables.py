"""The optional scan-table detector (heocr.pdf.scantables): its pinned model, and the grid it makes of OCR words.

All text is invented."""

import unittest
import unittest.mock

from PIL import Image, ImageDraw

from heocr.ocr.tesseract import OcrLine, OcrWord
from heocr.pdf import scantables
from heocr.pdf.tables import Rule, Table

H = 20  # word height in pixels


def line(*words, y):
    """One OCR line of (text, left, right) words at top ``y``."""
    ws = [OcrWord(text, [left, y, right, y + H], 95.0) for text, left, right in words]
    return OcrLine(" ".join(w.text for w in ws), [min(w.bbox[0] for w in ws), y, max(w.bbox[2] for w in ws), y + H], words=ws)


def three_columns():
    """A question / answer / note table, right to left, its frame open: a header and three rows, the second with a
    question over two lines. The columns are at x 700-960, 380-660 and 60-340."""
    return [
        line(("שאלה", 850, 950), y=100), line(("תשובה", 500, 600), y=100), line(("הערה", 150, 240), y=100),
        line(("מתי", 900, 950), ("נפגשים?", 790, 880), y=170), line(("ביום", 560, 640), ("שני", 500, 550), y=170),
        line(("אולי", 880, 950), ("נשנה", 800, 860), ("את", 760, 790), y=240),
        line(("השעה?", 870, 950), y=265),
        line(("לא", 610, 640), y=240), line(("סופי", 270, 330), y=240),
        line(("איפה?", 870, 950), y=330), line(("בגינה", 560, 640), y=330),
    ]


class BuildTest(unittest.TestCase):
    def test_columns_from_gaps_and_rows_from_bands(self):
        table = scantables.build(three_columns(), [50, 80, 970, 370], 1.0, rtl=True)
        self.assertIsNotNone(table)
        texts = [[" ".join(p.text for p in cell) for cell in row] for row in table.rows]
        self.assertEqual(texts, [["שאלה", "תשובה", "הערה"], ["מתי נפגשים?", "ביום שני", ""],
                                 ["אולי נשנה את השעה?", "לא", "סופי"], ["איפה?", "בגינה", ""]])
        self.assertFalse(table.horizontal_rules)
        # Right to left: the first cell is the rightmost column, and each cell has its place.
        self.assertGreater(table.cell_boxes[0][0][0], table.cell_boxes[0][1][2] - 1)
        self.assertEqual(len(table.cell_boxes), 4)

    def test_rows_from_rules_and_from_text_where_a_rule_is_missing(self):
        lines = three_columns()
        # Rules under the header and under the second row; the rule under the first row is broken off.
        rules = [Rule(pos, 50, 970) for pos in (150, 310)]
        table = scantables.build(lines, [50, 80, 970, 370], 1.0, rtl=True, rulings=(rules, []))
        texts = [[" ".join(p.text for p in cell) for cell in row] for row in table.rows]
        self.assertTrue(table.horizontal_rules)
        self.assertEqual(texts, [["שאלה", "תשובה", "הערה"], ["מתי נפגשים?", "ביום שני", ""],
                                 ["אולי נשנה את השעה?", "לא", "סופי"], ["איפה?", "בגינה", ""]])

    def test_a_long_answer_narrows_the_gap_but_keeps_it(self):
        lines = three_columns()
        # Twenty more rows; one answer reaches most of the way across the gap to the questions.
        for i in range(20):
            y = 400 + 40 * i
            lines += [line(("שאלה", 850, 950), y=y), line(("תשובה", 500, 600 if i else 720), y=y)]
        table = scantables.build(lines, [50, 80, 970, 1220], 1.0, rtl=True)
        self.assertEqual(len(table.rows[0]), 3)

    def test_lines_mostly_outside_the_box_stay_text(self):
        lines = three_columns() + [line(("הערת", 100, 170), ("שוליים", 200, 300), ("ארוכה", 400, 900), y=360)]
        table = scantables.build(lines, [50, 80, 970, 345], 1.0, rtl=True)
        self.assertNotIn(lines[-1], table.lines)

    def test_a_row_just_outside_the_box_has_a_place_of_its_own(self):
        # The page's running text is large, so words well outside the table's box are taken as the table's too: here its
        # header stands wholly above the box and its last row wholly below it. Upside-down places made the page unsavable.
        large = [OcrWord("כותרת", [100 + 90 * i, y, 170 + 90 * i, y + 2 * H], 95.0) for y in (900, 1000) for i in range(9)]
        page = [OcrLine(w.text, w.bbox, words=[w]) for w in large]
        rows = [line(("שם", 850, 950), ("כמות", 500, 600), y=y) for y in (100, 140, 200, 264)]
        for rtl in (True, False):
            table = scantables.build(rows + page, [50, 130, 970, 250], 1.0, rtl=rtl)
            self.assertEqual(len(table.rows), 4)
            for cells, places in zip(table.rows, table.cell_boxes):
                for cell, (left, top, right, bottom) in zip(cells, places):
                    self.assertLess(left, right)
                    self.assertLess(top, bottom)
                    self.assertTrue(all(top <= (p.bbox[1] + p.bbox[3]) / 2 <= bottom for p in cell))

    def test_a_split_body_has_no_row_upside_down(self):
        self.assertEqual(scantables._row_place(100, 128, 120, [50, 130, 970, 250]), (100, 128))  # above the box
        self.assertEqual(scantables._row_place(264, 264, 284, [50, 130, 970, 250]), (264, 284))  # below it
        self.assertEqual(scantables._row_place(100, 180, 150, [50, 130, 970, 250]), (130, 180))  # partly in it: as before

    def test_no_table_from_text_in_two_columns(self):
        words = ("מילה", "של", "טקסט", "רץ", "בטור")
        prose = []
        for i in range(12):
            y = 100 + 40 * i
            for x1 in (960, 470):  # two columns of 440 pixels, each line filling its column
                prose.append(line(*[(words[k], x1 - 88 * (k + 1) + 8, x1 - 88 * k) for k in range(5)], y=y))
        self.assertIsNone(scantables.build(prose, [20, 80, 970, 600], 1.0, rtl=True))

    def test_no_table_from_a_single_column(self):
        prose = [line(("שורה", 600, 700), ("של", 520, 580), ("טקסט", 400, 500), y=100 + 30 * i) for i in range(6)]
        self.assertIsNone(scantables.build(prose, [380, 80, 720, 300], 1.0, rtl=True))


def tall_body(figures=True):
    """A header over a body of eight lines with no rule between them: names, two columns of
    figures close together under one name, a remark."""
    lines = [line(("פריט", 850, 950), y=100), line(("כמויות", 540, 640), y=100), line(("הערה", 150, 240), y=100)]
    for i in range(8):
        y = 170 + 26 * i
        middle = [(str(210 + i), 590, 640), (str(35 + i), 540, 578)] if figures else [("מילים", 560, 640), ("רבות", 420, 480)]
        lines += [line((f"דבר{'אבגדהוזח'[i]}", 850, 950), y=y), line(*middle, y=y), line(("בסדר", 150, 240), y=y)]
    return lines


class TallBodyTest(unittest.TestCase):
    BOX = [50, 80, 970, 400]
    RULES = [Rule(pos, 50, 970) for pos in (90, 150, 390)]

    def found(self, lines, rtl=True):
        image = Image.new("L", (1000, 500), 255)
        with unittest.mock.patch("heocr.pdf.ocrtables.image_rulings", return_value=(self.RULES, [])):
            (table,), _ = scantables.find(image, lines, 1.0, rtl, [], [], [(0.9, list(self.BOX))])
        return table

    def test_the_lines_of_a_body_with_no_rules_become_rows(self):
        table = self.found(tall_body())
        texts = [[" ".join(p.text for p in cell) for cell in row] for row in table.rows]
        self.assertEqual(texts[0], ["פריט", "כמויות", "הערה"])
        self.assertEqual(texts[1], ["דברא", "210", "35", "בסדר"])
        self.assertEqual(len(texts), 9)
        self.assertEqual(table.spans, {(0, 1): 2})
        for row, places in zip(table.rows, table.cell_boxes):
            self.assertEqual(len(row), len(places))
            for cell, (left, top, right, bottom) in zip(row, places):
                for word in (w for piece in cell for w in piece.words):
                    self.assertTrue(left <= (word.bbox[0] + word.bbox[2]) / 2 <= right and top <= (word.bbox[1] + word.bbox[3]) / 2 <= bottom)

    def test_paragraphs_side_by_side_stay_one_row(self):
        table = self.found(tall_body(figures=False))
        self.assertEqual(len(table.rows), 2)
        self.assertFalse(table.spans)

    def grid(self, *rows):
        cells = [[{"box": [x, top, x + 100, bottom], "placeholder": False} for x in (50, 150, 250)] for top, bottom in rows]
        return Table([50, rows[0][0], 350, rows[-1][1]], cells)

    def test_a_grid_that_shows_no_rows_gives_way_to_the_box_around_it(self):
        image = Image.new("L", (1000, 1000), 255)
        draw = ImageDraw.Draw(image)
        for i in range(10):
            for x in (60, 160, 260):
                draw.rectangle((x, 120 + 20 * i, x + 40, 130 + 20 * i), fill=0)
        boxes = [(0.9, [40, 40, 370, 900])]
        header, body, ruled = self.grid((60, 100)), self.grid((60, 100), (100, 340)), self.grid(*((110 + 20 * i, 130 + 20 * i) for i in range(10)))
        self.assertEqual(scantables.without_rows([header], boxes, image, 1.0), [header])
        self.assertEqual(scantables.without_rows([body], boxes, image, 1.0), [body])
        self.assertEqual(scantables.without_rows([ruled], boxes, image, 1.0), [])
        self.assertEqual(scantables.without_rows([header, body], [(0.9, [500, 40, 900, 900])], image, 1.0), [])


class GeometryTest(unittest.TestCase):
    def test_partial_grid_inside_a_wider_box(self):
        box = [(0.9, [100, 100, 900, 800])]
        self.assertTrue(scantables.part_of([350, 120, 650, 780], box, 1.0))
        self.assertFalse(scantables.part_of([110, 110, 890, 790], box, 1.0))  # the whole table: a ruled grid
        self.assertFalse(scantables.part_of([350, 700, 650, 950], box, 1.0))  # mostly outside

    def test_short_field_does_not_disappear_inside_a_large_proposal(self):
        # Boxes in pixels, grids in points. A form field and a tall grid share one
        # proposal. Discard it before either grid can be removed from the OCR mask.
        broad = (0.96, [0, 0, 800, 1000])
        other = (0.55, [900, 0, 1600, 1000])
        fields = [[40, 300, 100, 320], [150, 20, 250, 490]]
        kept = scantables.compatible_boxes([broad, other], fields, 2.0)
        self.assertEqual(kept, [other])
        self.assertFalse(any(scantables.part_of(grid, kept, 2.0) for grid in fields))

    def test_closed_header_does_not_hide_the_wider_scan_table(self):
        from heocr.pdf.ocrtables import tables_in
        from tests.synth.scan_table_header import header_scan

        for columns in (2, 3):
            with self.subTest(columns=columns):
                image, lines = header_scan(columns)
                scale = 300 / 72
                grids = [g.bbox for g in tables_in(image, scale)]
                self.assertEqual(len(grids), 1)
                proposal = (.33, [129, 278, 1104, 1457])
                boxes = scantables.compatible_boxes([proposal], grids, scale)
                self.assertFalse(scantables.part_of(grids[0], boxes, scale))
                result = scantables.find(image, lines, scale, True, [], grids, boxes)
                self.assertIsNotNone(result)
                tables, scores = result
                self.assertEqual(scores, [.33])
                self.assertEqual(len(tables[0].rows), 16)
                self.assertEqual([p.text for row in tables[0].rows for cell in row for p in cell],
                                 [line.text for line in lines])

    def test_short_wide_grid_cannot_unmask_another_inner_grid(self):
        proposal = (.91, [0, 0, 1000, 1000])
        grids = [[40, 10, 960, 100], [200, 200, 800, 980]]
        self.assertEqual(scantables.compatible_boxes([proposal], grids, 1), [])

    def test_numbered_hebrew_prose_above_a_wide_grid_is_not_a_second_table(self):
        from unittest.mock import patch

        # Numbered sentences form two aligned bands. A tall detection would
        # group the paragraph even after the short, closed grid is masked.
        prose = [line((str(i + 1), 880, 910), ("בגינה", 700, 800), ("צומחים", 560, 680),
                      ("פרחים", 420, 540), ("חדשים", 280, 400), y=90 + i * 60) for i in range(8)]
        proposal = (.82, [60, 50, 960, 990])
        ruled = [[55, 350, 465, 425]]  # points at two pixels per point
        self.assertFalse(scantables.part_of(ruled[0], [proposal], 2))
        with patch("heocr.pdf.ocrtables.image_rulings", return_value=([], [])):
            self.assertIsNotNone(scantables.find(None, prose, 2, True, [], [], [proposal]))
            boxes = scantables.compatible_boxes([proposal], ruled, 2)
            self.assertIsNone(scantables.find(None, prose, 2, True, [], ruled, boxes))

    def test_wide_grid_guards_only_a_tall_enclosing_detection(self):
        proposal = (.82, [60, 50, 960, 990])
        for grid in ([100, 120, 930, 900], [100, 930, 930, 1100], [110, 450, 110, 550]):
            with self.subTest(grid=grid):
                self.assertEqual(scantables.compatible_boxes([proposal], [grid], 1), [proposal])

    def test_open_frame_keeps_inner_columns_and_unrelated_boxes(self):
        boxes = [(0.7, [0, 0, 1000, 1000])]
        inner = [250, 200, 750, 800]  # exactly the vertical rule threshold
        kept = scantables.compatible_boxes(boxes, [inner, [960, 100, 1120, 140]], 1.0)
        self.assertEqual(kept, boxes)
        self.assertTrue(scantables.part_of(inner, kept, 1.0))
        self.assertEqual(scantables.compatible_boxes(boxes, [], 1.0), boxes)

    def test_turned_box(self):
        self.assertEqual(scantables.turned_box([10, 20, 30, 40], (100, 100), 0.0), [10, 20, 30, 40])
        # A quarter turn anticlockwise about the centre takes the top left corner to the bottom left.
        x0, y0, x1, y1 = scantables.turned_box([0, 0, 20, 10], (100, 100), 90.0)
        self.assertAlmostEqual(x0, 0, places=6)
        self.assertAlmostEqual(y1, 100, places=6)
        self.assertAlmostEqual(x1, 10, places=6)
        self.assertAlmostEqual(y0, 80, places=6)


class ModelTest(unittest.TestCase):
    def test_bundled_model_matches_its_pin(self):
        self.assertTrue(scantables.available())

    def test_blank_page_has_no_table(self):
        if not scantables.available():
            self.skipTest("model file missing")
        self.assertEqual(scantables.detect(Image.new("L", (1240, 1754), 255)), [])


    def test_sign_measures_only_tables_near_a_page_edge(self):
        from heocr.pdf.ocrrows import TableRows

        page = Image.new("L", (1240, 1754), 255)
        foot, middle, plain = (TableRows([[[]]]) for _ in range(3))
        foot.cell_boxes = [[[100, 1300, 600, 1400], [600, 1300, 1140, 1400]], [[100, 1400, 600, 1700], [600, 1400, 1140, 1700]]]
        middle.cell_boxes = [[[100, 700, 1140, 900]]]
        foot.detector_box = middle.detector_box = [100, 600, 1140, 1700]
        plain.cell_boxes = foot.cell_boxes  # not found by the detector
        scantables.sign(page, [foot, middle, plain])
        self.assertIsNotNone(foot.link_signature)
        self.assertIsNone(middle.link_signature)
        self.assertIsNone(plain.link_signature)


class LinkHeadTest(unittest.TestCase):
    """The detector's link head (heocr.pdf.scanlinks) on two invented table parts."""

    def parts(self):
        from types import SimpleNamespace as NS

        from PIL import ImageDraw

        from heocr.contract import Block, Cell
        from heocr.pdf import scanlinks

        image = Image.new("L", (1240, 1754), 255)
        draw = ImageDraw.Draw(image)
        for y in range(1300, 1700, 50):
            draw.line([(100, y), (1140, y)], fill=0, width=2)
            draw.rectangle([150, y + 15, 400, y + 30], fill=0)
        page = NS(width=600.0, height=850.0)
        blocks = []
        for first, top in ((1, 630), (5, 20)):
            rows = [[Cell(f"{first + r}.", bbox=[50, top + 20 * r, 300, top + 20 * (r + 1)]),
                     Cell("כן", bbox=[300, top + 20 * r, 550, top + 20 * (r + 1)])] for r in range(4)]
            block = Block("table", page=0, bbox=[50, top, 550, top + 80 + (100 if top < 100 else 120)], cells=rows)
            block._scan_signature = scanlinks.signature(image, [100 / 1240, 1300 / 1754, 1140 / 1240, 1700 / 1754])
            blocks.append(block)
        return page, blocks

    def test_features_and_a_logit_for_a_pair(self):
        if not scantables.available():
            self.skipTest("model file missing")
        from heocr.pdf import scanlinks

        page, (earlier, later) = self.parts()
        pair = scanlinks.describe(page, earlier), scanlinks.describe(page, later)
        self.assertEqual(scanlinks.link_features(*pair).shape, (scanlinks.LINK_DIM,))
        self.assertEqual(len(scanlinks.logits([pair, pair])), 2)
        self.assertEqual(scanlinks._numbers(earlier.cells)[:3], (1, 4, 4))

    def test_no_description_without_ink_or_rows(self):
        from heocr.pdf import scanlinks

        page, (earlier, _) = self.parts()
        earlier._scan_signature = None
        self.assertIsNone(scanlinks.describe(page, earlier))
        page, (earlier, _) = self.parts()
        earlier.cells = earlier.cells[:1]
        self.assertIsNone(scanlinks.describe(page, earlier))


class DefaultTest(unittest.TestCase):
    def test_on_with_ocr_and_part_of_the_ordinary_reading(self):
        import heocr
        from heocr.contract import Document
        from heocr.pdf.reader import _ordinary_reading
        from tests.synth.pdf import PdfPage, TextLine, make_pdf

        doc = heocr.extract(make_pdf([PdfPage(lines=[TextLine("שורה", 300, 700)])]), ocr=False)  # no error without OCR
        self.assertNotIn("scan_tables", (doc.options.get("ocr") or {}))
        doc = Document("0" * 64, 0, "png", "fixture")
        doc._ocr_settings = {"cmd": "tesseract", "lang": "heb", "psm": 3, "model": None, "scan_tables": True}
        self.assertTrue(_ordinary_reading(doc))
        with self.assertRaises(ValueError):
            heocr.extract(make_pdf([PdfPage(lines=[TextLine("שורה", 300, 700)])]), ocr=False, ocr_scan_tables=True)

    def test_the_command_line_turns_it_off(self):
        from heocr import cli

        parser = cli._parser()
        self.assertIsNone(parser.parse_args(["x.pdf"]).ocr_scan_tables)
        self.assertFalse(parser.parse_args(["x.pdf", "--no-ocr-scan-tables"]).ocr_scan_tables)


if __name__ == "__main__":
    unittest.main()
