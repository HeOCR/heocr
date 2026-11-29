"""Each cell of a ruled PDF table carries its own box (``heocr_document.v1``). Invented text only."""

import copy
import unittest

import heocr
from tests.synth.pdf import PdfPage, TextLine, lines_block, make_pdf

XS = [100.0, 233.0, 366.0, 500.0]  # column lines, left to right
YS = [700.0, 670.0, 640.0, 610.0]  # row lines, top to bottom (PDF coordinates: y up)
HEIGHT = 842.0
ROWS = [["סכום", "תפקיד", "שם"], ["1,250,000.50", "", "ספק א"], ["200 ₪", "עובד", "ספק ב"]]  # left to right


def grid(skip_vertical=(), skip_horizontal=()):
    rules = []
    for i, y in enumerate(YS):
        for c in range(3):
            if (i, c) not in skip_horizontal:
                rules.append((XS[c], y, XS[c + 1], y))
    for j, x in enumerate(XS):
        for r in range(3):
            if (j, r) not in skip_vertical:
                rules.append((x, YS[r], x, YS[r + 1]))
    return rules


def page(rows=ROWS, rules=None, **options):
    lines = lines_block(["פסקה לפני הטבלה"], top=760) + lines_block(["פסקה אחרי הטבלה"], top=560)
    for r, row in enumerate(rows):
        lines += [TextLine(text, XS[c + 1] - 8, YS[r] - 20) for c, text in enumerate(row) if text]
    return PdfPage(lines=lines, rules=grid() if rules is None else rules, **options)


def box(left, row, right=None, rows=1, *, dx=0.0, top=HEIGHT):
    """The box of the cell from column ``left`` to ``right`` (visual, 0 the leftmost), from row ``row``, in the
    page frame: ``top`` is the visible box's top edge and ``dx`` its left edge, in the page's PDF coordinates."""
    right = left if right is None else right
    return [XS[left] - dx, top - YS[row], XS[right + 1] - dx, top - YS[row + rows]]


def read(*pages, **options):
    doc = heocr.extract(make_pdf(list(pages)), ocr=False, **options)
    assert heocr.validate(doc.to_dict()) == []
    return doc


def tables(doc):
    return [b for b in doc.blocks if b.kind == "table"]


class CellBoxTest(unittest.TestCase):
    def assert_box(self, found, expected, delta=0.05):
        self.assertIsNotNone(found)
        for a, b in zip(found, expected):
            self.assertAlmostEqual(a, b, delta=delta, msg=f"{found} != {expected}")

    def assert_plain_grid(self, table, **frame):
        for r, row in enumerate(table.cells):
            for logical, cell in enumerate(row):
                self.assert_box(cell.bbox, box(2 - logical, r, **frame))  # right to left: the first cell is rightmost

    def test_a_table_on_the_second_page_with_an_empty_cell_and_a_grouped_number(self):
        doc = read(PdfPage(lines=lines_block(["עמוד ראשון ובו טקסט בלבד"])), page())
        (table,) = tables(doc)
        self.assertEqual(table.page, 1)
        self.assertEqual([[c.text for c in row] for row in table.cells],
                         [["שם", "תפקיד", "סכום"], ["ספק א", "", "1,250,000.50"], ["ספק ב", "עובד", "200 ₪"]])
        self.assert_plain_grid(table)  # the empty cell has its box too
        record = [b for b in doc.to_dict()["blocks"] if b["kind"] == "table"][0]
        self.assertEqual(record["cells"][1][1], {"text": "", "bbox": [round(v, 2) for v in record["cells"][1][1]["bbox"]]})
        self.assert_box(record["cells"][1][1]["bbox"], box(1, 1))
        self.assert_box(record["bbox"], [XS[0], HEIGHT - YS[0], XS[-1], HEIGHT - YS[-1]])

    def test_merged_cells_have_one_box_and_their_placeholders_none(self):
        # Row 1: the two left columns merged. The rightmost column: rows 1 and 2 merged.
        rules = grid(skip_vertical={(1, 1)}, skip_horizontal={(2, 2)})
        rows = [["סכום", "תפקיד", "שם"], ["הערה רחבה", "", "ספק א"], ["200 ₪", "עובד", ""]]
        (table,) = tables(read(page(rows, rules)))
        down, wide = table.cells[1]
        self.assertEqual((down.rowspan, wide.colspan), (2, 2))
        self.assert_box(down.bbox, box(2, 1, rows=2))
        self.assert_box(wide.bbox, box(0, 1, 1))
        placeholder = table.cells[2][0]
        self.assertIn("merged_above", placeholder.flags)
        self.assertIsNone(placeholder.bbox)
        self.assertNotIn("bbox", placeholder.to_dict())
        self.assert_box(table.cells[2][1].bbox, box(1, 2))

    def test_rows_read_one_by_one_keep_their_own_columns(self):
        # Row 2 has its own column line (an L-shaped merge on the global grid).
        rules = grid(skip_vertical={(1, 1)}, skip_horizontal={(2, 0)})
        (table,) = tables(read(page(rules=rules)))
        self.assertIn("table_rows_independent", table.flags)
        for row in table.cells:
            for cell in row:
                if "merged_above" not in cell.flags:
                    self.assertIsNotNone(cell.bbox)

    def test_double_borders_give_the_upper_and_left_line(self):
        for gap in (3.0, 4.5):
            with self.subTest(gap=gap):
                (table,) = tables(read(page(rules_as="double", rule_gap=gap)))
                for r, row in enumerate(table.cells):
                    for logical, cell in enumerate(row):
                        x0, y0, x1, y1 = box(2 - logical, r)
                        # Of each pair the left line (x - gap/2) and the upper line (y + gap/2 in PDF terms).
                        self.assert_box(cell.bbox, [x0 - gap / 2, y0 - gap / 2, x1 - gap / 2, y1 - gap / 2])

    def test_a_sliver_between_wide_double_borders_is_inside_its_neighbours_box(self):
        gap = 9.0  # further apart than one grid line: each pair of lines bounds a narrow empty strip
        rules = [(XS[0] - gap / 2, y, XS[-1] + gap / 2, y) for y in YS]
        rules += [(x + side, YS[0], x + side, YS[-1]) for x in XS for side in (-gap / 2, gap / 2)]
        (table,) = tables(read(page(rules=rules)))
        texts = [c.text for row in table.cells for c in row if c.text]
        self.assertEqual(len(texts), 8)
        filled = [row for row in table.cells if any(c.text for c in row)]
        self.assertEqual(len(filled), 3)
        for row in filled:
            boxes = [c.bbox for c in row]
            self.assertTrue(all(boxes))
            # No gap and no overlap along the row, from the outer line on the right to the outer line on the left.
            self.assertAlmostEqual(boxes[0][2], XS[-1] + gap / 2, delta=0.05)
            self.assertAlmostEqual(boxes[-1][0], XS[0] - gap / 2, delta=0.05)
            for right, left in zip(boxes, boxes[1:]):
                self.assertAlmostEqual(left[2], right[0], delta=0.05)

    def test_borders_drawn_as_filled_rectangles(self):
        (table,) = tables(read(page(rules_as="rects")))
        for r, row in enumerate(table.cells):
            for logical, cell in enumerate(row):
                self.assert_box(cell.bbox, box(2 - logical, r), delta=0.3)  # the fixture's borders are 0.5 wide

    def test_a_shifted_media_box_and_crop_box(self):
        # The MediaBox starts left of and below zero; the CropBox cuts 40 points off the left and 22 off the top.
        (table,) = tables(read(page(origin=(-612.0, -30.0), crop=(40.0, 60.0, 560.0, 820.0))))
        self.assert_plain_grid(table, dx=40.0, top=820.0)

    def test_inherited_page_boxes_give_the_same_cell_boxes(self):
        shifted = dict(origin=(-612.0, -30.0), crop=(40.0, 60.0, 560.0, 820.0))
        (table,) = tables(read(page(inherit=("MediaBox", "CropBox"), **shifted)))
        self.assert_plain_grid(table, dx=40.0, top=820.0)
        (table,) = tables(read(page(inherit=("MediaBox",))))
        self.assert_plain_grid(table)

    def test_rotated_pages_stored_turned_give_the_displayed_boxes(self):
        for turn in (90, 180, 270):
            with self.subTest(turn=turn):
                doc = read(page(turn=turn))
                (table,) = tables(doc)
                self.assertNotIn("text_sideways_on_screen", doc.pages[0].flags)
                self.assert_plain_grid(table)

    def test_a_page_sideways_on_screen_gives_boxes_in_the_frame_it_is_read_in(self):
        doc = read(page(rotate=90))
        (table,) = tables(doc)
        self.assertIn("text_sideways_on_screen", doc.pages[0].flags)
        self.assert_plain_grid(table)

    def test_a_table_continued_on_the_next_page_has_each_pages_boxes_on_its_block(self):
        def fragment(top, body):
            ys = [top - 30 * i for i in range(len(body) + 2)]
            rules = [(XS[c], y, XS[c + 1], y) for y in ys for c in range(3)]
            rules += [(x, a, x, b) for x in XS for a, b in zip(ys, ys[1:])]
            lines = [TextLine(text, XS[c + 1] - 8, ys[r] - 20)
                     for r, row in enumerate([("כמות", "קטגוריה", "פריט"), *body]) for c, text in enumerate(row)]
            return PdfPage(lines=lines, rules=rules), ys

        first, first_ys = fragment(150, [("2", "אור", "סגול"), ("9", "צל", "ירוק")])
        second, second_ys = fragment(803, [("4", "צל", "צהוב"), ("7", "אור", "אדום")])
        data = make_pdf([first, second])
        plain = heocr.extract(data, ocr=False)
        joined = heocr.extract(data, ocr=False, join_tables=True)
        for doc in (plain, joined):
            blocks = tables(doc)
            self.assertEqual([b.page for b in blocks], [0, 1])
            for block, ys in zip(blocks, (first_ys, second_ys)):
                for r, row in enumerate(block.cells):
                    self.assert_box(row[0].bbox, [XS[2], HEIGHT - ys[r], XS[3], HEIGHT - ys[r + 1]])
        from heocr.table_export import tables as logical

        (view,) = logical(joined)
        self.assertTrue(all(c.bbox is None for row in view.cells for c in row))
        self.assertTrue(all(c.bbox for b in tables(joined) for row in b.cells for c in row))  # the record keeps them

    def test_a_snake_table_keeps_each_box_where_it_is_printed(self):
        xs = [100.0, 200.0, 300.0, 400.0, 500.0]
        rows = [["תעריף", "קוד", "תעריף", "קוד"], ["6.50", "4", "5.00", "1"], ["7.00", "5", "5.50", "2"]]
        rules = [(xs[0], y, xs[-1], y) for y in YS] + [(x, YS[0], x, YS[-1]) for x in xs]
        lines = [TextLine(text, xs[c + 1] - 8, YS[r] - 20) for r, row in enumerate(rows) for c, text in enumerate(row)]
        (table,) = tables(read(PdfPage(lines=lines, rules=rules)))
        self.assertIn("table_desnaked", table.flags)
        self.assertEqual([row[0].text for row in table.cells], ["קוד", "1", "2", "4", "5"])
        # "4" is printed in the second column from the left, in the first body row, though it is read fourth.
        self.assert_box(table.cells[3][0].bbox, [xs[1], HEIGHT - YS[1], xs[2], HEIGHT - YS[2]])

    def test_the_boxes_change_no_text_or_export(self):
        doc = read(page())
        bare = copy.deepcopy(doc)
        for block in tables(bare):
            for row in block.cells:
                for cell in row:
                    cell.bbox = None
        self.assertEqual(doc.text, bare.text)
        self.assertEqual(doc.markdown, bare.markdown)
        self.assertEqual(doc.tables_csv(), bare.tables_csv())
        self.assertEqual(doc.to_xlsx(), bare.to_xlsx())
        self.assertEqual(doc.to_docx(), bare.to_docx())

    def test_records_without_boxes_stay_valid_and_bad_boxes_are_rejected(self):
        record = read(page()).to_dict()
        for block in record["blocks"]:
            for row in block.get("cells", []):
                for cell in row:
                    cell.pop("bbox", None)
        self.assertEqual(heocr.validate(record), [])
        broken = read(page()).to_dict()
        next(b for b in broken["blocks"] if b["kind"] == "table")["cells"][0][0]["bbox"] = [5, 5, 1, 1]
        self.assertTrue(any("cells bbox" in e for e in heocr.validate(broken)))

    def test_tables_that_are_not_ruled_have_no_cell_boxes(self):
        doc = read(page(rules=[]))
        for block in tables(doc):
            self.assertTrue(all(c.bbox is None for row in block.cells for c in row))
        html = heocr.extract("<html><body><table><tr><td>שם</td><td>סכום</td></tr><tr><td>א</td><td>5</td></tr></table></body></html>".encode(), ocr=False)
        for block in tables(html):
            self.assertTrue(all(c.bbox is None for row in block.cells for c in row))
        self.assertTrue(tables(html))


if __name__ == "__main__":
    unittest.main()
