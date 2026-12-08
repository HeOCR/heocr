"""A printed grid can structure the kept OCR text without a new recognition."""

from unittest import TestCase
from unittest.mock import patch

from PIL import Image

from heocr.contract import Block, Document, Line
from heocr.pdf.perspective import RectifiedGrid
from heocr.pdf.table_regions import FLAG, reuse_page_text
from heocr.pdf.tables import Table
from heocr.render import to_text


def _grid():
    rows = [[{"box": [x, y, x + 30, y + 20], "rowspan": 1, "colspan": 1,
              "placeholder": False, "col": col} for col, x in enumerate((10, 40))] for y in (20, 40)]
    return RectifiedGrid(None, Table([10, 20, 70, 60], rows), (), (1, 0, 0, 0, 1, 0, 0, 0), 1)


def _row(top, left, right, *, accepted=None):
    return Line(accepted or f"{right} {left}", [20, top, 57, top + 5],
                _table_words=((right, [50, top, 57, top + 5]), (left, [20, top, 28, top + 5])))


class TableRegionsTest(TestCase):
    def setUp(self):
        self.lines = [Line("כותרת", [20, 4, 57, 10]),
                      _row(25, "12", "א|ב"), _row(45, "7", "ג"),
                      Line("הערה", [20, 65, 57, 72])]
        self.block = Block("text", "\n".join(line.text for line in self.lines), source="ocr", page=0,
                           lines=self.lines, bbox=[20, 4, 57, 72])
        self.blocks = [self.block]

    def run_proposal(self):
        with patch("heocr.pdf.table_regions._propose", return_value=[_grid()]):
            reuse_page_text(self.blocks, Image.new("L", (100, 100)), 1, photo=True, rtl=True)

    def test_reuses_each_token_once_and_leaves_outside_lines_in_order(self):
        self.run_proposal()
        header, table, footer = self.blocks
        self.assertIs(header.lines[0], self.lines[0])
        self.assertIs(footer.lines[0], self.lines[-1])
        self.assertIn(FLAG, table.flags)
        self.assertEqual([[c.text for c in row] for row in table.cells], [["א|ב", "12"], ["ג", "7"]])
        doc = Document(sha256="0" * 64, size=1, format="png", format_evidence="test")
        doc.blocks = self.blocks
        self.assertEqual(to_text(doc, table_delimiters=False), "כותרת\nא|ב 12\nג 7\nהערה\n")
        self.assertIn("א|ב | 12", to_text(doc))

    def test_cross_cell_word_repair_preserves_original_reading(self):
        self.lines[1] = _row(25, "12", "א|ב", accepted="א|ב 17")
        self.block.text = "\n".join(line.text for line in self.lines)
        self.run_proposal()
        self.assertEqual(self.blocks, [self.block])

    def test_overlapping_existing_table_keeps_its_cells(self):
        table = Block("table", bbox=[10, 20, 70, 60])
        self.blocks.append(table)
        self.run_proposal()
        self.assertEqual(self.blocks, [self.block, table])

    def test_a_single_cell_carries_the_accepted_line_over_ocr_words(self):
        self.lines[1] = Line("תוקן", [18, 25, 29, 30],
                             _table_words=(("מקורי", [18, 25, 29, 30]),))
        self.block.text = "\n".join(line.text for line in self.lines)
        self.run_proposal()
        self.assertEqual(self.blocks[1].cells[0][1].text, "תוקן")
