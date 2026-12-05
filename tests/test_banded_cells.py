"""Tables on photos whose rows stand apart by white space only (heocr.ocr.bandedcells). Boxes made up, invented text."""

import unittest
from types import SimpleNamespace

from heocr.ocr import bandedcells
from heocr.ocr.pieces import Piece
from tests import test_photo_pieces as photo

COLUMNS = ((820, 1050), (480, 760), (150, 400))  # from the right
ROWS = [(1, 1, 1), (3, 2, 1), (2, 4, 1), (1, 3, 2), (4, 2, 1)]  # how many lines each cell has
HEIGHT, LINE, BETWEEN = 30, 40, 80  # of a line; from one line of a cell to the next; from a row's last line to the next row


def line(text, x0, y0, x1, y1=None):
    words = text.split()
    step = (x1 - x0) / len(words)
    boxes = [SimpleNamespace(text=word, bbox=[x1 - (k + 0.8) * step, y0, x1 - k * step, y0 + HEIGHT]) for k, word in enumerate(words)]
    return [x0, y0, x1, y1 or y0 + HEIGHT, SimpleNamespace(text=text, words=boxes)]


def table(rows=ROWS, columns=COLUMNS, lean=0.0, between=BETWEEN, top=200, name=lambda r, c, k: f"תא{r}{c} מלל{'אבגדהוזחטיכל'[k]}"):
    """Boxes of a table, and for each its row, column (from the right) and line."""
    boxes, y = [], top
    for r, row in enumerate(rows):
        for c, count in enumerate(row):
            for k in range(count):
                at = y + k * LINE
                boxes.append(line(name(r, c, k), columns[c][0] - lean * at, at, columns[c][1] - lean * at))
        y += (max(row) - 1) * LINE + between
    return boxes


def cells(found):
    return [["\n".join(box[4].text for box in cell) for cell in row[::-1]] for row in found.rows]


class BandedCellsTest(unittest.TestCase):
    WANT = [["\n".join(f"תא{r}{c} מלל{'אבגד'[k]}" for k in range(count)) for c, count in enumerate(row)] for r, row in enumerate(ROWS)]

    def test_the_lines_of_a_cell_stay_together_also_when_the_columns_lean(self):
        for lean in (0.0, 0.08, -0.08):
            with self.subTest(lean=lean):
                (found,) = bandedcells.find(table(lean=lean), 0.0)
                self.assertEqual(cells(found), self.WANT)

    def test_a_piece_joined_over_two_columns_is_cut_between_its_words(self):
        boxes = table()
        one, other = boxes[3], boxes[6]  # the first lines of two cells side by side
        joined = [other[0], one[1], one[2], one[3], SimpleNamespace(text=f"{one[4].text} {other[4].text}", words=one[4].words + other[4].words)]
        (found,) = bandedcells.find([box for box in boxes if box is not one and box is not other] + [joined], 0.0)
        self.assertEqual([len(cell) for row in found.rows for cell in row[::-1]], [count for row in ROWS for count in row])
        parts = [box for box in found.boxes if box[4] is joined[4]]
        self.assertEqual(sorted(" ".join(word.text for word in part[5]) for part in parts), sorted([one[4].text, other[4].text]))

    def test_rows_of_one_line_are_not_put_together(self):
        self.assertEqual(bandedcells.find(table([(1, 1, 1)] * 9, between=50), 0.0), [])
        # Groups of rows with more white between the groups: a text and its amounts on each line.
        amounts = table([(3, 3, 3)] * 4, name=lambda r, c, k: f"{r}{c}{k},500" if c else f"סעיף {'אבג'[k]}")
        self.assertEqual(bandedcells.find(amounts, 0.0), [])

    def test_a_cell_can_be_a_list_of_numbers(self):
        boxes = table([(1, 1, 1), (3, 2, 1), (2, 4, 1), (1, 3, 1), (4, 2, 1)], name=lambda r, c, k: f"{k}{c},1{k}" if c == 1 else f".{r}4" if c == 2 else f"תיאור {'אבגד'[k]}")
        (found,) = bandedcells.find(boxes, 0.0)
        self.assertEqual(len(found.rows), len(ROWS))

    def test_columns_of_running_text_are_no_table(self):
        # Paragraphs begin at one height in both columns by chance, and others do not.
        boxes = []
        for x0, x1, starts in ((620, 1100, (6, 9, 14, 20, 26)), (80, 560, (3, 9, 12, 20, 23))):
            y = 100
            for k in range(30):
                y += LINE + (30 if k in starts else 0)
                boxes.append(line("מלל רץ של שורה שלמה", x0, y, x1))
        self.assertEqual(bandedcells.find(boxes, 0.0), [])

    def test_a_numbered_list_is_no_table(self):
        boxes = table([(1, 3), (1, 2), (1, 4), (1, 1), (1, 3)], columns=((1000, 1050), (200, 900)))
        self.assertEqual(bandedcells.find(boxes, 0.0), [])

    def test_a_foot_far_below_is_no_row(self):
        boxes = table([(3, 2, 0), (2, 4, 0)]) + table([(2, 1, 0)], top=1400)
        self.assertEqual(bandedcells.find(boxes, 0.0), [])


class BandedPhotoTest(photo.ReaderTest):
    """A whole photo of such a table, with a detector and a reader that are made up."""

    def test_the_lines_of_a_cell_stay_together(self):
        boxes = table()
        found = [Piece(((b[0] + b[2]) / 2, (b[1] + b[3]) / 2), b[2] - b[0], b[3] - b[1], 0.0) for b in boxes]
        doc = self.extract(found, photo.Reader([box[4].text for box in boxes]))
        (block,) = [block for block in doc.blocks if block.kind == "table"]
        self.assertIn("unruled_table", block.flags)
        self.assertIn("unruled_tables", doc.pages[0].flags)
        self.assertEqual([[cell.text for cell in row] for row in block.cells], BandedCellsTest.WANT)


# The inherited tests run in their own module.
for _name in [name for name in dir(photo.ReaderTest) if name.startswith("test_")]:
    setattr(BandedPhotoTest, _name, None)


if __name__ == "__main__":
    unittest.main()
