"""Ruled tables on photos: cells found as patches of paper that lines close off (heocr.ocr.ruledcells). Drawn tables, invented text."""

import math
import unittest

from PIL import Image, ImageDraw

from heocr.ocr import ruledcells
from heocr.ocr.pieces import Piece
from tests import test_photo_pieces as photo

COLUMNS = (150, 420, 700, 1050)
ROWS = (200, 280, 420, 500, 640)


def flat(x, y):
    return x, y


def aslant(x, y):
    """A sheet seen from one side: it leans, and its far side is smaller."""
    near = 0.75 + 0.25 * y / 900
    return 600 + (x - 600) * near + 0.06 * y, 80 + 0.9 * y + 0.12 * (x - 600) * near


def words(pen, left, right):
    """Text as short bars: longer ones would be ruling lines."""
    count = max(1, round(math.dist(left, right) / 34))
    at = [(left[0] + (right[0] - left[0]) * k / count, left[1] + (right[1] - left[1]) * k / count) for k in range(count + 1)]
    for a, b in zip(at, at[1:]):
        pen.line([a, (a[0] + 0.65 * (b[0] - a[0]), a[1] + 0.65 * (b[1] - a[1]))], fill=40, width=8)


def drawn(at=flat, gaps=(), merged=(), rows=ROWS, columns=COLUMNS, size=(1300, 1000)):
    """A ruled table and a piece for each line of its cells: cells in the second and fourth row have three lines, the others one.
    ``gaps``: ``(row, column)`` of cells whose lower line is broken; ``merged``: cells with no line to the next one on their right."""
    image = Image.new("L", size, 235)
    pen = ImageDraw.Draw(image)

    def line(a, b):
        steps = [at(a[0] + (b[0] - a[0]) * k / 20, a[1] + (b[1] - a[1]) * k / 20) for k in range(21)]
        pen.line(steps, fill=90, width=3)

    for r, y in enumerate(rows):
        for c, (x0, x1) in enumerate(zip(columns, columns[1:])):
            if (r - 1, c) in gaps:
                line((x0, y), (x0 + 60, y))
                line((x0 + 100, y), (x1, y))
            else:
                line((x0, y), (x1, y))
    for c, x in enumerate(columns):
        for r, (y0, y1) in enumerate(zip(rows, rows[1:])):
            if (r, c - 1) not in merged:
                line((x, y0), (x, y1))
    pieces, names = [], []
    for r, (y0, y1) in enumerate(zip(rows, rows[1:])):
        lines = 3 if y1 - y0 > 100 else 1
        for c, (x0, x1) in enumerate(zip(columns, columns[1:])):
            if (r, c - 1) in merged:
                continue
            for k in range(lines):
                y = y0 + (y1 - y0) * (k + 1) / (lines + 1)
                left, right = at(x0 + 40, y), at(x1 - 30, y)
                words(pen, left, right)
                pieces.append(Piece(((left[0] + right[0]) / 2, (left[1] + right[1]) / 2), math.dist(left, right), 24, math.atan2(right[1] - left[1], right[0] - left[0])))
                names.append((r, c, k))
    return image, pieces, names


class RuledCellsTest(unittest.TestCase):
    def check(self, cells, pieces, names):
        (grid,) = cells.grids
        for piece, (row, column, _) in zip(pieces, names):
            self.assertEqual(cells.place(grid, piece), (row, column))
        return grid

    def test_every_cell_has_its_row_and_column_also_on_a_sheet_seen_from_one_side(self):
        for at in (flat, aslant):
            with self.subTest(at=at.__name__):
                image, pieces, names = drawn(at)
                grid = self.check(ruledcells.find(image, pieces), pieces, names)
                self.assertEqual((grid.rows, grid.columns, len(grid.places)), (4, 3, 12))

    def test_a_cell_over_two_columns(self):
        image, pieces, names = drawn(aslant, merged=[(0, 0)])
        grid = self.check(ruledcells.find(image, pieces), pieces, names)
        self.assertEqual((grid.rows, grid.columns, len(grid.places)), (4, 3, 11))

    def test_text_in_a_cell_that_a_broken_line_leaves_open(self):
        # The gap joins two cells into one patch, which is no cell: both texts take their places from the cells around them.
        image, pieces, names = drawn(gaps=[(3, 1)])
        self.check(ruledcells.find(image, pieces), pieces, names)

    def test_text_outside_stays_outside(self):
        image, pieces, names = drawn()
        cells = ruledcells.find(image, pieces)
        for x, y in ((600, 130), (600, 720), (80, 350), (1200, 350)):
            self.assertIsNone(cells.place(cells.grids[0], Piece((x, y), 90, 24, 0.0)))

    def test_lines_broken_all_over_make_no_table(self):
        image, pieces, _ = drawn(gaps=[(r, c) for r in range(3) for c in (0, 1, 2)])
        self.assertIsNone(ruledcells.find(image, pieces))

    def test_some_columns_of_a_wider_table_are_no_table(self):
        # Two columns are closed off, and the same rows go on beside them: read alone, the two would tear the rows apart.
        image, pieces, _ = drawn(columns=COLUMNS[:3])
        more = [Piece((x, piece.centre[1]), 130, 24, 0.0) for x in (800, 960, 1120) for piece in pieces if piece.centre[0] < 420]
        pen = ImageDraw.Draw(image)
        for piece in more:
            words(pen, (piece.centre[0] - 65, piece.centre[1]), (piece.centre[0] + 65, piece.centre[1]))
        self.assertIsNotNone(ruledcells.find(image, pieces))
        self.assertIsNotNone(ruledcells.find(image, pieces + more[:8]))  # a note beside a table
        self.assertIsNone(ruledcells.find(image, pieces + more))

    def test_a_page_without_a_table(self):
        image = Image.new("L", (1300, 1000), 235)
        pen = ImageDraw.Draw(image)
        pieces = [Piece((600, 100 + 60 * k), 900, 24, 0.0) for k in range(12)]
        for piece in pieces:
            words(pen, (150, piece.centre[1]), (1050, piece.centre[1]))
        self.assertIsNone(ruledcells.find(image, pieces))
        pen.rectangle((100, 60, 1100, 800), outline=90, width=3)  # a frame around the text
        self.assertIsNone(ruledcells.find(image, pieces))

    def test_a_piece_joined_over_a_line_is_cut_there(self):
        image, pieces, _ = drawn(aslant)
        cells = ruledcells.find(image, pieces)
        one, other = pieces[0], pieces[1]
        ends = [(p.centre[0] + s * p.width / 2 * math.cos(p.angle), p.centre[1] + s * p.width / 2 * math.sin(p.angle)) for p, s in ((one, -1), (other, 1))]
        joined = Piece(((ends[0][0] + ends[1][0]) / 2, (ends[0][1] + ends[1][1]) / 2), math.dist(*ends), 24, one.angle)
        cut = ruledcells.cut_at_lines(cells, [joined, *pieces[2:]])
        self.assertEqual(len(cut), len(pieces))
        self.assertEqual([cells.place(cells.grids[0], piece) for piece in cut[:2]], [(0, 0), (0, 1)])
        self.assertEqual(cut[2:], pieces[2:])


class RuledPhotoTest(photo.ReaderTest):
    """A whole photo of such a table, with a detector and a reader that are made up."""

    def test_the_lines_of_a_cell_stay_together(self):
        image, pieces, names = drawn(aslant)
        texts = [f"תא{'אבגד'[r]}{'אבגד'[c]} מלל{'אבג'[k]}" for r, c, k in names]
        doc = self.extract(pieces, photo.Reader(texts), image=photo.shadow(image))
        (table,) = [block for block in doc.blocks if block.kind == "table"]
        self.assertIn("ruled_table", table.flags)
        self.assertNotIn("unruled_tables", doc.pages[0].flags)
        want = [["\n".join(text for text, (r, c, _) in zip(texts, names) if (r, c) == (row, column)) for column in (2, 1, 0)] for row in range(4)]
        self.assertEqual([[cell.text for cell in row] for row in table.cells], want)


# The inherited tests run in their own module.
for _name in [name for name in dir(photo.ReaderTest) if name.startswith("test_")]:
    setattr(RuledPhotoTest, _name, None)


if __name__ == "__main__":
    unittest.main()
