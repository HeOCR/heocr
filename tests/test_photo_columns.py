"""Order complete photo blocks on invented pages."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

from heocr.pdf import photo_columns


def block(x, top, n=8):
    lines = [SimpleNamespace(text="התלמידים בנו גשר קטן מעל הנחל", bbox=[x, y, x + 365, y + 16])
             for y in range(top, top + 22 * n, 22)]
    return SimpleNamespace(kind="text", lines=lines, bbox=[x, top, x + 365, lines[-1].bbox[-1]])


def confirmed(boxes, path):
    return [[[box[-1]] for box in sorted(boxes, key=lambda box: (-box[0], box[1]))]]


class PhotoColumns(unittest.TestCase):
    @patch.object(photo_columns.ordernet, "groups", side_effect=confirmed)
    def test_move_intact_blocks_including_side_grid(self, groups):
        head, foot = block(110, 10, 1), block(520, 510, 1)
        a, b, c = block(520, 60), block(520, 270), block(110, 270)
        grid = SimpleNamespace(kind="table", lines=None, bbox=[110, 60, 470, 250])
        blocks = [None, head, a, grid, b, c, foot]
        self.assertTrue(photo_columns.order(blocks, 1, 1000, "order"))
        self.assertEqual(list(map(id, blocks)), list(map(id, (None, head, a, b, grid, c, foot))))
        self.assertFalse(photo_columns.order(blocks, 1, 1000, "order"))
        groups.assert_called_once()

    @patch.object(photo_columns.ordernet, "groups", return_value=None)
    def test_uncertain_or_opposite_network_order(self, groups):
        a, b, c = block(520, 60), block(520, 270), block(110, 60, 16)
        blocks = [a, c, b]
        self.assertFalse(photo_columns.order(blocks, 0, 1000, "order"))
        groups.return_value = [[[line] for line in c.lines + a.lines + b.lines]]
        self.assertFalse(photo_columns.order(blocks, 0, 1000, "order"))
        self.assertEqual(blocks, [a, c, b])

    @patch.object(photo_columns.ordernet, "groups")
    def test_wide_grid_single_column_and_non_overlapping_runs(self, groups):
        a, b, c = block(520, 60), block(520, 270), block(110, 60)
        grid = SimpleNamespace(kind="table", lines=None, bbox=[110, 234, 885, 262])
        for blocks in ([a, c, grid, b], [a, b, a], [a, block(110, 800), b]):
            self.assertFalse(photo_columns.order(blocks, 0, 1000, "order"))
        groups.assert_not_called()
