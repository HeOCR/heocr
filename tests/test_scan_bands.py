"""Reading order on invented double-column scans."""

import unittest
from types import SimpleNamespace

from heocr.pdf import scan_bands


def line(x, end, y, text="בחצר הקטנה צומחים עצי שזיף ותפוח"):
    return SimpleNamespace(text=text, bbox=[x, y, end, y + 16])


def columns(top, count=12):
    return [[line(x, x + 360, top + i * 22) for i in range(count)] for x in (520, 120)]


class ScanBands(unittest.TestCase):
    def test_split_running_title_and_folio(self):
        right, left = columns(80)
        title = [line(540, 630, 30, "מחברת")]
        other = [line(350, 485, 32, "הפרדס")]
        folio = [line(90, 112, 29, "יז")]
        groups = [title, right, folio, other, left]
        self.assertEqual(scan_bands.arrange(groups, 1000), [title, other, folio, right, left])

    def test_subtitle_before_both_columns(self):
        right, left = columns(120)
        title = [line(310, 690, 20, "הגן הפורח")]
        subtitle = [line(400, 600, 64, "פרק חדש")]
        self.assertEqual(scan_bands.arrange([title, right, subtitle, left], 1000),
                         [title, subtitle, right, left])

    def test_complete_both_columns_above_spanning_subheading(self):
        r1, l1 = columns(50, 8)
        r2, l2 = columns(300, 8)
        heading = line(426, 570, 258, "עצי הדר")
        groups = [r1, r2, l1, [heading, *l2]]
        self.assertIsNone(scan_bands.arrange(groups, 1000))
        after = scan_bands.arrange(groups, 1000, split=True)
        self.assertEqual(after, [r1, l1, [heading], r2, l2])
        self.assertCountEqual([id(row) for g in groups for row in g], [id(row) for g in after for row in g])
        self.assertIsNone(scan_bands.arrange(after, 1000, split=True))

    def test_no_break_if_prose_continues_beside_heading(self):
        r1, l1 = columns(50, 8)
        r2, l2 = columns(300, 8)
        l1.append(line(120, 480, 258))
        self.assertIsNone(scan_bands.arrange([r1, r2, l1, [line(426, 570, 258, "המשך")], l2], 1000))

    def test_single_column_and_short_rows_stay_put(self):
        right, left = columns(50, 30)
        head = [line(120, 150, 15, "יב")]
        self.assertIsNone(scan_bands.arrange([right, head], 1000))
        for row in right + left:
            row.text = "עלי שלכת"
        self.assertIsNone(scan_bands.arrange([right, head, left], 1000))

    def test_table_veto_and_block_identity(self):
        right, left = columns(50)
        a, h, b = [SimpleNamespace(kind="text", lines=g) for g in (right, [line(120, 150, 15, "יח")], left)]
        blocks = [a, h, b, SimpleNamespace(kind="table")]
        self.assertFalse(scan_bands.order(blocks, 0, 1000))
        blocks.pop()
        blocks.insert(0, None)
        self.assertTrue(scan_bands.order(blocks, 1, 1000))
        self.assertEqual(list(map(id, blocks)), list(map(id, (None, h, a, b))))

    def test_paragraph_split_keeps_the_original_lines_and_words(self):
        r1, l1 = columns(50, 8)
        r2, l2 = columns(300, 8)
        heading = line(441, 566, 258, "סיום")
        before = [r1, r2, l1, [heading, *l2]]
        for i, group in enumerate(before):
            for row in group:
                row.paragraph = ("page", str(i))
        after = scan_bands.order_lines(sum(before, []), 1000)
        self.assertEqual(list(map(id, after)), list(map(id, r1 + l1 + [heading] + r2 + l2)))
        self.assertNotEqual(heading.paragraph, l2[0].paragraph)
        self.assertEqual(l2[0].paragraph, l2[-1].paragraph)

    def test_staggered_columns_and_mixed_header_are_ambiguous(self):
        right, left = columns(50)
        head = line(330, 670, 10, "מדור ראשון")
        self.assertIsNone(scan_bands.arrange([right, [head, line(520, 650, 29)], left], 1000))
        for row in left:
            row.bbox[1] += 100
            row.bbox[3] += 100
        self.assertIsNone(scan_bands.arrange([right, [head], left], 1000))
