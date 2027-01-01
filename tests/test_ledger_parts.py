"""Invented ruled ledger fragments and their near misses."""

import unittest

from heocr.contract import Block, Cell
from heocr.pdf.ledger_parts import join_account_parts


def strip(y, *values):
    return Block("table", page=0, source="text_layer", direction="rtl", flags=["ruled_table"],
                 bbox=[0, y, len(values) * 80, y + 12], cells=[[
                     Cell(text, bbox=[80 * (i - 1), y, 80 * i, y + 12])
                     for i, text in zip(range(len(values), 0, -1), values)
                 ]])


def example():
    return [
        strip(0, "991001 ציוד", "ח 1,000.25", "0.00"),
        strip(20, "991003 נסיעות", "ח 12.50", "ח 1.05"),
        strip(40, "991006 ספרים", "ח 4.00", "ח 7.25"),
        strip(55, "ח 1,016.75", "ח 8.30"),
        Block("text", text='סה"כ פריטים', bbox=[170, 56, 230, 65]),
    ]


class LedgerParts(unittest.TestCase):
    def test_keep_cells_and_detached_total(self):
        blocks = example()
        tables = blocks[:-1]
        cells = [c for b in tables for row in b.cells for c in row]
        before = [c.to_dict() for c in cells]
        total, label = blocks[-2:]
        join_account_parts(blocks, 0, tables)
        self.assertEqual(blocks, [blocks[0], total, label])
        self.assertEqual(tables, blocks[:-1])
        self.assertEqual(blocks[0].bbox, [0, 0, 240, 52])
        self.assertIn("table_account_rows_joined", blocks[0].flags)
        after = [c for b in tables for row in b.cells for c in row]
        self.assertEqual([c.to_dict() for c in after], before)
        self.assertEqual(list(map(id, after)), list(map(id, cells)))

    def test_reject_ambiguous_boundaries(self):
        for bad in ("debit", "cent", "missing", "restart", "shift", "span", "note", "gap",
                    "heading", "repaired", "ocr", "zero", "label", "region"):
            with self.subTest(bad=bad):
                b = example()
                row = b[1].cells[0]
                if bad == "debit":
                    row[1].text = "ז 12.50"
                elif bad == "cent":
                    b[3].cells[0][1].text = "ח 8.31"
                elif bad == "missing":
                    b[0].cells[0][2].text = ""
                elif bad == "restart":
                    row[0].text = "991000 נסיעות"
                elif bad == "shift":
                    row[1].bbox[0] += 4
                elif bad == "span":
                    row[0].colspan = 2
                elif bad == "note":
                    b.insert(1, Block("text", text="הערת ביניים"))
                elif bad == "gap":
                    b[0] = strip(-40, "991001 ציוד", "ח 1,000.25", "0.00")
                elif bad == "heading":
                    row[0].text = "סוג הוצאה"
                elif bad == "repaired":
                    b[1].repairs.append({"rule": "example"})
                elif bad == "ocr":
                    b[1].source = "ocr"
                elif bad == "zero":
                    row[1].text = row[2].text = "0.00"
                    b[3].cells[0][0].text = "ח 1,004.25"
                    b[3].cells[0][1].text = "ח 7.25"
                elif bad == "label":
                    b[-1].text = "מחיר"
                before = [v.to_dict(i) for i, v in enumerate(b)]
                join_account_parts(b, int(bad == "region"), [v for v in b if v.cells])
                self.assertEqual([v.to_dict(i) for i, v in enumerate(b)], before)

    def test_two_groups_keep_their_totals(self):
        left = example()
        right = example()
        for b in right:
            for box in [b.bbox] + [c.bbox for row in b.cells or [] for c in row]:
                box[1] += 72
                box[3] += 72
        blocks = left + right
        tables = [b for b in blocks if b.cells]
        join_account_parts(blocks, 0, tables)
        self.assertEqual([len(b.cells) for b in tables], [3, 1, 3, 1])
        self.assertEqual(blocks, [left[0], *left[-2:], right[0], *right[-2:]])
