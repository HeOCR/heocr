"""Invented decimal cells from a scanned number sheet."""

import unittest

from heocr.contract import Block, Cell, Document
from heocr.ocr import signed_rows
from tests.synth.numeric_scan import signed_sheet


def sheet(mark, reading, peers=("+2.3", "1.2 +"), flags=()):
    image = signed_sheet(mark)
    cells = [Cell(t, bbox=[60 * j, 0, 60 * (j + 1), 25]) for j, t in enumerate((peers[0], reading, peers[1]))]
    cells[1].flags.extend(flags)
    block = Block("table", page=3, cells=[cells])
    doc = Document("", 0, "pdf", "")
    signed_rows.check(doc, block, image, 2)
    return cells, doc.unread


class SignedRowsTest(unittest.TestCase):
    def test_warn_only_on_conflicting_cell_without_guessing_digits(self):
        for mark, reading in (("+", "41.1"), ("+", "-1.1"), ("+", "1.1 --"), ("-", "1.1")):
            with self.subTest(mark=mark, reading=reading):
                cells, unread = sheet(mark, reading)
                self.assertEqual(cells[1].text, reading)
                self.assertEqual([c.flags for c in cells], [[], ["table_cell_sign_unconfirmed"], []])
                self.assertEqual(len(unread), 1)
                self.assertEqual((unread[0].page, unread[0].bbox, unread[0].reason),
                                 (3, cells[1].bbox, "table_cell_sign_unconfirmed"))

    def test_agreement_blank_and_unrelated_ink(self):
        for mark, reading in (("+", "1.1 +"), ("-", "−1.1"), ("-", "+1.1"), ("4", "41.1"), ("", "1.1"),
                              ("", ""), ("+", ""), ("+", "see 1.1"), ("+", "1.1\n2.2")):
            with self.subTest(mark=mark, reading=reading):
                self.assertFalse(sheet(mark, reading)[1])

    def test_needs_signed_neighbours_and_does_not_repeat_warning(self):
        self.assertFalse(sheet("+", "41.1", peers=("+1.2", "3.4"))[1])
        for flag in ("table_cell_sign_unconfirmed", "number_readers_differ", "redaction_box"):
            self.assertFalse(sheet("+", "41.1", flags=[flag])[1])
