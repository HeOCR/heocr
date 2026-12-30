"""Invented single-line sections and look-alikes."""
import unittest

from heocr.contract import Block, Document, Line, Page
from heocr.pdf.centred_titles import mark


def row(text, top, height=10, left=70, right=520):
    line = Line(text, [left, top, right, top + height])
    return Block("text", text, source="text_layer", page=0, lines=[line], bbox=line.bbox)


def article(title="עצים וצמחים", size=16):
    doc = Document("a" * 64, 1, "pdf", "example", pages=[Page(0, 600, 800, "native", "text_layer")])
    doc.blocks = [row(title, 150, size, 360)] + [
        row("בגן החדש אפשר לשתול שתילים מכל העולם.", y) for y in range(174, 255, 15)]
    return doc


class DisplaySection(unittest.TestCase):
    def test_title_keeps_text_and_order(self):
        for left, right in ((360, 520), (220, 380)):
            d = article()
            d.blocks[0].bbox[0], d.blocks[0].bbox[2] = left, right
            text = d.text
            self.assertTrue(mark(d))
            self.assertEqual(d.text, text)
            self.assertEqual(d.blocks[0].kind, "heading")
            self.assertIn("pdf_display_section", d.blocks[0].flags)
            self.assertIn("## עצים וצמחים", d.markdown)

    def test_ordinary_lines_and_labels(self):
        for title in ("שינויי השקיה.", "3 תנאים להזמנה", "טבלה 2 נתוני עצים", "שם המשתתף", "איך משקים עצים?"):
            self.assertFalse(mark(article(title)), title)
        self.assertFalse(mark(article(size=12)))

    def test_same_row_repeated_or_crowded(self):
        for extra in (row("תיבה לצידה", 150, 14, 30, 120),
                      row("עצים וצמחים", 75), row("השורה שלפני", 139)):
            d = article()
            d.blocks.insert(0, extra)
            self.assertFalse(mark(d))
