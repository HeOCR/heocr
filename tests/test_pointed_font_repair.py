"""Combining marks belong to the output, but only the base letter was mapped."""

import unittest
from unittest.mock import patch

from heocr import extract
from tests.synth.pdf import PdfPage, TextLine, make_pdf


def learned_map(doc, pdf):
    # Stand in for OCR learning the font's single missing letter.
    doc._font_codes[("Orchard", "ב")] = "\ue011"
    return {"Orchard": {"\ue011": "ב"}}


class PointedFontRepair(unittest.TestCase):
    def check_page(self, page, kind, count):
        page.font_name = "Orchard"
        page.remap = {"ב": "\ue011"}
        with patch("heocr.pdf.reader._learn_font_maps", learned_map):
            doc = extract(make_pdf([page]), ocr=False)
        self.assertIn("בַּ", doc.text)
        block, = (b for b in doc.blocks if b.kind == kind)
        self.assertEqual(block.repairs, [
            {"rule": "font_private_use_by_ocr", "from": "U+E011", "to": "ב", "count": count},
        ])

    def test_paragraph(self):
        self.check_page(PdfPage([TextLine("בַּשדה יש הרבה פרחים צהובים", 500, 720)]), "text", 3)

    def test_table(self):
        xs, ys = [100, 250, 400], [600, 640, 680, 720]
        rules = [(x, ys[0], x, ys[-1]) for x in xs] + [(xs[0], y, xs[-1], y) for y in ys]
        lines = [TextLine(word, x - 10, y - 25) for y in ys[1:] for x, word in zip(xs[1:], ["פרחים", "בַּשדה"])]
        self.check_page(PdfPage(lines, rules=rules), "table", 3)
