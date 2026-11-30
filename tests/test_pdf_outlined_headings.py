"""Invented text-layer PDFs with filled glyph outlines and nearby graphics."""

import contextlib
import io
import tempfile
import unittest
from pathlib import Path

import heocr
from heocr.cli import main
from tests.synth.pdf import PdfPage, TextLine, make_pdf


BODY = ["Bring a wooden tray to the workshop.", "We meet beside the garden."]

# Simple polygon outlines for a made-up display face. No font or converter is
# needed to test multiple glyphs in one filled object or in separate objects.
LETTERS = {
    "H": [(0, 0), (3, 0), (3, 8), (9, 8), (9, 0), (12, 0), (12, 20), (9, 20),
          (9, 12), (3, 12), (3, 20), (0, 20)],
    "E": [(0, 0), (12, 0), (12, 3), (3, 3), (3, 8), (10, 8), (10, 11), (3, 11),
          (3, 17), (12, 17), (12, 20), (0, 20)],
    "L": [(0, 0), (12, 0), (12, 3), (3, 3), (3, 20), (0, 20)],
    "O": [(0, 4), (4, 0), (8, 0), (12, 4), (12, 16), (8, 20), (4, 20), (0, 16)],
}


def heading_paths(compound):
    paths = []
    for i, char in enumerate("HELLO"):
        ops = [f"{72 + 15 * i + x} {740 + y} {'m' if j == 0 else 'l'}"
               for j, (x, y) in enumerate(LETTERS[char])]
        paths.append(" ".join([*ops, "h"]))
    return [" ".join([*paths, "f"])] if compound else [path + " f" for path in paths]


def fixture(paths=(), *, turn=0, selectable=False):
    lines = [TextLine(text, 72, y, 14, rtl=False) for text, y in zip(BODY, (688, 665))]
    if selectable:
        lines.insert(0, TextLine("HELLO", 72, 740, 20, rtl=False))
    return make_pdf([PdfPage(lines=lines, vector_paths=list(paths), turn=turn)])


class OutlinedHeadingTest(unittest.TestCase):
    def test_compound_and_separate_paths_are_reported_in_the_page_frame(self):
        for compound, turn in ((True, 0), (False, 0), (True, 90)):
            with self.subTest(compound=compound, turn=turn):
                doc = heocr.extract(fixture(heading_paths(compound), turn=turn), ocr=False)
                self.assertEqual(doc.text.splitlines(), BODY)
                page = doc.pages[0]
                self.assertEqual(page.route, "text_layer")
                self.assertEqual(page.coverage["status"], "partial")
                self.assertFalse(page.coverage["selection_safe"])
                self.assertEqual(page.coverage["outlined_headings_unread"], 1)
                self.assertIn("pdf_outlined_heading_unread", page.flags)
                item, = doc.unread
                self.assertEqual((item.scope, item.page, item.reason), ("line", 0, "pdf_outlined_heading_unread"))
                for actual, expected in zip(item.bbox, (72, 82, 144, 102)):
                    self.assertAlmostEqual(actual, expected, places=3)
                self.assertEqual(heocr.validate(doc.to_dict()), [])

    def test_selectable_heading_prevents_a_duplicate_warning(self):
        doc = heocr.extract(fixture(heading_paths(True), selectable=True), ocr=False)
        self.assertEqual(doc.text.splitlines(), ["HELLO", *BODY])
        self.assertTrue(doc.pages[0].coverage["selection_safe"])
        self.assertEqual(doc.unread, [])

    def test_simple_rectangles_above_body_do_not_warn(self):
        rectangles = [f"{72 + 15 * i} 740 12 20 re f" for i in range(5)]
        doc = heocr.extract(fixture(rectangles), ocr=False)
        self.assertTrue(doc.pages[0].coverage["selection_safe"])
        self.assertEqual(doc.unread, [])

    def test_cli_keeps_text_and_reports_the_region_on_stderr(self):
        with tempfile.TemporaryDirectory() as root:
            source = Path(root) / "heading.pdf"
            source.write_bytes(fixture(heading_paths(True)))
            with contextlib.redirect_stdout(io.StringIO()) as out, contextlib.redirect_stderr(io.StringIO()) as err:
                self.assertEqual(main([str(source), "--no-ocr"]), 0)
            self.assertEqual(out.getvalue().splitlines(), BODY)
            self.assertIn("page 1: pdf_outlined_heading_unread", err.getvalue())
