"""The order network (heocr.ocr.ordernet): cutting lines that run on over a gap between columns, putting pieces in order, and
the switch that leaves the order to the rules."""

import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

import heocr
from heocr.ocr import ordernet
from tests import ORDER_MODEL
from tests.synth.pdf import PdfPage, TextLine, make_pdf
from tests.test_pdf_textcolumns import column, story


def words_line(texts_and_boxes):
    words = [SimpleNamespace(text=t, bbox=list(b), confidence=90.0) for t, b in texts_and_boxes]
    return SimpleNamespace(words=words, bbox=[min(w.bbox[0] for w in words), min(w.bbox[1] for w in words),
                                              max(w.bbox[2] for w in words), max(w.bbox[3] for w in words)], paragraph=("1", "1"))


class OrderNetworkTest(unittest.TestCase):
    def setUp(self):
        self.path = ORDER_MODEL
        if not (self.path and Path(self.path).is_file()):
            self.skipTest("the order network's model file is not in this checkout")
        ordernet.PATH = self.path

    def tearDown(self):
        ordernet.PATH = ""

    def test_a_line_over_a_gutter_is_cut_where_the_white_runs_on(self):
        rows = []
        for k in range(6):  # two columns: the detector joined their lines into one line each
            y, x = 20 * k, 9 * (k % 3)  # word spaces stand at other places from row to row, the gutter at one
            rows.append(words_line([("ימין", (500 - x, y, 560, y + 12)), ("שורה", (430, y, 494 - x, y + 12)),
                                    ("שמאל", (250 - x, y, 310, y + 12)), ("שורה", (180, y, 244 - x, y + 12))]))
        pieces, height = ordernet.cut(rows)
        self.assertEqual(len(pieces), 12)
        self.assertEqual({len(p.words) for p in pieces}, {2})
        self.assertAlmostEqual(height, 12)

    def test_leader_dots_are_no_place_to_cut(self):
        rows = [words_line([("פרק", (500, 20 * k, 560, 20 * k + 12)), ("......", (150, 20 * k, 420, 20 * k + 12)),
                            (str(k), (100, 20 * k, 120, 20 * k + 12))]) for k in range(6)]
        pieces, _ = ordernet.cut(rows)
        self.assertEqual(len(pieces), 6)

    def test_the_best_order_follows_the_scores(self):
        true = [3, 0, 4, 1, 2]
        rank = np.argsort(true)
        before = np.where(rank[:, None] < rank[None], 4.0, -4.0)
        after = np.where(rank[None] == rank[:, None] + 1, 4.0, -4.0)
        self.assertEqual(ordernet.best_order(before, after), true)
        self.assertGreater(ordernet.sureness(before, true)["least"], 0.9)

    def two_columns(self):
        right, left = [story("ימין", 160), story("עוד", 60)], [story("שמאל", 150)]
        lines = column(right, 545, 235, 760)[0] + column(left, 290, 235, 760)[0]
        return make_pdf([PdfPage(lines=lines)]), right, left

    def test_a_page_with_a_text_layer_keeps_the_rules_order(self):
        # The network joined two columns line by line on text-layer pages, so it orders OCR pages only.
        pdf, right, left = self.two_columns()
        rules = heocr.extract(pdf, ocr=False, reading_order="rules")
        doc = heocr.extract(pdf, ocr=False, reading_order="network")
        self.assertEqual(doc.text, rules.text)
        self.assertEqual(doc.text.split(), " ".join(right + left).split())
        self.assertNotIn("reading_order_network", doc.pages[0].flags)
        self.assertEqual(heocr.validate(doc.to_dict()), [])

    def test_the_network_orders_by_default(self):
        pdf, _, _ = self.two_columns()
        doc = heocr.extract(pdf, ocr=False)
        self.assertEqual(doc.options["reading_order"]["by"], "network")
        self.assertEqual(len(doc.options["reading_order"]["model_sha256"]), 64)

    def test_the_rules_order_when_asked(self):
        pdf, _, _ = self.two_columns()
        doc = heocr.extract(pdf, ocr=False, reading_order="rules")
        self.assertEqual(doc.options["reading_order"], {"by": "rules"})
        self.assertNotIn("reading_order_network", doc.pages[0].flags)
        with self.assertRaises(ValueError):
            heocr.extract(pdf, ocr=False, reading_order="both")


if __name__ == "__main__":
    unittest.main()
