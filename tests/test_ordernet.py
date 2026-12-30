"""The order network (heocr.ocr.ordernet): cutting lines that run on over a gap between columns, putting pieces in order, and
the switch that leaves the order to the rules."""

import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

import heocr
from heocr.ocr import ordernet
from heocr.ocr.tesseract import OcrLine, OcrWord
from tests import ORDER_MODEL
from tests.synth.pdf import PdfPage, TextLine, make_pdf
from tests.test_pdf_textcolumns import column, story


def words_line(texts_and_boxes):
    words = [SimpleNamespace(text=t, bbox=list(b), confidence=90.0) for t, b in texts_and_boxes]
    return SimpleNamespace(words=words, bbox=[min(w.bbox[0] for w in words), min(w.bbox[1] for w in words),
                                              max(w.bbox[2] for w in words), max(w.bbox[3] for w in words)], paragraph=("1", "1"))


class SplitLineCountsTest(unittest.TestCase):
    """A line cut over a gap and put in order in two places: what was counted on it is counted once."""

    @staticmethod
    def line(words, **counts):
        words = [OcrWord(text, list(box), 90.0) for text, box in words]
        box = [min(w.bbox[0] for w in words), min(w.bbox[1] for w in words), max(w.bbox[2] for w in words), max(w.bbox[3] for w in words)]
        return OcrLine(" ".join(w.text for w in words), box, [w.confidence for w in words], words=words, **counts)

    def test_the_counts_of_a_split_line_go_with_one_of_its_parts(self):
        reading = {"first": "1,234", "second": "1,284"}
        lines = [
            self.line([("אבג", (800, 0, 900, 20)), ("דהו", (690, 0, 790, 20))]),
            self.line([("זחט", (800, 40, 900, 60)), ("1,284", (100, 40, 200, 60))], numbers_replaced=1, number_readings=[reading],
                      latin_runs_reread=1, marks_unsure=1),  # a gap of 600 pixels: cut in two
            self.line([("מנס", (800, 80, 900, 100)), ("עפצ", (690, 80, 790, 100))]),
        ]
        pieces, _ = ordernet.cut(lines)
        self.assertEqual(len(pieces), 4)
        order = [0, 1, 3, 2]  # the right part of the second line before the third line, its left part after it
        rank = {k: i for i, k in enumerate(order)}
        before = np.array([[4.0 if rank[a] < rank[b] else -4.0 for b in range(4)] for a in range(4)])
        after = np.array([[4.0 if rank[b] == rank[a] + 1 else -4.0 for b in range(4)] for a in range(4)])
        with mock.patch.object(ordernet, "scores", return_value=(before, after)):
            out = ordernet.in_order(lines, "order.onnx")
        self.assertEqual([line.text for line in out], ["אבג דהו", "זחט", "מנס עפצ", "1,284"])
        for name in ("numbers_replaced", "latin_runs_reread", "marks_unsure"):
            self.assertEqual(sum(getattr(line, name) for line in out), 1, name)
        self.assertEqual(sum(len(line.number_readings) for line in out), 1)


class NeighbourSwapTest(unittest.TestCase):
    def test_each_pair_of_adjacent_runs_can_swap_in_one_round(self):
        # No preference between distant pieces. Only the links in the
        # desired sequence earn a reward, including at either page edge.
        from itertools import combinations

        n = 6
        initial = list(range(n))
        for a, b, c in combinations(range(n + 1), 3):
            target = initial[:a] + initial[b:c] + initial[a:b] + initial[c:]
            after = np.full((n, n), -4.0)
            after[target[:-1], target[1:]] = 4.0
            with self.subTest(cuts=(a, b, c)):
                self.assertEqual(ordernet.best_order(np.zeros_like(after), after, rounds=1), target)

    def test_tied_scores_leave_the_input_order_unchanged(self):
        scores = np.zeros((7, 7))
        self.assertEqual(ordernet.best_order(scores, scores), list(range(7)))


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
