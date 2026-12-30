import unittest

import heocr
from tests.synth.overpaint import notice


class Overpaint(unittest.TestCase):
    def test_keep_the_visible_pass(self):
        doc = heocr.extract(notice(), ocr=False)
        self.assertEqual(doc.text, heocr.extract(notice(again="", cover=""), ocr=False).text)
        self.assertEqual(doc.markdown.count("Garden permit 473"), 1)
        self.assertIn("text_repainted", doc.pages[0].flags)
        report = doc.pages[0].signals["text_repainted"]
        self.assertEqual(report, [{"bbox": [30, 75, 420, 120], "objects": 1, "chars": 15}])
        line = next(line for block in doc.blocks for line in block.lines or [] if "473" in line.text)
        self.assertAlmostEqual(line.bbox[0], 90, delta=2)

    def test_margin_notes_beside_repainted_sentences_stay_text(self):
        doc = heocr.extract(notice(margins=True, cover="1 g 20 110 400 80 re f"), ocr=False)
        self.assertIn("text_repainted", doc.pages[0].flags)
        self.assertFalse(any(b.kind == "table" for b in doc.blocks))
        self.assertEqual(doc.text.count("opening the gate."), 1)
        self.assertEqual(doc.text.count("Note A"), 1)

    def test_amounts_still_make_a_table(self):
        doc = heocr.extract(notice(margins=True, amounts=True, cover="1 g 20 110 400 80 re f"), ocr=False)
        self.assertIn("text_repainted", doc.pages[0].flags)
        self.assertTrue(any(b.kind == "table" for b in doc.blocks))

    def test_uncertain_or_unrelated_drawings(self):
        for options in (
            {"cover": ""}, {"cover": "1 g -20 130 500 45 re f"}, {"cover": "1 g 30 130 60 45 re f"},
            {"cover": "1 g 30 130 m 420 130 l 30 175 l h f"},
            {"cover": "1 g 30 130 390 45 re 80 140 90 30 re f*"},
            {"cover": "30 130 60 45 re W n 1 g 30 130 390 45 re f"},
            {"cover": "/Fade gs 1 g 30 130 390 45 re f"},
            {"cover": "/Mix gs 1 g 30 130 390 45 re f"},
            {"again": "Garden permit 474"}, {"again": "Garden permit"},
            {"cover": "1 g 30 130 390 45 re f 0 g 35 132 375 42 re f"}, {"shade": "1 g"}, {"shade": "3 Tr"},
            {"shade": "0 0 110 175 re W n"}, {"dx": 210}, {"dx": 1},
        ):
            with self.subTest(options=options):
                doc = heocr.extract(notice(**options), ocr=False)
                self.assertNotIn("text_repainted", doc.pages[0].signals)
                self.assertNotIn("text_repainted", doc.pages[0].flags)
