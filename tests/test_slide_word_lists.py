"""Indented slide lists in Word, with invented shapes."""

import io
import unittest
import zipfile
from xml.etree import ElementTree

import heocr
from tests.synth.pptx import Deck, Slide, para, shape


class SlideWordListTest(unittest.TestCase):
    def test_subitems_keep_their_depth_and_label(self):
        lines = [para("ראשי", bullet="•"), para("משני", lvl=1, autonum="arabicPeriod"),
                 para("Deep", rtl=False, lvl=2, bullet="•"), para("חזרה", bullet="•"),
                 para("ללא תבליט", lvl=1)]
        doc = heocr.extract(Deck(slides=[Slide([shape(lines, (30, 25, 500, 300))])]).build())
        with zipfile.ZipFile(io.BytesIO(doc.to_docx())) as archive:
            xml = ElementTree.fromstring(archive.read("word/document.xml"))
        w = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
        paras = list(xml.iter(w + "p"))
        indents = [p.find(w + "pPr/" + w + "ind") for p in paras]
        self.assertEqual([n.get(w + "start") if n is not None else None for n in indents],
                         ["360", "720", "1080", "360", None])
        self.assertEqual(["".join(p.itertext()) for p in paras], ["• ראשי", "1. משני", "• Deep", "• חזרה", "ללא תבליט"])
        self.assertTrue(all(p.find(".//" + w + "numPr") is None for p in paras))

    def test_a_tall_neighbour_does_not_reverse_two_stacked_boxes(self):
        shapes = [shape([para("הסבר בצד")], (470, 20, 150, 300)),
                  shape([para("כותרת")], (60, 30, 300, 50)),
                  shape([para("המשך")], (60, 150, 320, 50))]
        doc = heocr.extract(Deck(slides=[Slide(shapes)]).build())
        self.assertEqual([b.text for b in doc.blocks], ["הסבר בצד", "כותרת", "המשך"])
