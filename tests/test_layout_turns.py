"""Fitting word boxes on an upright copy must not rotate the exported page."""

import unittest
from hashlib import sha256
from io import BytesIO
from xml.etree import ElementTree as ET

from PIL import Image

from tests.synth.layout_export import raster
from tests.test_layout_export import A, alto_box, bbox


class TurnedLayoutTest(unittest.TestCase):
    def test_original_ink_coordinates_in_both_formats(self):
        for angle, line, ink in (
            (90, [10, 0, 38, 80], [(34, 66, 70, 141), (32, 11, 71, 33)]),
            (180, [0, 10, 80, 38], [(19, 34, 94, 70), (127, 32, 149, 71)]),
            (270, [2, 0, 30, 80], [(10, 19, 46, 94), (9, 127, 48, 149)]),
        ):
            with self.subTest(angle=angle):
                doc, data = raster()
                buf = BytesIO()
                with Image.open(BytesIO(data)) as image:
                    raw = image.rotate(-angle, expand=True)
                    raw.save(buf, "PNG")
                doc.sha256 = sha256(buf.getvalue()).hexdigest()
                page = doc.pages[0]
                page.width, page.height = raw.width / 2, raw.height / 2
                page.signals.update(pixels=list(raw.size), ocr_page_turn_degrees=angle)
                doc.blocks[0].lines[0].bbox = line
                xml = ET.fromstring(doc.to_alto(buf.getvalue()))
                html = ET.fromstring(doc.to_hocr(buf.getvalue()))
                self.assertEqual(bbox(html.find(".//*[@class='ocr_page']")), (0, 0, *raw.size))
                self.assertEqual([alto_box(w) for w in xml.iter(A + "String")], ink)
                self.assertEqual([bbox(w) for w in html.findall(".//*[@class='ocrx_word']")], ink)

    def test_selected_handwriting_turn_and_no_image(self):
        doc, _ = raster()
        page = doc.pages[0]
        page.signals["hw_page_turn_degrees"] = 270
        self.assertEqual(doc.to_alto(), raster()[0].to_alto())  # Probe only.
        page.flags.append("hw_page_turned")
        line = doc.blocks[0].lines[0]
        line.text, line.bbox = "א ב ג\nד ה ו", [1, 0, 2, 40]
        xml = ET.fromstring(doc.to_alto())
        self.assertEqual([alto_box(l) for l in xml.iter(A + "TextLine")], [(2, 0, 3, 80), (3, 0, 4, 80)])
        words = list(xml.iter(A + "String"))
        self.assertEqual([w.get("CONTENT") for w in words], list("אבגדהו"))
        self.assertLess(alto_box(words[0])[1], alto_box(words[1])[1])

    def test_one_thin_line_keeps_its_text_and_the_rest_of_the_page(self):
        from heocr.contract import Line

        doc, _ = raster()
        for right in (4.0, 3.12):
            doc.blocks[0].lines = [
                Line("א ב ג", [3, 2, right, 6]),
                Line("סוף", [1, 10, 40, 22]),
            ]
            xml = ET.fromstring(doc.to_alto())
            html = ET.fromstring(doc.to_hocr())
            words = list(xml.iter(A + "String"))
            self.assertEqual([w.get("CONTENT") for w in words], ["א", "ב", "ג", "סוף"])
            self.assertEqual([alto_box(w) for w in words[:3]], [alto_box(next(xml.iter(A + "TextLine")))] * 3)
            self.assertEqual([bbox(w) for w in html.findall(".//*[@class='ocrx_word']")],
                             [alto_box(w) for w in words])
