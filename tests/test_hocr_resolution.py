"""Only known scan resolution belongs in the hOCR page title."""

import unittest
from xml.etree import ElementTree as ET

from tests.synth.layout_export import columns, raster


class ScanResolutionTest(unittest.TestCase):
    def test_resolution_is_per_page(self):
        doc = columns()
        doc.pages[0].signals["dpi"] = 149.99
        doc.pages[1].signals["dpi"] = 300
        doc.pages[1].flags.append("dpi_assumed")
        doc.pages[2].signals["dpi"] = 400
        html = ET.fromstring(doc.to_hocr())
        caps = html.find(".//*[@name='ocr-capabilities']").get("content").split()
        self.assertEqual(caps.count("ocrp_scan_res"), 1)
        pages = html.findall(".//*[@class='ocr_page']")
        self.assertEqual(pages[0].get("title"), "bbox 0 0 600 400; ppageno 0; scan_res 150 150")
        self.assertNotIn("scan_res", pages[1].get("title"))
        self.assertTrue(pages[2].get("title").endswith("; scan_res 400 400"))

    def test_unknown_or_resampled(self):
        for dpi in (None, 0, float("nan"), float("inf"), -1, "unknown", 300):
            doc, data = raster()
            doc.pages[0].signals["dpi"] = dpi
            if dpi == 300:
                doc.pages[0].flags.append("image_downscaled")
            self.assertNotIn("scan_res", doc.to_hocr(data))
