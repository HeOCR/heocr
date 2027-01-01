"""Invented form, with a pen stroke on the scan but no matching layer word."""
import unittest
from unittest.mock import Mock, patch

from PIL import Image, ImageDraw

from heocr.contract import Document
from heocr.ocr.tesseract import OcrLine, OcrResult
from heocr.pdf import reader


class FormInk(unittest.TestCase):
    def form(self, mark="tick", *, rtl=False, covered=False, count=1, grid=False):
        page = Image.new("L", (1200, 1500), "white")
        pen = ImageDraw.Draw(page)
        words = []
        for i in range(4):
            y = 300 + i * 96
            pen.line((180, y, 970, y), fill=0, width=3)
            for x in range(205, 500, 25):
                pen.rectangle((x, y - 48, x + 14, y - 12), fill=0)
            words.append([200, y - 50, 510, y - 10])
            if i >= count:
                continue
            if covered:
                words.append([670, y - 70, 814, y - 5])
            if mark == "tick":
                pen.line([(685, y - 42), (702, y - 15), (753, y - 63)], fill=0, width=6)
            elif mark == "cross":
                pen.line((684, y - 61, 740, y - 13), fill=0, width=6)
                pen.line((684, y - 13, 740, y - 61), fill=0, width=6)
            elif mark == "entry":
                for x in (684, 724, 764):
                    pen.ellipse((x, y - 62, x + 27, y - 13), outline=0, width=5)
            elif mark == "stamp":
                pen.rectangle((670, y - 67, 810, y - 10), outline=0, width=6)
            elif mark == "dirt":
                pen.ellipse((710, y - 44, 718, y - 37), fill=0)
            elif mark == "signature":
                pen.line([(550, y - 14), (605, y - 63), (584, y - 20), (826, y - 25)], fill=0, width=4)
        if grid:
            pen.line((900, 200, 900, 678), fill=0, width=4)
        if rtl:
            page = page.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
            words = [[1200 - x1, y, 1200 - x, y1] for x, y, x1, y1 in words]
        return page, [[v / 4 for v in b] for b in words]

    def read(self, *, extent=300, **kwargs):
        page, words = self.form(**kwargs)
        doc = Document("0" * 64, 1, "pdf", "invented", 3)
        engine = Mock()
        engine.recognize.return_value = OcrResult([OcrLine("?", [0, 0, 10, 10], [1])])
        with (patch.object(reader, "_render", return_value=(page, 4)),
              patch.object(reader, "frame_of", return_value=None),
              patch.object(reader, "engine_for", return_value=engine),
              patch.object(reader, "_region_tables", return_value=([], 0))):
            reader._ocr_regions(doc, 2, None, 300, 375, [[0, 0, extent, 375]], words)
        self.assertEqual(doc.blocks, [])
        self.assertEqual(doc.unread[0].reason, "image_region_ocr_low_confidence")
        return [u for u in doc.unread if u.reason == "form_entry_unread"]

    def test_located_without_transcription(self):
        for mark in ("tick", "cross", "entry"):
            for rtl in (False, True):
                with self.subTest(mark=mark, rtl=rtl):
                    notices = self.read(mark=mark, rtl=rtl)
                    self.assertEqual(len(notices), 1)
                    note = notices[0]
                    self.assertEqual((note.page, note.scope, note.readings), (2, "part_line", None))
                    left, top, right, bottom = note.bbox
                    x = 120 if rtl else 180
                    self.assertTrue(left < x < right and top < 65 < bottom)

    def test_kept_invisible_layer_needs_page_warning(self):
        page, words = self.form()
        for outside in (0, 10000):
            doc = Document("0" * 64, 1, "pdf", "invented", 1)
            with (patch.object(reader, "_render", return_value=(page, 4)),
                  patch.object(reader, "frame_of", return_value=None),
                  patch.object(reader, "engine_for", return_value=None),
                  patch.object(reader, "dense_ink_outside", return_value=(15000, outside)),
                  patch.object(reader.regiontext, "uncovered_bands", return_value=[])):
                reader._ocr_regions(doc, 0, None, 300, 375, [[0, 0, 300, 375]], words, layer_is_ocr=True)
            self.assertEqual([u.reason for u in doc.unread], ["ocr_short_for_ink", "form_entry_unread"] if outside else [])

    def test_quiet(self):
        for args in (dict(covered=True), dict(mark="stamp"), dict(mark="signature"),
                     dict(mark="dirt"), dict(grid=True), dict(extent=243), dict(count=0)):
            with self.subTest(args=args):
                self.assertEqual(self.read(**args), [])

    def test_bound(self):
        self.assertEqual(len(self.read(count=4)), 2)
