"""A partial OCR layer over its scan: the scan is read around the layer, tables and all.

Invented pages: an invisible layer holds only a header and a footer line, and the scan under it also shows
a ruled table and a paragraph below it that the layer lacks, a page the layer is short for. The offline
tests answer with the fake engine (cells by grey level, the page from a TSV), so every reading is known;
the last test reads a made-up page with a real Tesseract when one is installed. No page here comes from a
real document.
"""

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from PIL import Image, ImageDraw

import heocr
from tests.synth.pdf import PdfPage, TextLine, make_pdf
from tests.test_ocr_tables import tesseract_with_heb

FAKE = [sys.executable, str(Path(__file__).parent / "synth" / "fake_tesseract.py")]
K = 150 / 72  # the scan's pixels per point
R = 300 / 72  # the reader renders at 300 dpi
HEADER = "כותרת עליונה של העמוד"
FOOTER = "תחתית העמוד ומספרו"
# The table's cells, by grey level; a row's first cell is its rightmost.
XS = [150, 300, 450]
YS = [330, 370, 410, 450]
LEVELS = [[60, 50], [80, 70], [100, 90]]
CELLS = {50: "פריט", 60: "סכום", 70: "נסיעה בעיר", 80: "+18.40", 90: "חומרי משרד", 100: "-3.15"}
PARAGRAPH = "יש לצרף את האישור לטופס"
PARAGRAPH_BOX = [200, 500, 450, 516]  # points from the top


def layer() -> list[TextLine]:
    return [TextLine(HEADER, 545, 780), TextLine(FOOTER, 545, 60)]


def strokes(draw, box, fill, step=9, width=4):
    x0, y0, x1, y1 = (round(v * K) for v in box)
    for x in range(x0, x1, step):
        draw.rectangle([x, y0, x + width, y1], fill=fill)


def scan(*, table=True, paragraph=True) -> Image.Image:
    """The page as scanned: strokes under the layer's two lines, then what the layer lacks."""
    probe = heocr.extract(make_pdf([PdfPage(lines=layer())]), ocr=False)
    image = Image.new("L", (round(595 * K), round(842 * K)), 255)
    draw = ImageDraw.Draw(image)
    for line in (l for block in probe.blocks for l in block.lines):
        strokes(draw, [line.bbox[0] + 1, line.bbox[1] + 1, line.bbox[2] - 1, line.bbox[3] - 1], 0)
    if table:
        for y in YS:
            draw.rectangle([round(XS[0] * K), round(y * K) - 1, round(XS[-1] * K), round(y * K) + 1], fill=0)
        for x in XS:
            draw.rectangle([round(x * K) - 1, round(YS[0] * K), round(x * K) + 1, round(YS[-1] * K)], fill=0)
        for r, row in enumerate(LEVELS):
            for c, grey in enumerate(row):
                strokes(draw, [XS[c] + 30, YS[r] + 12, XS[c] + 120, YS[r] + 28], grey)  # glyph-like, in the cell's grey
    if paragraph:
        strokes(draw, PARAGRAPH_BOX, 20)
    return image


def page_tsv(path: Path) -> None:
    """The page reading (psm 3) of the scan with the layer and the table blanked: the paragraph."""
    x0, y0, x1, y1 = (round(v * R) for v in PARAGRAPH_BOX)
    rows = ["level\tpage_num\tblock_num\tpar_num\tline_num\tword_num\tleft\ttop\twidth\theight\tconf\ttext",
            f"1\t1\t0\t0\t0\t0\t0\t0\t{round(595 * R)}\t{round(842 * R)}\t-1\t"]
    words = PARAGRAPH.split()
    step = (x1 - x0) // len(words)
    for i, word in enumerate(words):  # right to left
        left = x1 - (i + 1) * step
        rows.append(f"5\t1\t1\t1\t1\t{i + 1}\t{left}\t{y0}\t{step - 6}\t{y1 - y0}\t92.0\t{word}")
    path.write_text("\n".join(rows) + "\n", encoding="utf-8")


class LayerScanRestTests(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        folder = Path(tmp.name)
        (folder / "tessdata").mkdir()
        (folder / "tessdata" / "heb.traineddata").write_bytes(b"fake heb model")
        (folder / "cells.json").write_text(json.dumps({str(k): v for k, v in CELLS.items()}), encoding="utf-8")
        page_tsv(folder / "page.tsv")
        patcher = mock.patch.dict(os.environ, {"FAKE_TESSDATA": str(folder / "tessdata"), "FAKE_LOG": str(folder / "calls.jsonl"),
                                               "FAKE_CELLS": str(folder / "cells.json"), "FAKE_TSV": str(folder / "page.tsv")})
        patcher.start()
        self.addCleanup(patcher.stop)
        os.environ.pop("TESSDATA_PREFIX", None)

    def read(self, image: Image.Image) -> heocr.Document:
        page = PdfPage(lines=layer(), invisible=True, rasters=[(0, 0, 595, 842, image)])
        return heocr.extract(make_pdf([page]), tesseract=FAKE, ocr_model="heb")

    def test_the_scan_is_read_around_the_layer(self) -> None:
        doc = self.read(scan())
        page = doc.pages[0]
        self.assertEqual((page.page_class, page.route), ("T1", "text_layer+ocr_regions"))
        (table,) = [block for block in doc.blocks if block.kind == "table"]
        self.assertEqual([[cell.text for cell in row] for row in table.cells],
                         [["פריט", "סכום"], ["נסיעה בעיר", "+18.40"], ["חומרי משרד", "-3.15"]])
        self.assertIn(PARAGRAPH, doc.text)
        read = [block for block in doc.blocks if "layer_scan_rest_read" in block.flags]
        self.assertEqual([block.kind for block in read], ["table", "text"])
        self.assertTrue(all(block.source == "ocr" and "reading_order_region_placed" in block.flags for block in read))
        self.assertEqual((page.coverage["image_regions_ocr"], page.coverage["image_regions_no_ocr_needed"]), (1, 0))
        self.assertEqual(page.coverage["image_region_tables"], 1)
        # Read, the scan's ink is covered: no warning is left.
        self.assertNotIn("ocr_short_for_ink", page.flags)
        self.assertEqual(page.coverage["status"], "read")
        self.assertEqual(doc.unread, [])
        self.assertEqual(heocr.validate(doc.to_dict()), [])

    def test_the_layer_text_is_kept_and_read_once(self) -> None:
        doc = self.read(scan())
        header, *_, footer = doc.blocks
        self.assertEqual([(header.source, header.text), (footer.source, footer.text)], [("text_layer", HEADER), ("text_layer", FOOTER)])
        self.assertEqual((doc.text.count(HEADER), doc.text.count(FOOTER)), (1, 1))

    def test_the_footer_comes_after_the_body(self) -> None:
        doc = self.read(scan())
        order = [block.text if block.kind != "table" else "table" for block in doc.blocks]
        self.assertEqual(order, [HEADER, "table", PARAGRAPH, FOOTER])

    def test_a_table_alone_is_read(self) -> None:
        with mock.patch.dict(os.environ, {"FAKE_TSV": str(Path(os.environ["FAKE_CELLS"]).with_name("none.tsv"))}):
            Path(os.environ["FAKE_TSV"]).write_text("level\tpage_num\tblock_num\tpar_num\tline_num\tword_num\tleft\ttop\twidth\theight\tconf\ttext\n",
                                                    encoding="utf-8")
            doc = self.read(scan(paragraph=False))
        self.assertEqual([block.kind for block in doc.blocks], ["text", "table", "text"])
        self.assertNotIn("ocr_short_for_ink", doc.pages[0].flags)

    def test_a_layer_that_covers_its_scan_is_not_read_around(self) -> None:
        # The gate: with nothing outside the layer, the scan is not read again (a whole-page call would be psm 3).
        doc = self.read(scan(table=False, paragraph=False))
        self.assertNotIn("layer_scan_rest_read", doc.pages[0].coverage)
        self.assertEqual([block.source for block in doc.blocks], ["text_layer", "text_layer"])
        calls = [json.loads(line) for line in Path(os.environ["FAKE_LOG"]).read_text(encoding="utf-8").splitlines()]
        self.assertFalse([call for call in calls if "--psm" in call and call[call.index("--psm") + 1] == "3"])


# The made-up page in tests/fixtures/partial_ocr_layer_table.pdf: a scan whose invisible layer holds only its first and
# last lines; under it, a heading in light letters on a dark bar, two rows, a ruled table of signed sums, a sentence and a
# round mark. Every string here is visible on that page.
FIXTURE = Path(__file__).parent / "fixtures" / "partial_ocr_layer_table.pdf"
FIXTURE_LAYER = ["מכרז דוגמה לבדיקת סריקה", "עמוד לדוגמה מספר שלוש"]
FIXTURE_ANCHORS = [*FIXTURE_LAYER, "דרישות ותנאי סף", "הצעות יתקבלו עד יום חמישי", "האם נדרש אישור מוקדם", "כן",
                   "יש להגיש את המסמכים לפי ההנחיות", "הסעה מקומית", "הוצאות ציוד", "+12.75", "-7.25"]


@unittest.skipUnless(os.environ.get("HEOCR_TEST_MODELS") and tesseract_with_heb(),
                     "set HEOCR_TEST_MODELS to a folder of the released models, with Tesseract installed")
class RealLayerScanRestTest(unittest.TestCase):
    """The default reading of a partial layer finds what a forced OCR of the page finds, keeping the layer's text."""

    def test_the_default_reading_finds_every_line(self) -> None:
        with mock.patch.dict(os.environ, {"HEOCR_MODELS": os.environ["HEOCR_TEST_MODELS"]}):
            doc = heocr.extract(FIXTURE.read_bytes())
        self.assertEqual([anchor for anchor in FIXTURE_ANCHORS if anchor not in doc.text], [])
        self.assertEqual(sum(block.kind == "table" for block in doc.blocks), 1)
        self.assertEqual(doc.blocks[-1].text, FIXTURE_LAYER[1])  # the footer comes last
        layer = [block for block in doc.blocks if block.source == "text_layer"]
        self.assertEqual([block.text for block in layer], FIXTURE_LAYER)  # kept, not replaced by OCR
        self.assertEqual(doc.blocks[0].text, FIXTURE_LAYER[0])
        self.assertEqual(sum(doc.text.count(text) for text in FIXTURE_LAYER), 2)

if __name__ == "__main__":
    unittest.main()
