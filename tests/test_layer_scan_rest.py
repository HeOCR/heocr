"""A partial OCR layer over its scan: the scan is read around the layer, tables and all.

Invented pages: an invisible layer holds only a header and a footer line, and the scan under it also shows
a ruled table and a paragraph below it that the layer lacks, a page the layer is short for. The offline
tests answer with the fake engine (cells by grey level, the page from a TSV), so every reading is known.
The last test builds a made-up page with an open Hebrew font and reads it with a real Tesseract, when both
are supplied. No page here comes from a real document.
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


# Blacked-out fields on the part of the scan the layer lacks: a plain box and one of two joined strokes, in points
# from the top. The page reading "finds" a symbol on each, as a real reader does on a solid black box.
REDACTED = [[[400, 560, 460, 600]], [[400, 620, 460, 640], [415, 636, 460, 662]]]
JUNK = "\u20aa"


def redacted(image: Image.Image) -> Image.Image:
    image = image.copy()
    draw = ImageDraw.Draw(image)
    for parts in REDACTED:
        for box in parts:
            draw.rectangle([round(v * K) for v in box], fill=0)
    return image


def add_junk(path: Path) -> None:
    """The page reading with a symbol read on each blacked-out field, in a paragraph of its own."""
    rows = path.read_text(encoding="utf-8").splitlines()
    for n, parts in enumerate(REDACTED):
        x0, y0 = min(b[0] for b in parts), min(b[1] for b in parts)
        x1, y1 = max(b[2] for b in parts), max(b[3] for b in parts)
        box = [round(v * R) for v in (x0, y0, x1, y1)]
        rows.append(f"5\t1\t2\t1\t{n + 1}\t1\t{box[0]}\t{box[1]}\t{box[2] - box[0]}\t{box[3] - box[1]}\t91.0\t{JUNK}")
    path.write_text("\n".join(rows) + "\n", encoding="utf-8")


def repeats(doc: heocr.Document) -> list:
    """Pairs of blocks with the same page, the same box (to a point) and the same text."""
    found = []
    for i, block in enumerate(doc.blocks):
        for other in doc.blocks[i + 1:]:
            if (block.page == other.page and block.text == other.text and block.bbox and other.bbox
                    and all(abs(a - b) <= 1 for a, b in zip(block.bbox, other.bbox))):
                found.append((block.text, other.text))
    return found


class LayerScanRestOnceTests(unittest.TestCase):
    """The rest of the scan is read once, and a blacked-out field on it is not read as text."""

    setUp = LayerScanRestTests.setUp

    def read(self, image: Image.Image, *, under: Image.Image | None = None, over=()) -> heocr.Document:
        rasters = ([(0, 0, 595, 842, under)] if under is not None else []) + [(0, 0, 595, 842, image), *over]
        page = PdfPage(lines=layer(), invisible=True, rasters=rasters)
        return heocr.extract(make_pdf([page]), tesseract=FAKE, ocr_model="heb")

    def test_a_scan_drawn_twice_is_read_once(self) -> None:
        # A compressed PDF can draw its page twice: a coarse copy, and the sharp scan over it.
        image = scan()
        doc = self.read(image, under=image.resize((image.width // 2, image.height // 2)))
        page = doc.pages[0]
        self.assertEqual(page.coverage["image_regions_layer_scan"], 2)
        self.assertEqual(page.coverage["layer_scan_rest_read"], 1)
        self.assertEqual(repeats(doc), [])
        self.assertEqual(doc.text.count(PARAGRAPH), 1)
        self.assertEqual(sum(block.kind == "table" for block in doc.blocks), 1)
        self.assertEqual(page.coverage["image_region_tables"], 1)
        counts = page.coverage
        self.assertEqual(counts["image_regions"], counts["image_regions_ocr"] + counts["image_regions_small"]
                         + counts["image_regions_unread"] + counts["image_regions_no_ocr_needed"])
        self.assertEqual(heocr.validate(doc.to_dict()), [])

    def test_an_image_over_the_scan_is_read_once(self) -> None:
        # The paragraph is in a picture of its own drawn over the scan: the rest reading reads it, not the region's.
        full = scan()
        x0, y0, x1, y1 = PARAGRAPH_BOX
        patch = full.crop([round(v * K) for v in (x0 - 50, y0 - 20, x1 + 50, y1 + 20)])
        doc = self.read(scan(paragraph=False), over=[(x0 - 50, 842 - y1 - 20, x1 - x0 + 100, y1 - y0 + 40, patch)])
        page = doc.pages[0]
        self.assertEqual(page.coverage["image_regions_in_layer_scan_rest"], 1)
        self.assertEqual(doc.text.count(PARAGRAPH), 1)
        self.assertEqual(repeats(doc), [])
        counts = page.coverage
        self.assertEqual(counts["image_regions"], counts["image_regions_ocr"] + counts["image_regions_small"]
                         + counts["image_regions_unread"] + counts["image_regions_no_ocr_needed"])

    def test_a_blacked_out_field_is_not_read(self) -> None:
        add_junk(Path(os.environ["FAKE_TSV"]))
        with mock.patch.dict(os.environ, {"FAKE_TSV_ON_INK": "1"}):
            doc = self.read(redacted(scan()))
        page = doc.pages[0]
        self.assertNotIn(JUNK, doc.text)
        self.assertEqual(page.coverage["redaction_boxes"], 2)
        self.assertIn("redaction_box", page.flags)
        # The rest is read as before, and the fields leave no ink unread.
        self.assertIn(PARAGRAPH, doc.text)
        self.assertEqual(sum(block.kind == "table" for block in doc.blocks), 1)
        self.assertNotIn("ocr_short_for_ink", page.flags)
        self.assertEqual(page.coverage["status"], "read")
        self.assertEqual(heocr.validate(doc.to_dict()), [])

    def test_a_layer_short_only_by_a_blacked_out_field_is_read(self) -> None:
        # The layer holds all the page's text; a large blacked-out field is the only ink outside it. It is not
        # read (no page reading is called for), and it is not reported as text the layer lacks.
        image = scan(table=False, paragraph=False)
        ImageDraw.Draw(image).rectangle([round(v * K) for v in (150, 300, 450, 420)], fill=0)
        doc = self.read(image)
        page = doc.pages[0]
        self.assertGreaterEqual(page.coverage["layer_scan_ink_outside_share"], .1)
        self.assertEqual((page.coverage["redaction_boxes"], page.coverage["layer_scan_ink_outside_after_ocr"]), (1, 0.0))
        self.assertNotIn("ocr_short_for_ink", page.flags)
        self.assertEqual((page.coverage["status"], doc.unread), ("read", []))
        self.assertEqual([block.source for block in doc.blocks], ["text_layer", "text_layer"])
        calls = [json.loads(line) for line in Path(os.environ["FAKE_LOG"]).read_text(encoding="utf-8").splitlines()]
        self.assertFalse([call for call in calls if "--psm" in call and call[call.index("--psm") + 1] == "3"])

    def test_without_blacked_out_fields_nothing_is_flagged(self) -> None:
        with mock.patch.dict(os.environ, {"FAKE_TSV_ON_INK": "1"}):
            doc = self.read(scan())
        self.assertNotIn("redaction_boxes", doc.pages[0].coverage)
        self.assertNotIn("redaction_box", doc.pages[0].flags)
        self.assertIn(PARAGRAPH, doc.text)


class SolidDarkBoxTests(unittest.TestCase):
    """What counts as a blacked-out field: a flat dark fill on paper, never text, a rule or a picture."""

    SCALE = 300 / 72

    def boxes(self, draw_on) -> list:
        from heocr.pdf import regiontext

        image = Image.new("L", (round(300 * self.SCALE), round(200 * self.SCALE)), 250)
        draw_on(ImageDraw.Draw(image), image)
        return regiontext.solid_dark_boxes(image, self.SCALE)

    def at(self, *box):
        return [round(v * self.SCALE) for v in box]

    def test_a_black_box_and_joined_strokes_are_found(self) -> None:
        def draw(d, _):
            d.rectangle(self.at(40, 40, 100, 70), fill=0)
            d.rectangle(self.at(150, 40, 220, 60), fill=10)
            d.rectangle(self.at(170, 56, 220, 90), fill=10)
        found = self.boxes(draw)
        self.assertEqual(len(found), 2)
        for got, want in zip(sorted(found), [self.at(40, 40, 100, 70), self.at(150, 40, 220, 90)]):
            self.assertTrue(all(abs(a - b) <= 3 for a, b in zip(got, want)), (got, want))

    def test_light_text_on_a_dark_bar_is_not(self) -> None:
        def draw(d, _):
            d.rectangle(self.at(30, 40, 270, 70), fill=20)
            x0, y0, x1, y1 = self.at(60, 48, 240, 62)
            for x in range(x0, x1, 14):  # letter strokes, in white
                d.rectangle([x, y0, x + 4, y1], fill=255)
        self.assertEqual(self.boxes(draw), [])

    def test_rules_bullets_and_bold_letters_are_not(self) -> None:
        def draw(d, _):
            d.rectangle(self.at(20, 30, 280, 33), fill=0)  # a thick rule
            d.rectangle(self.at(20, 60, 25, 65), fill=0)  # a square bullet
            d.rectangle(self.at(60, 60, 66, 120), fill=0)  # the stem of a large bold letter
            d.rectangle(self.at(20, 140, 23, 190), fill=0)  # an upright rule
        self.assertEqual(self.boxes(draw), [])

    def test_the_dark_part_of_a_picture_is_not(self) -> None:
        import random

        rng = random.Random(7)

        def draw(d, image):
            # A photo: a mid-grey scene with a dark, flat area inside it; and a dark area of uneven grey on paper.
            d.rectangle(self.at(20, 20, 160, 180), fill=120)
            d.rectangle(self.at(50, 60, 120, 120), fill=15)
            x0, y0, x1, y1 = self.at(190, 40, 280, 120)
            for y in range(y0, y1):
                for x in range(x0, x1, 3):
                    image.putpixel((x, y), rng.randrange(0, 85))
                    image.putpixel((x + 1, y), rng.randrange(0, 85))
                    image.putpixel((x + 2, y), rng.randrange(0, 85))
        self.assertEqual(self.boxes(draw), [])


# A made-up page for a real Tesseract, built here: a scan whose invisible layer holds only its first and last lines;
# under it, a heading in light letters on a dark bar, two rows and a one-word answer, a ruled table of signed sums, a
# sentence and a round mark. Every string is invented.
REAL_LAYER = ["דוח בדיקה לדוגמה בלבד", "סוף העמוד הראשון"]
REAL_BAR = "פרטי הבקשה"
REAL_ROWS = ["הבקשה התקבלה ביום שני בבוקר", "האם צורפו כל המסמכים"]
REAL_ANSWER = "כן"
REAL_TABLE = [("נושא", "סכום"), ("הדפסת טפסים", "+14.60"), ("משלוח בדואר", "-5.30")]
REAL_SENTENCE = "התשובה תישלח בתוך שבועיים"
REAL_ANCHORS = [*REAL_LAYER, REAL_BAR, *REAL_ROWS, REAL_ANSWER, *(text for row in REAL_TABLE[1:] for text in row), REAL_SENTENCE]


def real_page(font_path: str) -> bytes:
    """The page above at 300 dpi; the layer's two lines are drawn in the scan under their own boxes."""
    from PIL import ImageFont

    dpi = 300 / 72
    layer_lines = [TextLine(REAL_LAYER[0], 520, 780, 16), TextLine(REAL_LAYER[1], 520, 64, 12)]
    probe = heocr.extract(make_pdf([PdfPage(lines=layer_lines)]), ocr=False)
    image = Image.new("L", (round(595 * dpi), round(842 * dpi)), 255)
    draw = ImageDraw.Draw(image)

    def write(text, right, top, size, fill=0):
        font = ImageFont.truetype(font_path, round(size * dpi), layout_engine=ImageFont.Layout.BASIC)
        shown = text if text[0] in "+-0123456789" else text[::-1]  # Hebrew in visual order, numbers as they are
        width = draw.textlength(shown, font=font)
        draw.text((right * dpi - width, top * dpi), shown, font=font, fill=fill)

    for block, size in zip(probe.blocks, (16, 12)):
        write(block.text, block.bbox[2], block.bbox[1] - size * 0.15, size)
    draw.rectangle([150 * dpi, 150 * dpi, 520 * dpi, 192 * dpi], fill=40)
    write(REAL_BAR, 505, 158, 17, fill=255)
    write(REAL_ROWS[0], 510, 230, 15)
    write(REAL_ROWS[1], 510, 290, 15)
    write(REAL_ANSWER, 300, 290, 15)
    xs, ys = (170, 320, 510), (360, 397, 434, 471)
    for x in xs:
        draw.rectangle([x * dpi - 2, ys[0] * dpi, x * dpi + 2, ys[-1] * dpi], fill=0)
    for y in ys:
        draw.rectangle([xs[0] * dpi, y * dpi - 2, xs[-1] * dpi, y * dpi + 2], fill=0)
    for (label, amount), y in zip(REAL_TABLE, ys):
        write(label, 496, y + 10, 15)
        write(amount, 306, y + 10, 15)
    write(REAL_SENTENCE, 510, 540, 15)
    draw.ellipse([90 * dpi, 560 * dpi, 134 * dpi, 604 * dpi], fill=80)
    return make_pdf([PdfPage(lines=layer_lines, invisible=True, rasters=[(0, 0, 595, 842, image)])])


@unittest.skipUnless(os.environ.get("HEOCR_TEST_MODELS") and os.environ.get("HEOCR_TEST_HEBREW_FONT") and tesseract_with_heb(),
                     "set HEOCR_TEST_MODELS to a folder of the released models and HEOCR_TEST_HEBREW_FONT to an open Hebrew "
                     "font, with Tesseract installed")
class RealLayerScanRestTest(unittest.TestCase):
    """The default reading of a partial layer finds what a forced OCR of the page finds, keeping the layer's text."""

    def test_the_default_reading_finds_every_line(self) -> None:
        pdf = real_page(os.environ["HEOCR_TEST_HEBREW_FONT"])
        with mock.patch.dict(os.environ, {"HEOCR_MODELS": os.environ["HEOCR_TEST_MODELS"]}):
            doc = heocr.extract(pdf)
        self.assertEqual([anchor for anchor in REAL_ANCHORS if anchor not in doc.text], [])
        self.assertEqual(sum(block.kind == "table" for block in doc.blocks), 1)
        self.assertEqual(doc.blocks[-1].text, REAL_LAYER[1])  # the footer comes last
        layer = [block for block in doc.blocks if block.source == "text_layer"]
        self.assertEqual([block.text for block in layer], REAL_LAYER)  # kept, not replaced by OCR
        self.assertEqual(doc.blocks[0].text, REAL_LAYER[0])
        self.assertEqual(sum(doc.text.count(text) for text in REAL_LAYER), 2)

if __name__ == "__main__":
    unittest.main()
