"""D3e: ruled tables on OCR'd pages, found in the image and read cell by cell.

The fake engine "reads" a cell by its grey level ($FAKE_CELLS), so each cell's answer is known
and a cell that holds ink but cannot be read can be made on purpose.
"""

import io
import importlib.util
import json
import os
import shutil
import sys
import tempfile
import unittest
from math import cos, radians, sin
from pathlib import Path
from unittest import mock

import heocr
from tests.synth.ink import word
from tests.synth.pdf import PdfPage, TextLine, make_pdf
from tests.test_plain_reread import without_plain_reread

FAKE = [sys.executable, str(Path(__file__).parent / "synth" / "fake_tesseract.py")]
DPI = 150
XS = [100, 233, 366, 500]  # column lines, points from the left
YS = [300, 340, 380, 420]  # row lines, points from the top


def px(v: float) -> int:
    return round(v * DPI / 72)


def scan(cells, *, line_width: int = 3):
    """A white page image with a 3x3 ruled table; ``cells[r][c]`` (c from the left) is a grey level or None."""
    from PIL import Image, ImageDraw

    image = Image.new("L", (px(595), px(842)), 255)
    draw = ImageDraw.Draw(image)
    for y in YS:
        draw.rectangle([px(XS[0]), px(y) - line_width // 2, px(XS[-1]), px(y) + line_width // 2], fill=0)
    for x in XS:
        draw.rectangle([px(x) - line_width // 2, px(YS[0]), px(x) + line_width // 2, px(YS[-1])], fill=0)
    for r, row in enumerate(cells):
        for c, grey in enumerate(row):
            if grey is not None:
                word(draw, [px(XS[c] + 30), px(YS[r] + 12), px(XS[c] + 100), px(YS[r] + 28)], grey, DPI / 72)
    return image


def scanned_pdf(image) -> bytes:
    return make_pdf([PdfPage(rasters=[(0, 0, 595, 842, image)])])


def capture_obliquely(image):
    from PIL import Image

    return image.transform((image.width + 260, image.height), Image.Transform.PERSPECTIVE,
                           (1, 0.00015 * image.width / 2, -100, -0.04, 1, -25, 0.00008, 0.00015),
                           Image.Resampling.BICUBIC, fillcolor=255)


def scan_png(image):
    body = io.BytesIO()
    image.save(body, format="PNG", dpi=(DPI, DPI))
    return body.getvalue()


LEVELS = [[40, 50, 60], [70, 80, 90], [100, 110, 120]]
TEXTS = {40: "סכום", 50: "תפקיד", 60: "שם", 70: "100", 80: "מנהל", 90: "ספק א", 100: "200", 110: "עובד", 120: "ספק ב"}


class OcrTableTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        tessdata = Path(self.tmp.name) / "tessdata"
        tessdata.mkdir()
        (tessdata / "heb.traineddata").write_bytes(b"fake heb model")
        self.log = Path(self.tmp.name) / "calls.jsonl"
        cells = Path(self.tmp.name) / "cells.json"
        cells.write_text(json.dumps({str(k): v for k, v in TEXTS.items()}), encoding="utf-8")
        patcher = mock.patch.dict(os.environ, {"FAKE_TESSDATA": str(tessdata), "FAKE_LOG": str(self.log), "FAKE_CELLS": str(cells)})
        patcher.start()
        self.addCleanup(patcher.stop)
        os.environ.pop("TESSDATA_PREFIX", None)

    def calls(self, psm: str) -> int:
        lines = self.log.read_text(encoding="utf-8").splitlines() if self.log.exists() else []
        return sum(1 for line in lines if "--psm" in (a := json.loads(line)) and a[a.index("--psm") + 1] in psm.split("|"))

    def test_hidden_latin_table_keeps_every_cell_in_left_to_right_order(self):
        for copies, rows in (
            (1, [["Product type", "Winter total sales", "Spring total sales"],
                 ["White oak timber", "North branch 124", "East branch 275"],
                 ["Red maple timber", "South branch 309", "West branch 486"]]),
            (2, [["WAREN GRUPPE", "WINTER UMSATZ EURO", "FRUEHLING UMSATZ EURO"],
                 ["WEISSER FEINER SAND", "LAGER NORD 125", "LAGER OST 310"],
                 ["GRAUER GROBER KIES", "LAGER WEST 240", "LAGER SUED 875"]]),
        ):
            with self.subTest(header=rows[0]):
                cells = {str(LEVELS[r][c]): value for r, row in enumerate(rows) for c, value in enumerate(row)}
                (Path(self.tmp.name) / "cells.json").write_text(json.dumps(cells), encoding="utf-8")
                lines = [TextLine(value, XS[c] + 10, 842 - YS[r] - 24, size=9, rtl=False)
                         for r, row in enumerate(rows) for c, value in enumerate(row)]
                page = PdfPage(lines=lines, invisible=True, rasters=[(0, 0, 595, 842, scan(LEVELS))])
                doc = heocr.extract(make_pdf([page] * copies), tesseract=FAKE)
                tables = [b for b in doc.blocks if b.kind == "table"]
                self.assertEqual(len(tables), copies)
                for table in tables:
                    self.assertEqual(table.direction, "ltr")
                    self.assertEqual([[cell.text for cell in row] for row in table.cells], rows)

    def test_table_in_a_scan_is_read_cell_by_cell(self) -> None:
        doc = heocr.extract(scanned_pdf(scan(LEVELS)), tesseract=FAKE)
        page = doc.pages[0]
        self.assertEqual((page.page_class, page.route), ("T5", "ocr"))
        (table,) = [b for b in doc.blocks if b.kind == "table"]
        self.assertEqual(table.source, "ocr")
        self.assertEqual(table.ocr["status"], "unverified")
        self.assertEqual((table.ocr["psm"], table.ocr["cells_psm7"], table.ocr["cells_psm6"]), ("per_cell", 9, 0))
        # RTL: a row's first cell is its rightmost.
        self.assertEqual([[c.text for c in row] for row in table.cells], [["שם", "תפקיד", "סכום"], ["ספק א", "מנהל", "100"], ["ספק ב", "עובד", "200"]])
        self.assertIn("ocr_tables", page.flags)
        self.assertEqual(self.calls("6|7"), 9)  # one call per inked cell
        self.assertEqual(self.calls("3"), 0)  # the rest of the page is bare paper: not read (ocr_rest_blank)
        self.assertIn("ocr_rest_blank", page.flags)
        self.assertEqual(heocr.validate(doc.to_dict()), [])
        self.assertEqual([u.reason for u in doc.unread], [])
        # The page's own OCR lines sit before the table, by their top edge.
        kinds = [b.kind for b in doc.blocks]
        self.assertEqual(kinds[-1], "table")

    def test_a_paragraph_that_goes_on_below_a_table_is_split_there(self) -> None:
        """With the table painted out, Tesseract can give the lines above and below it as one paragraph."""
        rows = ["level\tpage_num\tblock_num\tpar_num\tline_num\tword_num\tleft\ttop\twidth\theight\tconf\ttext"]
        for line, y, text in ((1, YS[0] - 40, "לפני הטבלה"), (2, YS[-1] + 30, "אחרי הטבלה")):
            dims = "\t".join(str(round(v * 300 / 72)) for v in (XS[0] + 20, y, 210, 12))
            rows.append(f"5\t1\t1\t1\t{line}\t1\t{dims}\t90.0\t{text}")
        tsv = Path(self.tmp.name) / "around.tsv"
        tsv.write_text("\n".join(rows) + "\n", encoding="utf-8")
        image = scan(LEVELS)
        from PIL import ImageDraw

        ImageDraw.Draw(image).rectangle([px(XS[0] + 20), px(YS[-1] + 30), px(XS[0] + 230), px(YS[-1] + 42)], fill=40)
        with mock.patch.dict(os.environ, {"FAKE_TSV": str(tsv)}):
            doc = heocr.extract(scanned_pdf(image), tesseract=FAKE, check_numbers=False)
        self.assertEqual([b.text if b.kind == "text" else "table" for b in doc.blocks], ["לפני הטבלה", "table", "אחרי הטבלה"])

    def test_open_form_sides_still_give_three_rtl_cells(self) -> None:
        from PIL import Image, ImageDraw

        image = Image.new("L", (px(595), px(842)), 255)
        draw = ImageDraw.Draw(image)
        draw.line((px(100), px(390), px(460), px(390)), fill=0, width=3)
        for x in (220, 340):
            draw.line((px(x), px(302), px(x), px(389)), fill=0, width=3)
        word(draw, (px(128), px(318), px(195), px(334)), 40, DPI / 72)
        word(draw, (px(370), px(318), px(425), px(334)), 60, DPI / 72)
        # Unsupported divider ends do not make a table.
        pdf = scanned_pdf(image)
        doc = heocr.extract(pdf, tesseract=FAKE, check_numbers=False)
        self.assertFalse([b for b in doc.blocks if b.kind == "table"])

        draw.line((px(232), px(300), px(326), px(300)), fill=0, width=3)
        draw.rectangle((px(503), px(415), px(555), px(428)), fill=80)
        tsv = Path(self.tmp.name) / "form.tsv"
        rows = ["level\tpage_num\tblock_num\tpar_num\tline_num\tword_num\tleft\ttop\twidth\theight\tconf\ttext"]
        for block, line, x, y, width, text in [
            (1, 1, 500, 415, 58, "טור שכן"),
            (2, 1, 110, 271, 210, "לפני הטופס"),
            (2, 2, 110, 415, 210, "אחרי הטופס"),
        ]:
            dims = "\t".join(str(round(v * 300 / 72)) for v in (x, y, width, 12))
            rows.append(f"5\t1\t{block}\t1\t{line}\t1\t{dims}\t90.0\t{text}")
        tsv.write_text("\n".join(rows) + "\n", encoding="utf-8")
        # A page turn that loses all grids cannot replace the useful original geometry.
        with mock.patch("heocr.pdf.reader.skew_angle", return_value=8.0), mock.patch.dict(os.environ, {"FAKE_TSV": str(tsv)}):
            doc = heocr.extract(scanned_pdf(image), tesseract=FAKE, check_numbers=False)
        (table,) = [b for b in doc.blocks if b.kind == "table"]
        self.assertIn("table_open_sides_inferred", table.flags)
        self.assertEqual([[c.text for c in row] for row in table.cells], [["שם", "", "סכום"]])
        self.assertEqual([b.text if b.kind == "text" else "table" for b in doc.blocks],
                         ["טור שכן", "לפני הטופס", "table", "אחרי הטופס"])
        self.assertEqual(heocr.validate(doc.to_dict()), [])

    def textured(self, image):
        """The scan on grey, slightly mottled paper (levels 230-246), as a real scan's paper is."""
        import random

        from PIL import Image

        rng = random.Random(7)
        paper = Image.new("L", image.size)
        paper.putdata([rng.randint(230, 246) for _ in range(image.size[0] * image.size[1])])
        return Image.composite(image, paper, image.point(lambda v: 255 if v < 255 else 0))

    def test_bare_paper_around_a_table_is_not_read(self) -> None:
        # eval's report: a scanned page with one small table. With the table taken out, the rest was
        # bare paper, and Tesseract read its texture as thousands of characters of symbols.
        doc = heocr.extract(scanned_pdf(self.textured(scan(LEVELS))), tesseract=FAKE)
        page = doc.pages[0]
        self.assertIn("ocr_rest_blank", page.flags)
        self.assertEqual(self.calls("3"), 0)
        self.assertEqual([b.kind for b in doc.blocks], ["table"])
        self.assertEqual(page.coverage["status"], "ocr")
        self.assertEqual(heocr.validate(doc.to_dict()), [])

    def test_text_beside_a_table_is_still_read(self) -> None:
        from PIL import ImageDraw

        for grey in (0, 185):  # dark text, and faint text (lighter than INK_LEVEL, over 40 levels under the paper)
            with self.subTest(grey=grey):
                self.log.unlink(missing_ok=True)
                image = scan(LEVELS)
                ImageDraw.Draw(image).rectangle([px(100), px(150), px(500), px(170)], fill=grey)
                doc = heocr.extract(scanned_pdf(self.textured(image)), tesseract=FAKE)
                self.assertNotIn("ocr_rest_blank", doc.pages[0].flags)
                self.assertEqual(self.calls("3"), 1)

    def test_a_short_faint_line_beside_a_table_is_read(self) -> None:
        # eval's set E report: lines 43-65 grey levels under the paper, beside a table at 300 dpi, held
        # fewer such pixels than a share of the whole page, and the rest of the page was skipped as bare.
        import random

        from PIL import Image, ImageDraw

        dpi, paper = 300, 236
        p3 = lambda v: round(v * dpi / 72)
        rng = random.Random(11)
        image = Image.new("L", (p3(595), p3(842)), paper)
        draw = ImageDraw.Draw(image)
        for y in YS:  # the same 3x3 ruled table, at 300 dpi
            draw.rectangle([p3(XS[0]), p3(y) - 2, p3(XS[-1]), p3(y) + 2], fill=0)
        for x in XS:
            draw.rectangle([p3(x) - 2, p3(YS[0]), p3(x) + 2, p3(YS[-1])], fill=0)
        for r, row in enumerate(LEVELS):
            for c, grey in enumerate(row):
                word(draw, [p3(XS[c] + 30), p3(YS[r] + 12), p3(XS[c] + 100), p3(YS[r] + 28)], grey, 300 / 72)
        # One short line of thin strokes, 45 levels under the paper: about 1,600 pixels, under the
        # page-share floor (0.05% of the page, about 4,350) but hundreds in its tiles.
        x = p3(480)
        for _ in range(40):
            h = rng.choice((20, 24, 28))
            draw.rectangle([x, p3(200), x + 1, p3(200) + h], fill=paper - 45)
            x -= rng.choice((6, 8, 10, 14))
        pdf = make_pdf([PdfPage(rasters=[(0, 0, 595, 842, image)])])
        doc = heocr.extract(pdf, tesseract=FAKE)
        self.assertNotIn("ocr_rest_blank", doc.pages[0].flags)
        self.assertEqual(self.calls("3"), 1)  # the rest of the page is read once, around the table

    def empty_page_ocr(self) -> dict:
        tsv = Path(self.tmp.name) / "empty.tsv"
        tsv.write_text("level\tpage_num\tblock_num\tpar_num\tline_num\tword_num\tleft\ttop\twidth\theight\tconf\ttext\n1\t1\t0\t0\t0\t0\t0\t0\t1240\t1754\t-1\t\n", encoding="utf-8")
        return {"FAKE_TSV": str(tsv)}

    def test_a_page_that_is_all_table_is_read_not_unread(self) -> None:
        # eval's report: a page whose text is all in a ruled table came out unread / ocr_found_no_text.
        with mock.patch.dict(os.environ, self.empty_page_ocr()):
            doc = heocr.extract(scanned_pdf(scan(LEVELS)), tesseract=FAKE)
        page = doc.pages[0]
        self.assertEqual([b.kind for b in doc.blocks], ["table"])
        self.assertEqual(page.coverage["status"], "ocr")
        self.assertGreater(page.coverage["chars_ocr"], 0)
        self.assertEqual(page.coverage["ink_outside_ocr_share"], 0.0)
        self.assertEqual(doc.unread, [])

    @without_plain_reread
    def test_a_closed_fragment_of_an_unfinished_grid_does_not_mask_the_page(self) -> None:
        from PIL import ImageDraw

        image = scan(LEVELS)
        draw = ImageDraw.Draw(image)
        end = YS[-1] + 70
        for x in XS:
            draw.line((px(x), px(YS[-1]), px(x), px(end)), width=3, fill=0)
        doc = heocr.extract(scanned_pdf(image), tesseract=FAKE)
        self.assertFalse(any(block.kind == "table" for block in doc.blocks))
        self.assertEqual(self.calls("3"), 1)
        self.assertEqual(self.calls("6|7"), 0)

    @without_plain_reread
    def test_a_short_outer_rule_does_not_add_a_column_or_mask_the_page(self) -> None:
        from PIL import ImageDraw

        from heocr.pdf.reader import _without

        image = scan(LEVELS)
        draw = ImageDraw.Draw(image)
        left = XS[0] - 14
        for y in YS[-2:]:
            draw.line((px(left), px(y), px(XS[0]), px(y)), width=3, fill=0)
        draw.line((px(left), px(YS[-2]), px(left), px(YS[-1])), width=3, fill=0)

        with mock.patch("heocr.pdf.reader._without", wraps=_without) as mask_page:
            doc = heocr.extract(scanned_pdf(image), tesseract=FAKE)
        mask_page.assert_not_called()
        self.assertFalse(any(block.kind == "table" for block in doc.blocks))
        self.assertEqual(self.calls("3"), 1)
        self.assertEqual(self.calls("6|7"), 0)

    def test_ink_outside_the_table_that_ocr_missed_is_partial(self) -> None:
        image = scan(LEVELS)
        from PIL import ImageDraw

        ImageDraw.Draw(image).rectangle([px(100), px(150), px(500), px(170)], fill=0)  # a line of "text" above the table
        with mock.patch.dict(os.environ, self.empty_page_ocr()):
            doc = heocr.extract(scanned_pdf(image), tesseract=FAKE)
        page = doc.pages[0]
        self.assertEqual(page.coverage["status"], "partial")
        self.assertEqual([u.reason for u in doc.unread], ["ocr_short_for_ink"])
        self.assertNotIn("ocr_found_no_text", [u.reason for u in doc.unread])

    def test_the_table_is_masked_in_the_paper_grey_not_white(self) -> None:
        from PIL import Image

        from heocr.pdf.reader import _without, paper_level

        page = scan(LEVELS).point(lambda v: 238 if v == 255 else v)  # grey paper, as a soft scan
        self.assertEqual(paper_level(page), 238)
        masked = _without(page, DPI / 72, [(XS[0], YS[0], XS[-1], YS[-1])])
        inside = masked.crop((px(XS[0]), px(YS[0]), px(XS[-1]), px(YS[-1])))
        self.assertEqual(inside.getextrema(), (238, 238))  # no white patch for a threshold to split on
        rgb = _without(Image.merge("RGB", [page] * 3), DPI / 72, [(XS[0], YS[0], XS[-1], YS[-1])])
        self.assertEqual(rgb.getpixel((px(300), px(360))), (238, 238, 238))
        for mode in ("RGBA", "P", "LA", "CMYK"):
            with self.subTest(mode=mode):
                rgb_page = Image.merge("RGB", [page] * 3)
                source = rgb_page.convert("P", palette=Image.ADAPTIVE) if mode == "P" else rgb_page.convert(mode)  # an adaptive palette keeps 238
                other = _without(source, DPI / 72, [(XS[0], YS[0], XS[-1], YS[-1])])
                self.assertIn(other.mode, ("L", "RGB"))
                self.assertEqual(other.convert("L").getpixel((px(300), px(360))), 238)

    def test_text_layer_masks_use_the_paper_grey_too(self) -> None:
        from PIL import Image

        from heocr.ocr.regions import mask_layer_text

        crop = Image.new("L", (200, 100), 238)
        masked, count = mask_layer_text(crop, (0.0, 0.0), 1.0, [(10, 10, 60, 30)])
        self.assertEqual(count, 1)
        self.assertEqual(masked.getextrema(), (238, 238))

    def region_page(self, image) -> bytes:
        """A text-layer page (T6) with ``image`` as an image region over the middle of the page."""
        from tests.synth.pdf import TextLine, lines_block

        text = lines_block(["המציע יגיש את הצעתו עד המועד הקבוע", "במסמכי המכרז ולא יאוחר מן המועד"], top=800)
        return make_pdf([PdfPage(lines=text + [TextLine("סוף העמוד", 545, 60)], rasters=[(50, 150, 495, 560, image)])])

    def region_image(self, fills):
        """A 495 x 560 pt region at DPI: a 3x3 ruled table at its top; ``fills(draw, x0, y0, x1, y1, r, c)`` paints each cell."""
        from PIL import Image, ImageDraw

        w, h = px(495), px(560)
        image = Image.new("L", (w, h), 255)
        draw = ImageDraw.Draw(image)
        xs, ys = [px(20), px(180), px(330), px(475)], [px(20), px(70), px(120), px(170)]
        for y in ys:
            draw.rectangle([xs[0], y - 1, xs[-1], y + 1], fill=0)
        for x in xs:
            draw.rectangle([x - 1, ys[0], x + 1, ys[-1]], fill=0)
        for r in range(3):
            for c in range(3):
                fills(draw, xs[c], ys[r], xs[c + 1], ys[r + 1], r, c)
        return image

    def test_a_table_in_an_image_region_is_read_cell_by_cell(self) -> None:
        def text_cells(draw, x0, y0, x1, y1, r, c):
            word(draw, [x0 + px(30), y0 + px(15), x0 + px(100), y0 + px(30)], LEVELS[r][2 - c], DPI / 72)

        doc = heocr.extract(self.region_page(self.region_image(text_cells)), tesseract=FAKE)
        page = doc.pages[0]
        self.assertEqual(page.page_class, "T6")
        (table,) = [b for b in doc.blocks if b.kind == "table"]
        self.assertEqual([[c.text for c in row] for row in table.cells], [[TEXTS[g] for g in row] for row in LEVELS])
        self.assertIn("from_image_region", table.flags)
        self.assertEqual(table.source, "ocr")
        # Boxes are in page points: the region's top-left is at (50, 842 - 710).
        self.assertAlmostEqual(table.bbox[0], 50 + 20, delta=2)
        self.assertAlmostEqual(table.bbox[1], 842 - 710 + 20, delta=2)
        self.assertIn("image_region_tables", page.flags)
        self.assertEqual(page.coverage["image_region_tables"], 1)
        self.assertIn("המציע יגיש", doc.text)  # the layer text is read as before

    def test_a_table_in_an_image_region_reads_the_same_on_a_rotated_page(self) -> None:
        # /Rotate turns the shown page; the layer and the region are read in the unrotated frame,
        # so the table is the same table at every rotation (on main: none at 90, transposed at 270).
        from tests.synth.pdf import TextLine, lines_block

        def text_cells(draw, x0, y0, x1, y1, r, c):
            word(draw, [x0 + px(30), y0 + px(15), x0 + px(100), y0 + px(30)], LEVELS[r][2 - c], DPI / 72)

        image = self.region_image(text_cells)
        expected = [[TEXTS[g] for g in row] for row in LEVELS]
        for rotate in (0, 90, 180, 270):
            with self.subTest(rotate=rotate):
                text = lines_block(["המציע יגיש את הצעתו עד המועד הקבוע", "במסמכי המכרז ולא יאוחר מן המועד"], top=800)
                body = make_pdf([PdfPage(lines=text + [TextLine("סוף העמוד", 545, 60)], rasters=[(50, 150, 495, 560, image)], rotate=rotate)])
                turned = make_pdf([PdfPage(lines=text + [TextLine("סוף העמוד", 545, 60)], rasters=[(50, 150, 495, 560, image)], turn=rotate)])
                for variant in (body, turned):  # sideways on screen (user frame), and upright on screen (displayed frame)
                    doc = heocr.extract(variant, tesseract=FAKE)
                    (table,) = [b for b in doc.blocks if b.kind == "table"]
                    self.assertEqual([[c.text for c in row] for row in table.cells], expected)
                    self.assertAlmostEqual(table.bbox[0], 50 + 20, delta=2)
                    for actual, expected_edge in zip(table.cells[0][0].bbox, [380, 152, 525, 202], strict=True):
                        self.assertAlmostEqual(actual, expected_edge, delta=2)
                doc = heocr.extract(body, tesseract=FAKE)
                (table,) = [b for b in doc.blocks if b.kind == "table"]
                self.assertEqual([[c.text for c in row] for row in table.cells], expected)
                self.assertAlmostEqual(table.bbox[0], 50 + 20, delta=2)

    def test_a_chart_with_gridlines_is_not_a_table(self) -> None:
        def bars(draw, x0, y0, x1, y1, r, c):
            draw.rectangle([x0 + px(10), y0 + px(10), x1 - px(10), y1 - px(5)], fill=85)  # bars: a grey the fake reads as no text

        doc = heocr.extract(self.region_page(self.region_image(bars)), tesseract=FAKE)
        self.assertEqual([b for b in doc.blocks if b.kind == "table"], [])
        self.assertNotIn("table_row_ink_unread", [u.reason for u in doc.unread])  # the rejected grid leaves nothing
        self.assertNotIn("image_region_tables", doc.pages[0].flags)
        self.assertTrue([b for b in doc.blocks if "from_image_region" in b.flags])  # region OCR as before

    def test_thick_lines_make_one_grid(self) -> None:
        doc = heocr.extract(scanned_pdf(scan(LEVELS, line_width=9)), tesseract=FAKE)
        (table,) = [b for b in doc.blocks if b.kind == "table"]
        self.assertEqual([len(row) for row in table.cells], [3, 3, 3])
        self.assertTrue(all(c.colspan == 1 for row in table.cells for c in row))

    def test_empty_cells_are_not_sent_to_ocr(self) -> None:
        levels = [[40, None, 60], [None, 80, None], [100, None, 120]]
        doc = heocr.extract(scanned_pdf(scan(levels)), tesseract=FAKE)
        (table,) = [b for b in doc.blocks if b.kind == "table"]
        self.assertEqual([[c.text for c in row] for row in table.cells], [["שם", "", "סכום"], ["", "מנהל", ""], ["ספק ב", "", "200"]])
        self.assertEqual(self.calls("6|7"), 5)
        self.assertEqual(doc.unread, [])
        for actual, expected in zip(table.cells[0][1].bbox, [XS[1], YS[0], XS[2], YS[1]], strict=True):
            self.assertAlmostEqual(actual, expected, delta=1)

    def test_a_blacked_out_cell_is_not_sent_to_ocr(self) -> None:
        from PIL import ImageDraw

        levels = [list(row) for row in LEVELS]
        levels[1][1] = None
        image = scan(levels)
        ImageDraw.Draw(image).rectangle([px(XS[1] + 20), px(YS[1] + 10), px(XS[2] - 20), px(YS[2] - 10)], fill=40)  # grey 40 reads as a word
        doc = heocr.extract(scanned_pdf(image), tesseract=FAKE)
        (table,) = [b for b in doc.blocks if b.kind == "table"]
        self.assertEqual([[c.text for c in row] for row in table.cells], [["שם", "תפקיד", "סכום"], ["ספק א", "", "100"], ["ספק ב", "עובד", "200"]])
        self.assertEqual(table.cells[1][1].flags, ["redaction_box"])
        self.assertIn("table_cell_redacted", table.flags)
        self.assertEqual(self.calls("6|7"), 8)
        self.assertEqual(doc.unread, [])
        self.assertEqual(heocr.validate(doc.to_dict()), [])

    def test_a_row_whose_ink_ocr_cannot_read_is_never_silent(self) -> None:
        # Grey 140 is ink the fake engine cannot read. The middle row has nothing else.
        levels = [[40, 50, 60], [140, 140, 140], [100, 140, 120]]
        doc = heocr.extract(scanned_pdf(scan(levels)), tesseract=FAKE)
        (table,) = [b for b in doc.blocks if b.kind == "table"]
        self.assertIn("table_cells_ink_unread", table.flags)
        self.assertIn("table_cells_ink_unread", doc.pages[0].flags)
        self.assertEqual([c.flags for c in table.cells[1]], [["ocr_empty_with_ink"]] * 3)
        self.assertEqual(table.cells[2][1].flags, ["ocr_empty_with_ink"])
        rows = [u for u in doc.unread if u.reason == "table_row_ink_unread"]
        self.assertEqual(len(rows), 1)  # only the middle row lost everything
        for got, want in zip(rows[0].bbox, [XS[0], YS[1], XS[-1], YS[2]]):
            self.assertAlmostEqual(got, want, delta=1.5)  # pixel rounding

    def test_a_line_drawn_across_a_cell_is_ink_and_no_letters(self) -> None:
        # A pen that strikes the cell out, or a printed divider the grid does not have. OCR reads letters in it, a 1 or a dash.
        from PIL import ImageDraw

        levels = [list(row) for row in LEVELS]
        levels[1][1] = None
        left, top, right, bottom = XS[1], YS[1], XS[2], YS[2]
        middle = (left + right) / 2, (top + bottom) / 2
        lines = {"side to side": (left + 5, middle[1], right - 5, middle[1]),
                 "top to bottom": (middle[0], top + 4, middle[0] + 1, bottom - 4)}
        for name, (x0, y0, x1, y1) in lines.items():
            for text, kept, doubt in (("₪", False, False), ("| ה", False, False), ("1", True, False), ("—", True, False), ("ו", True, True)):
                with self.subTest(name, text=text):
                    Path(os.environ["FAKE_CELLS"]).write_text(json.dumps({**{str(k): v for k, v in TEXTS.items()}, "80": text}), encoding="utf-8")
                    image = scan(levels)
                    ImageDraw.Draw(image).line((px(x0), px(y0), px(x1), px(y1)), fill=80, width=2)
                    doc = heocr.extract(scanned_pdf(image), tesseract=FAKE)
                    (table,) = [b for b in doc.blocks if b.kind == "table"]
                    cell = table.cells[1][1]
                    self.assertEqual(cell.text, text if kept else "")
                    self.assertEqual("ocr_empty_with_ink" in cell.flags, not kept)
                    self.assertEqual("table_cell_unconfirmed" in cell.flags, doubt)
                    self.assertEqual([u.reason for u in doc.unread], ["table_cell_unconfirmed"] * doubt)
                    self.assertEqual(heocr.validate(doc.to_dict()), [])

    def test_a_stroke_from_rule_to_rule_is_never_silent(self) -> None:
        # It is taken for a column line and splits its cell. It leans, so part of it stays in a half: ink, unlike a printed rule's edge.
        from PIL import ImageDraw

        from heocr.pdf.ocrtables import cells_with_a_line_of_their_own
        from heocr.pdf.tables import Table

        def table(xs, extra=None):
            rows = []
            for r in range(3):
                here = sorted([*xs, *([extra] if extra and r == 1 else [])])
                rows.append([{"box": [a, 40 * r, b, 40 * r + 40], "placeholder": False} for a, b in zip(here, here[1:])])
            return Table([xs[0], 0, xs[-1], 120], rows)

        self.assertEqual(cells_with_a_line_of_their_own(table([0, 100, 200])), set())
        split = table([0, 100, 200], extra=150)
        self.assertEqual(cells_with_a_line_of_their_own(split), {id(split.rows[1][1]), id(split.rows[1][2])})
        self.assertEqual(cells_with_a_line_of_their_own(Table([0, 0, 1, 1], [])), set())

        levels = [list(row) for row in LEVELS]
        levels[1][1] = None
        image = scan(levels)
        middle = (XS[1] + XS[2]) / 2
        ImageDraw.Draw(image).line((px(middle), px(YS[1]), px(middle + 2.5), px(YS[2])), fill=80, width=3)
        doc = heocr.extract(scanned_pdf(image), tesseract=FAKE)
        (found,) = [b for b in doc.blocks if b.kind == "table"]
        here = [c for row in found.cells for c in row if c.bbox and c.bbox[0] < middle + 2 and c.bbox[2] > middle and abs(c.bbox[1] - YS[1]) < 3]
        self.assertTrue(any(c.text or c.flags for c in here), [(c.text, c.flags) for c in here])

    def test_a_skewed_scan_is_deskewed_and_its_table_found(self) -> None:
        # set C office_scan_heavy: at a degree or more of skew a ruling leaves its pixel row before it
        # is long enough to count, and no table was found. The page is turned straight first.
        from PIL import Image

        skewed = scan(LEVELS).rotate(-2.5, resample=Image.NEAREST, fillcolor=255)
        doc = heocr.extract(scanned_pdf(skewed), tesseract=FAKE)
        page = doc.pages[0]
        self.assertIn("deskewed", page.flags)
        self.assertAlmostEqual(page.signals["deskew_degrees"], 2.5, delta=0.15)
        (table,) = [b for b in doc.blocks if b.kind == "table"]
        self.assertEqual([[c.text for c in row] for row in table.cells], [["שם", "תפקיד", "סכום"], ["ספק א", "מנהל", "100"], ["ספק ב", "עובד", "200"]])
        # Its box is in the page's own coordinates: the skewed table's corners, enclosed.
        self.assertLess(abs(table.bbox[0] - XS[0]), 15)
        self.assertLess(abs(table.bbox[3] - YS[-1]), 15)
        # The top-right cell encloses the same four corners after the scan's clockwise turn.
        angle = radians(2.5)
        cx, cy = 595 / 2, 842 / 2
        corners = [(cx + (x - cx) * cos(angle) - (y - cy) * sin(angle),
                    cy + (x - cx) * sin(angle) + (y - cy) * cos(angle))
                   for x in XS[-2:] for y in YS[:2]]
        xs, ys = zip(*corners)
        for actual, expected in zip(table.cells[0][0].bbox, [min(xs), min(ys), max(xs), max(ys)], strict=True):
            self.assertAlmostEqual(actual, expected, delta=2)
        self.assertEqual(heocr.validate(doc.to_dict()), [])

    def test_a_perspective_grid_keeps_cells_and_source_coordinates(self) -> None:
        image = capture_obliquely(scan(LEVELS, line_width=8))
        doc = heocr.extract(scan_png(image), tesseract=FAKE)
        self.assertIn("ocr_grid_rectified", doc.pages[0].flags)
        (table,) = [block for block in doc.blocks if block.kind == "table"]
        self.assertEqual([[c.text for c in row] for row in table.cells],
                         [["שם", "תפקיד", "סכום"], ["ספק א", "מנהל", "100"], ["ספק ב", "עובד", "200"]])
        self.assertEqual(self.calls("6|7"), 9)
        for value, expected in zip(table.bbox, [115, 356, 641, 579]):
            self.assertAlmostEqual(value, expected, delta=4)
        # The four corners of the top-right fixture cell projected by capture_obliquely.
        for actual, expected in zip(table.cells[0][0].bbox, [449.44, 388.91, 629.90, 461.75], strict=True):
            self.assertAlmostEqual(actual, expected, delta=4)
        self.assertEqual(heocr.validate(doc.to_dict()), [])

    def test_camera_grid_recovers_rules_with_small_breaks(self) -> None:
        from PIL import Image, ImageDraw

        image = scan(LEVELS, line_width=8)
        draw = ImageDraw.Draw(image)
        for y in YS[1:-1]:
            for x in range(px(XS[0]) + 30, px(XS[-1]) - 20, 40):
                if all(abs(x - px(edge)) > 10 for edge in XS):
                    draw.rectangle((x, px(y) - 5, x + 4, px(y) + 5), fill=255)
        image = capture_obliquely(image)
        tags = Image.Exif()
        tags[272] = "Invented camera"

        def encode(exif):
            body = io.BytesIO()
            image.save(body, format="JPEG", dpi=(DPI, DPI), exif=exif, quality=97)
            return body.getvalue()

        ordinary = heocr.extract(encode(Image.Exif()), tesseract=FAKE, check_numbers=False)
        self.assertFalse(any(block.kind == "table" for block in ordinary.blocks))
        camera = heocr.extract(encode(tags), tesseract=FAKE, check_numbers=False)
        self.assertIn("ocr_grid_rectified", camera.pages[0].flags)
        (table,) = [block for block in camera.blocks if block.kind == "table"]
        self.assertEqual([[c.text for c in row] for row in table.cells],
                         [["שם", "תפקיד", "סכום"], ["ספק א", "מנהל", "100"], ["ספק ב", "עובד", "200"]])
        self.assertEqual(heocr.validate(camera.to_dict()), [])

    def test_swept_rulings_reject_a_missing_cell_edge(self) -> None:
        from PIL import Image, ImageDraw
        from heocr.pdf.perspective import _swept_rulings

        image = Image.new("L", (420, 190), 255)
        draw = ImageDraw.Draw(image)
        for x in (8, 108, 208, 308, 408):
            draw.line((x, 8, x, 178), fill=0, width=3)
        for y in (8, 65, 120, 178):
            draw.line((8, y, 408, y), fill=0, width=3)
        h, v = _swept_rulings(image, 1)
        self.assertEqual((len(h), len(v)), (4, 5))
        draw.rectangle((113, 61, 203, 69), fill=255)
        self.assertEqual(_swept_rulings(image, 1), ([], []))

    @without_plain_reread
    def test_an_unread_rectified_row_leaves_the_page_unmasked(self) -> None:
        image = capture_obliquely(scan([LEVELS[0], [137, 137, 137], LEVELS[2]], line_width=8))
        with mock.patch("heocr.pdf.reader._without", side_effect=AssertionError("unvalidated grid masked the page")):
            doc = heocr.extract(scan_png(image), tesseract=FAKE)
        self.assertIn("ocr_grid_cell_fallback", doc.pages[0].flags)
        self.assertNotIn("ocr_grid_rectified", doc.pages[0].flags)
        self.assertFalse(any(block.kind == "table" for block in doc.blocks))
        self.assertFalse(any(entry.reason == "table_row_ink_unread" for entry in doc.unread))
        self.assertTrue(doc.text.strip())
        self.assertEqual(self.calls("6|7"), 12)  # nine first reads and three blank-cell retries
        self.assertEqual(self.calls("3"), 1)
        self.assertEqual(heocr.validate(doc.to_dict()), [])

    @without_plain_reread
    def test_a_rejected_rectified_grid_reuses_the_unmasked_model_probe(self) -> None:
        image = capture_obliquely(scan([LEVELS[0], [137, 137, 137], LEVELS[2]], line_width=8))
        with mock.patch("heocr.pdf.reader.routes.pending", return_value=True), \
             mock.patch("heocr.pdf.reader.routes.observe", return_value=False) as observe:
            doc = heocr.extract(scan_png(image), tesseract=FAKE)
        self.assertIn("ocr_grid_cell_fallback", doc.pages[0].flags)
        observe.assert_called_once()
        self.assertEqual(self.calls("3"), 1)

    def test_blank_reduced_cells_retry_at_native_scale_before_masking(self) -> None:
        from heocr.ocr.tesseract import OcrLine, OcrResult, OcrUnavailable, Tesseract
        from heocr.pdf.ocrtables import isolated_cell_text

        image = capture_obliquely(scan(LEVELS, line_width=8))
        recognize = Tesseract.recognize
        expected = [[TEXTS[level] for level in reversed(row)] for row in LEVELS]
        middle = set(expected[1])
        factor = None

        def prepare(crop, scale):
            nonlocal factor
            factor = scale
            return isolated_cell_text(crop, scale)

        for rejection in (None, "ruling", "low_confidence", "failure"):
            with self.subTest(rejection=rejection):
                def read(engine, crop, dpi, psm=None):
                    result = recognize(engine, crop, dpi=dpi, psm=psm)
                    if psm is None or not any(line.text in middle for line in result.lines):
                        return result
                    if factor < 1:
                        return OcrResult([])
                    if rejection == "ruling":
                        return OcrResult([OcrLine("|", [1, 1, 3, 10], [99])])
                    if rejection == "low_confidence":
                        return OcrResult([OcrLine("א", [1, 1, 8, 10], [10])])
                    if rejection == "failure":
                        raise OcrUnavailable("invented native-scale retry failure")
                    return result

                with mock.patch("heocr.pdf.reader.isolated_cell_text", side_effect=prepare), \
                     mock.patch.object(Tesseract, "recognize", new=read):
                    doc = heocr.extract(scan_png(image), tesseract=FAKE, check_numbers=False)

                tables = [block for block in doc.blocks if block.kind == "table"]
                if rejection:
                    self.assertIn("ocr_grid_cell_fallback", doc.pages[0].flags)
                    self.assertTrue(doc.text.strip())
                    self.assertEqual(tables, [])
                else:
                    (table,) = tables
                    self.assertEqual([[cell.text for cell in row] for row in table.cells], expected)
                    self.assertEqual([["ocr_cell_native_scale_retry" in cell.flags for cell in row]
                                      for row in table.cells], [[False] * 3, [True] * 3, [False] * 3])
                    self.assertEqual(table.ocr["cells_psm7"] + table.ocr["cells_psm6"], 9)
                self.assertEqual(heocr.validate(doc.to_dict()), [])

    @without_plain_reread
    def test_a_failed_auto_model_probe_keeps_readable_rectified_cells(self) -> None:
        from heocr.ocr.tesseract import OcrUnavailable, Tesseract

        image = capture_obliquely(scan(LEVELS, line_width=8))
        recognize = Tesseract.recognize
        page_calls = []

        def fail_full_page(engine, crop, dpi, psm=None):
            if psm is None:
                page_calls.append(crop.size)
                raise OcrUnavailable("invented full-page probe failure")
            return recognize(engine, crop, dpi=dpi, psm=psm)

        with mock.patch.dict("heocr.ocr.routes.ROUTES", {"modern": None, "old": "fixture-old"}), \
             mock.patch.object(Tesseract, "recognize", new=fail_full_page), \
             mock.patch("heocr.pdf.reader._rest_has_ink", return_value=False):
            doc = heocr.extract(scan_png(image), tesseract=FAKE, ocr_model="auto", check_numbers=False)
        self.assertEqual(page_calls, [image.size])
        (table,) = doc.blocks
        self.assertEqual(table.kind, "table")
        self.assertEqual([[c.text for c in row] for row in table.cells],
                         [[TEXTS[level] for level in reversed(row)] for row in LEVELS])
        self.assertEqual(table.ocr["model_route"]["reason"], "before_decision")
        self.assertIn("ocr_grid_rectified", doc.pages[0].flags)
        self.assertEqual(doc.pages[0].route, "ocr")
        self.assertNotIn("ocr_failed", [entry.reason for entry in doc.unread])
        self.assertEqual(self.calls("6|7"), 9)
        self.assertEqual(heocr.validate(doc.to_dict()), [])

    @without_plain_reread
    def test_a_ruling_only_rectified_row_leaves_the_page_unmasked(self) -> None:
        image = capture_obliquely(scan(LEVELS, line_width=8))
        cells = Path(os.environ["FAKE_CELLS"])
        cells.write_text(json.dumps({**TEXTS, 70: "|", 80: "||", 90: "|"}), encoding="utf-8")

        with mock.patch("heocr.pdf.reader._without", side_effect=AssertionError("ruling-only row masked the page")):
            doc = heocr.extract(scan_png(image), tesseract=FAKE, check_numbers=False)
        self.assertIn("ocr_grid_cell_fallback", doc.pages[0].flags)
        self.assertFalse(any(block.kind == "table" for block in doc.blocks))
        self.assertTrue(doc.text.strip())
        self.assertEqual(self.calls("6|7"), 9)
        self.assertEqual(self.calls("3"), 1)
        self.assertEqual(heocr.validate(doc.to_dict()), [])

    def test_a_read_rectified_grid_survives_an_ocr_failure_outside_it(self) -> None:
        from PIL import ImageDraw

        from heocr.ocr.tesseract import OcrUnavailable, Tesseract

        image = capture_obliquely(scan(LEVELS, line_width=8))
        ImageDraw.Draw(image).rectangle((400, 150, 480, 172), fill=0)
        recognize = Tesseract.recognize

        def fail_page(engine, crop, dpi, psm=None):
            if psm is None:
                raise OcrUnavailable("invented outside-page failure")
            return recognize(engine, crop, dpi=dpi, psm=psm)

        with mock.patch.object(Tesseract, "recognize", new=fail_page):
            doc = heocr.extract(scan_png(image), tesseract=FAKE, check_numbers=False)
        (table,) = doc.blocks
        self.assertEqual(table.kind, "table")
        self.assertEqual(doc.pages[0].coverage["status"], "partial")
        self.assertIn("ocr_grid_rectified", doc.pages[0].flags)
        self.assertIn("ocr_failed", [entry.reason for entry in doc.unread])
        self.assertEqual(heocr.validate(doc.to_dict()), [])

    @without_plain_reread
    def test_a_perspective_frame_keeps_the_unmasked_page_route(self) -> None:
        from PIL import Image, ImageDraw

        image = Image.new("L", scan(LEVELS).size, 255)
        draw = ImageDraw.Draw(image)
        draw.rectangle((px(XS[0]), px(YS[0]), px(XS[-1]), px(YS[-1])), outline=0, width=8)
        draw.rectangle((px(XS[0] + 30), px(YS[0] + 30), px(XS[0] + 100), px(YS[0] + 60)), fill=70)
        doc = heocr.extract(scan_png(capture_obliquely(image)), tesseract=FAKE)
        self.assertNotIn("ocr_grid_rectified", doc.pages[0].flags)
        self.assertFalse(any(block.kind == "table" for block in doc.blocks))
        self.assertEqual(self.calls("3"), 1)

    def test_a_skew_at_the_edge_of_the_search_is_not_trusted(self) -> None:
        from PIL import Image

        from heocr.ocr.regions import SKEW_MAX_DEG, skew_angle

        # Turned beyond the search range: the best angle sits on its edge, which says no peak was found.
        self.assertEqual(skew_angle(scan(LEVELS).rotate(SKEW_MAX_DEG + 2, resample=Image.NEAREST, fillcolor=255)), 0.0)
        self.assertAlmostEqual(skew_angle(scan(LEVELS).rotate(-1.5, resample=Image.NEAREST, fillcolor=255)), 1.5, delta=0.15)

    def test_text_is_turned_only_from_a_degree_and_ruled_tables_from_less(self) -> None:
        # set C office scans: turning running text at half a degree cost rows; ruled table cells need straight rows.
        from PIL import Image, ImageDraw

        text = Image.new("L", (px(595), px(842)), 255)
        draw = ImageDraw.Draw(text)
        for y in range(px(120), px(700), px(18)):
            for x in range(px(80), px(510), px(14)):
                draw.rectangle([x, y, x + px(9), y + px(7)], fill=60)  # words, no rulings
        for angle, turned in ((0.6, False), (1.5, True)):
            with self.subTest(text=angle):
                doc = heocr.extract(scanned_pdf(text.rotate(angle, resample=Image.NEAREST, fillcolor=255)), tesseract=FAKE)
                self.assertEqual("deskewed" in doc.pages[0].flags, turned)
        doc = heocr.extract(scanned_pdf(scan(LEVELS).rotate(0.6, resample=Image.NEAREST, fillcolor=255)), tesseract=FAKE)
        self.assertIn("deskewed", doc.pages[0].flags)

    def test_a_straight_scan_is_not_turned(self) -> None:
        doc = heocr.extract(scanned_pdf(scan(LEVELS)), tesseract=FAKE)
        self.assertNotIn("deskewed", doc.pages[0].flags)

    def test_a_scan_without_rulings_has_no_table(self) -> None:
        from PIL import Image

        doc = heocr.extract(scanned_pdf(Image.new("L", (px(595), px(842)), 255)), tesseract=FAKE)
        self.assertEqual([b for b in doc.blocks if b.kind == "table"], [])
        self.assertEqual(self.calls("6|7"), 0)
        self.assertNotIn("ocr_tables", doc.pages[0].flags)

    def numbers_setup(self, eng: dict) -> None:
        (Path(os.environ["FAKE_TESSDATA"]) / "eng.traineddata").write_bytes(b"fake eng model")
        path = Path(self.tmp.name) / "cells_eng.json"
        path.write_text(json.dumps({str(k): v for k, v in eng.items()}), encoding="utf-8")
        patcher = mock.patch.dict(os.environ, {"FAKE_CELLS_ENG": str(path)})
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_a_numeric_cell_misread_by_heb_takes_the_number_model_reading(self) -> None:
        # Stock heb read a cell's "8,500,000" as "00" (dev); the number model (eng) reads it.
        texts = {**TEXTS, 70: "00"}
        cells = Path(self.tmp.name) / "cells.json"
        cells.write_text(json.dumps({str(k): v for k, v in texts.items()}), encoding="utf-8")
        self.numbers_setup({70: "8,500,000", 100: "200"})
        doc = heocr.extract(scanned_pdf(scan(LEVELS)), tesseract=FAKE, check_numbers="suspect")
        (table,) = [b for b in doc.blocks if b.kind == "table"]
        amount = table.cells[1][2]
        self.assertEqual(amount.text, "8,500,000")
        self.assertEqual(amount.flags, ["number_read_by_number_model"])
        # Both readings are kept, with their models; the table stays OCR, unverified.
        self.assertEqual(amount.readings, [{"model": "heb", "text": "00", "confidence": 90.0}, {"model": "eng", "text": "8,500,000", "confidence": 90.0}])
        self.assertEqual((table.source, table.ocr["status"]), ("ocr", "unverified"))
        self.assertEqual(doc.to_dict()["blocks"][-1]["cells"][1][2]["readings"][0]["text"], "00")
        self.assertEqual(heocr.validate(doc.to_dict()), [])
        self.assertIn("numbers_read_by_number_model", table.flags)
        self.assertEqual(table.checks, {"numbers": 1, "agreed": 1, "disagreed": 0, "read_by_number_model": 1})
        self.assertEqual(table.cells[2][2].text, "200")  # the readings agree: unchanged
        self.assertEqual(doc.components["tesseract:number_lang"], "eng")

    def test_a_numeric_cell_heb_read_as_letters_takes_the_number_model_reading(self) -> None:
        # set C pdf_t5_table: heb read "4,370" as "סז5,.?"; letters, but no Hebrew word. And the
        # cell's own ruling comes back as a "|" token, which is no part of the reading.
        texts = {**TEXTS, 70: "סז5,.?"}
        cells = Path(self.tmp.name) / "cells.json"
        cells.write_text(json.dumps({str(k): v for k, v in texts.items()}), encoding="utf-8")
        self.numbers_setup({70: "4,370 |", 100: "| 200"})
        doc = heocr.extract(scanned_pdf(scan(LEVELS)), tesseract=FAKE, check_numbers="suspect")
        (table,) = [b for b in doc.blocks if b.kind == "table"]
        amount = table.cells[1][2]
        self.assertEqual(amount.text, "4,370")
        self.assertEqual(amount.flags, ["number_read_by_number_model"])
        self.assertEqual([r["text"] for r in amount.readings], ["סז5,.?", "4,370"])
        self.assertEqual(table.cells[2][2].text, "200")  # the readings agree once the ruling is dropped
        self.assertEqual(table.cells[2][2].readings, None)

    def test_a_well_formed_date_or_amount_is_taken_at_a_lower_confidence(self) -> None:
        # set C: heb read "14.09.2023" as "₪11.22"; eng read it right, at confidence 33.
        for second, taken in (("14.09.2023", True), ("1,312,200", True), ("1409", False), ("14.09.2023 5", False)):
            with self.subTest(second):
                texts = {**TEXTS, 70: "₪11.22"}
                cells = Path(self.tmp.name) / "cells.json"
                cells.write_text(json.dumps({str(k): v for k, v in texts.items()}), encoding="utf-8")
                self.numbers_setup({70: second, 100: "200"})
                with mock.patch.dict(os.environ, {"FAKE_CELLS_CONF": "40.0"}):
                    doc = heocr.extract(scanned_pdf(scan(LEVELS)), tesseract=FAKE, check_numbers="suspect")
                (table,) = [b for b in doc.blocks if b.kind == "table"]
                self.assertEqual(table.cells[1][2].text, second if taken else "₪11.22")

    def unconfirmed_case(self, heb: str, eng: str, heb_conf: str, eng_conf: str):
        texts = {**TEXTS, 70: heb}
        cells = Path(self.tmp.name) / "cells.json"
        cells.write_text(json.dumps({str(k): v for k, v in texts.items()}), encoding="utf-8")
        self.numbers_setup({70: eng, 100: "200"})
        with mock.patch.dict(os.environ, {"FAKE_CELLS_CONF": eng_conf, "FAKE_CELLS_CONF_HEB": heb_conf}):
            doc = heocr.extract(scanned_pdf(scan(LEVELS)), tesseract=FAKE, check_numbers="suspect")
        (table,) = [b for b in doc.blocks if b.kind == "table"]
        return doc, table.cells[1][2]

    def half_case(self, heb: str, eng: str | None, half: str, half_conf: str = "60.0", eng_conf: str = "40.0", **options):
        """Cell 70 read by heb as ``heb``, by the number model as ``eng`` at full resolution and ``half`` at half."""
        texts = {**TEXTS, 70: heb}
        cells = Path(self.tmp.name) / "cells.json"
        cells.write_text(json.dumps({str(k): v for k, v in texts.items()}), encoding="utf-8")
        self.numbers_setup({70: eng or "", 100: "200"})
        halves = Path(self.tmp.name) / "cells_half.json"
        halves.write_text(json.dumps({"70": half, "100": "200"}), encoding="utf-8")
        env = {"FAKE_CELLS_ENG_HALF": str(halves), "FAKE_CELLS_CONF": eng_conf, "FAKE_CELLS_CONF_HALF": half_conf, "FAKE_CELLS_CONF_HEB": "60.0"}
        with mock.patch.dict(os.environ, env):
            doc = heocr.extract(scanned_pdf(scan(LEVELS)), tesseract=FAKE, check_numbers="suspect", **options)
        (table,) = [b for b in doc.blocks if b.kind == "table"]
        return doc, table.cells[1][2]

    def test_a_number_cell_takes_its_half_resolution_reading_on_its_own_evidence(self) -> None:
        # set C pdf_t5_table*: heb read a date as a lone letter, and eng at 300 dpi as noise; at half
        # resolution eng reads it whole. A whole date or grouped amount is taken on its form.
        doc, cell = self.half_case("ו", None, "17.12.2025")
        self.assertEqual(cell.text, "17.12.2025")
        self.assertIn("number_read_at_half_resolution", cell.flags)
        self.assertEqual(cell.readings[-1]["text"], "17.12.2025")
        self.assertEqual(heocr.validate(doc.to_dict()), [])
        # A plain number is taken when the full-resolution reading agrees, or when it is confident.
        doc, cell = self.half_case("92", "52", "52")
        self.assertEqual(cell.text, "52")
        doc, cell = self.half_case("92", "32", "52", half_conf="90.0")
        self.assertEqual(cell.text, "52")

    @unittest.skipUnless(importlib.util.find_spec("onnxruntime"), "needs the optional heocr[crnn] runtime")
    def test_the_line_readers_figure_is_doubted_but_not_replaced(self) -> None:
        # A lone "1" in a tall cell: the line reader read it, and the number model said "4", surely, at half size or at both.
        from tests.test_crnn_cells import many_from_one

        def cell(eng, line="1"):
            with mock.patch("heocr.ocr.crnn.CrnnReader") as constructor:
                reader = many_from_one(constructor.return_value)
                reader.recognize.return_value, reader.version, reader.sha256 = line, "onnxruntime test", "0" * 64
                return self.half_case("7", eng, "4", half_conf="95.0", eng_conf="95.0",
                                      crnn_model="local.onnx", crnn_sha256="0" * 64)[1]

        agreed = cell("1")
        self.assertEqual(agreed.text, "1")
        self.assertNotIn("number_read_at_half_resolution", agreed.flags)
        doubted = cell("4")
        self.assertEqual(doubted.text, "1")
        self.assertIn("number_disagreement", doubted.flags)
        self.assertEqual([reading["text"] for reading in doubted.readings][:2], ["1", "4"])
        self.assertEqual(cell("4", line="ו").text, "4")  # with no figure of its own, it is still helped

    def test_an_unsupported_half_resolution_reading_is_not_taken(self) -> None:
        doc, cell = self.half_case("92", "32", "52", half_conf="60.0")
        self.assertNotEqual(cell.text, "52")
        self.assertNotIn("number_read_at_half_resolution", cell.flags)

    def test_a_text_cell_is_not_read_at_half_resolution(self) -> None:
        doc, cell = self.half_case("סכום כולל", None, "1994", half_conf="95.0")
        self.assertEqual(cell.text, "סכום כולל")
        with mock.patch("heocr.pdf.reader.CELL_HALF_READING", False):
            doc, cell = self.half_case("ו", None, "17.12.2025")
        self.assertEqual(cell.text, "ו")

    def test_a_garbled_cell_is_flagged_on_its_own(self) -> None:
        # set C pdf_t5_table: heb read "4,200" as "ססס,,1"; no number reading resolves it. The cell is
        # flagged and recorded unread whatever the other cells' readings, so its row is never lost silently.
        texts = {**TEXTS, 70: "ססס,,1"}
        cells = Path(self.tmp.name) / "cells.json"
        cells.write_text(json.dumps({str(k): v for k, v in texts.items()}), encoding="utf-8")
        doc = heocr.extract(scanned_pdf(scan(LEVELS)), tesseract=FAKE)
        (table,) = [b for b in doc.blocks if b.kind == "table"]
        self.assertIn("table_cell_garbled", table.cells[1][2].flags)
        (entry,) = [u for u in doc.unread if u.reason == "table_cell_garbled"]
        self.assertEqual((entry.scope, entry.page, len(entry.bbox)), ("block", 0, 4))
        self.assertFalse([c for row in table.cells for c in row if c is not table.cells[1][2] and "table_cell_garbled" in (c.flags or [])])
        self.assertEqual(heocr.validate(doc.to_dict()), [])

    def test_a_faint_row_is_read_or_flagged(self) -> None:
        # set C pdf_t5_table_faint: a row printed in grey 165-196, lighter than the ink test's level, read
        # as three empty cells with no flag. Its cells are read with their contrast stretched, flagged
        # faint_ink_read; when OCR finds nothing, the row is recorded as ink unread.
        doc = heocr.extract(scanned_pdf(scan([[40, 50, 60], [70, 80, 90], [185, 185, 185]])), tesseract=FAKE)
        (table,) = [b for b in doc.blocks if b.kind == "table"]
        faint = table.cells[2]
        self.assertTrue(all("faint_ink_read" in (c.flags or []) for c in faint))
        self.assertTrue([u for u in doc.unread if u.reason == "table_row_ink_unread"])

    def test_faint_ink_is_told_from_blank_paper(self) -> None:
        from PIL import Image, ImageDraw

        from heocr.pdf.ocrtables import cell_has_faint_ink, cell_has_ink

        blank = Image.new("L", (200, 60), 245)
        faint = blank.copy()
        ImageDraw.Draw(faint).rectangle([20, 20, 180, 40], fill=185)
        self.assertFalse(cell_has_ink(faint))
        self.assertTrue(cell_has_faint_ink(faint))
        self.assertFalse(cell_has_faint_ink(blank))

    def test_a_half_resolution_reading_that_agrees_confirms_the_cell(self) -> None:
        # set C: of the cells flagged unconfirmed after the half-resolution reading, two in three were read
        # right. When that third reading agrees with the cell's text, the cell is not flagged (every such
        # cell was right); when it differs, the flag stays.
        doc, cell = self.half_case("752.25", "1409", "752.25")
        self.assertEqual(cell.text, "752.25")
        self.assertNotIn("table_cell_unconfirmed", cell.flags)
        self.assertFalse([u for u in doc.unread if u.reason == "table_cell_unconfirmed"])
        doc, cell = self.half_case("752.25", "1409", "52")
        self.assertIn("table_cell_unconfirmed", cell.flags)

    def test_a_cell_with_no_digit_in_a_column_of_numbers_is_flagged(self) -> None:
        # set C pdf_t5_table: heb read "4,370" as "סזכ,./" in a column of amounts; nothing else flagged
        # the page, so the row was lost silently. Such a cell is flagged on its own (a header is not).
        from types import SimpleNamespace

        from heocr.contract import Cell
        from heocr.pdf.reader import _flag_cells_out_of_column

        texts = [["פריט", "סכום"], ["ציוד", "1,200"], ["שירות", "סזכ,./"], ["ייעוץ", "3,450"], ["ליווי", "980"]]
        rows = [[Cell(a), Cell(b)] for a, b in texts]
        grid = SimpleNamespace(rows=[[{"col": 1, "box": [10, 20 * r, 50, 20 * r + 18], "placeholder": False},
                                      {"col": 0, "box": [60, 20 * r, 120, 20 * r + 18], "placeholder": False}] for r in range(len(texts))],
                               bbox=[10, 0, 120, 100])
        doc = SimpleNamespace(_rtl=True, unread=[])
        _flag_cells_out_of_column(doc, 0, grid, rows, (0.0, 0.0))
        flagged = [(r, c) for r, row in enumerate(rows) for c, cell in enumerate(row) if "table_cell_not_a_number" in (cell.flags or [])]
        self.assertEqual(flagged, [(2, 1)])
        (entry,) = doc.unread
        self.assertEqual((entry.reason, entry.scope, entry.bbox), ("table_cell_not_a_number", "block", [60, 40, 120, 58]))  # the cell's own box (row 2, second in reading order)

    def test_a_horizontal_merge_does_not_shift_numeric_column_checks(self) -> None:
        from types import SimpleNamespace

        from heocr.contract import Cell
        from heocr.pdf.reader import _flag_cells_out_of_column

        rows = [
            [Cell("פריט"), Cell("סוג"), Cell("כמות")],
            [Cell("עט לסימון", colspan=2), Cell("13")],
            [Cell("דף"), Cell("נייר"), Cell("24")],
            [Cell("סרגל קטן", colspan=2), Cell("תש")],
            [Cell("מחברת קטנה", colspan=2), Cell("35")],
        ]
        grid_rows = []
        for r, row in enumerate(rows):
            right = 3
            boxes = []
            for cell in row:
                left = right - cell.colspan
                boxes.append({"col": left, "box": [30 * left, 20 * r, 30 * right, 20 * r + 18]})
                right = left
            grid_rows.append(boxes[::-1])
        grid = SimpleNamespace(rows=grid_rows, bbox=[0, 0, 90, 98])
        doc = SimpleNamespace(_rtl=True, unread=[])

        _flag_cells_out_of_column(doc, 0, grid, rows, (0.0, 0.0))

        self.assertNotIn("table_cell_not_a_number", rows[2][1].flags or [])
        self.assertIn("table_cell_not_a_number", rows[3][1].flags)
        (entry,) = doc.unread
        self.assertEqual(entry.bbox, [0, 60, 30, 78])

    def test_a_cell_whose_two_readings_differ_and_neither_is_confident_is_unconfirmed(self) -> None:
        doc, cell = self.unconfirmed_case("752.25", "1409", "60.0", "40.0")
        self.assertEqual(cell.text, "752.25")  # nothing chosen: the first reading stays
        self.assertIn("table_cell_unconfirmed", cell.flags)
        self.assertEqual([(r["model"], r["text"], r["confidence"]) for r in cell.readings], [("heb", "752.25", 60.0), ("eng", "1409", 40.0)])
        (entry,) = [u for u in doc.unread if u.reason == "table_cell_unconfirmed"]
        self.assertEqual((entry.scope, entry.page), ("block", 0))
        self.assertEqual(entry.detail, "row 1, column 2: two readings differ and neither is confident")
        self.assertEqual(len(entry.bbox), 4)
        self.assertEqual(heocr.validate(doc.to_dict()), [])

    def test_a_confident_reading_or_agreeing_readings_are_not_unconfirmed(self) -> None:
        for heb, eng, heb_conf, eng_conf in (("752.25", "1409", "90.0", "40.0"), ("752.25", "752.25", "60.0", "40.0"),
                                             ("12׳", "12'", "60.0", "40.0")):
            with self.subTest(heb=heb, eng=eng, heb_conf=heb_conf):
                doc, cell = self.unconfirmed_case(heb, eng, heb_conf, eng_conf)
                self.assertNotIn("table_cell_unconfirmed", cell.flags)
                self.assertFalse([u for u in doc.unread if u.reason == "table_cell_unconfirmed"])

    def test_a_cell_with_a_hebrew_word_is_not_numeric(self) -> None:
        texts = {**TEXTS, 70: "סכום 5"}
        cells = Path(self.tmp.name) / "cells.json"
        cells.write_text(json.dumps({str(k): v for k, v in texts.items()}), encoding="utf-8")
        self.numbers_setup({70: "5", 100: "200"})
        doc = heocr.extract(scanned_pdf(scan(LEVELS)), tesseract=FAKE)
        (table,) = [b for b in doc.blocks if b.kind == "table"]
        self.assertEqual(table.cells[1][2].text, "סכום 5")
        self.assertNotIn("number_read_by_number_model", table.cells[1][2].flags)

    def test_a_cell_with_words_is_only_compared(self) -> None:
        texts = {**TEXTS, 70: "סך 100"}
        cells = Path(self.tmp.name) / "cells.json"
        cells.write_text(json.dumps({str(k): v for k, v in texts.items()}), encoding="utf-8")
        self.numbers_setup({70: "XXX 300", 100: "200"})
        doc = heocr.extract(scanned_pdf(scan(LEVELS)), tesseract=FAKE, check_numbers="suspect")
        (table,) = [b for b in doc.blocks if b.kind == "table"]
        cell = table.cells[1][2]
        self.assertEqual(cell.text, "סך 100")  # never resolved by a guess
        self.assertEqual(cell.flags, ["number_disagreement"])
        self.assertIn("number_disagreement", table.flags)

    def test_no_second_reading_when_number_checks_are_off(self) -> None:
        self.numbers_setup({70: "999", 100: "999"})
        doc = heocr.extract(scanned_pdf(scan(LEVELS)), tesseract=FAKE, check_numbers=False)
        (table,) = [b for b in doc.blocks if b.kind == "table"]
        self.assertEqual(table.cells[1][2].text, "100")
        self.assertIsNone(table.checks)


class ImageRulingsTest(unittest.TestCase):
    def test_a_cell_crop_keeps_letters_whole_and_the_lines_out(self) -> None:
        from PIL import Image, ImageDraw

        from heocr.pdf.ocrtables import cell_crop, cell_window

        scale, box = 4.0, (10.0, 10.0, 60.0, 30.0)  # the crop is 48..232 by 48..112 pixels
        page = Image.new("L", (280, 160), 255)
        draw = ImageDraw.Draw(page)
        for line in ((38, 38, 242, 42), (38, 118, 242, 122), (38, 38, 42, 122), (238, 38, 242, 122)):
            draw.rectangle(line, fill=0)
        self.assertEqual(cell_window(page, box, scale, whole=True), (48, 48, 232, 112))
        draw.rectangle((100, 80, 104, 114), fill=0)  # the tail of a letter
        self.assertEqual(cell_window(page, box, scale), (48, 48, 232, 112))
        self.assertEqual(cell_window(page, box, scale, whole=True), (48, 48, 232, 116))
        draw.rectangle((140, 45, 144, 70), fill=0)  # one that rises
        draw.rectangle((200, 60, 234, 64), fill=0)  # one at the side
        draw.rectangle((45, 90, 80, 94), fill=0)
        self.assertEqual(cell_window(page, box, scale, whole=True), (44, 44, 236, 116))
        draw.rectangle((160, 80, 164, 121), fill=0)  # one that touches the cell's line, which stays out
        self.assertEqual(cell_window(page, box, scale, whole=True), (44, 44, 236, 118))
        self.assertEqual(cell_crop(page, box, scale, whole=True).size, (192, 74))
        draw.rectangle((48, 108, 231, 113), fill=0)  # an underline on the crop's edge is no letter
        self.assertEqual(cell_window(page, box, scale, whole=True)[3], 112)

    def test_a_table_line_inside_a_cell_crop_is_no_letter(self) -> None:
        from PIL import Image, ImageDraw

        from heocr.pdf.ocrtables import cell_window

        page = Image.new("L", (400, 400), 255)
        draw = ImageDraw.Draw(page)
        draw.line((60, 10, 66, 390), fill=0, width=3)  # the cell's side, leaning into the crop
        box, inside = (12.0, 20.0, 60.0, 80.0), (56, 88, 232, 312)
        self.assertEqual(cell_window(page, box, 4.0), inside)
        self.assertEqual(cell_window(page, box, 4.0, whole=True), inside)
        draw.rectangle((150, 290, 154, 315), fill=0)
        self.assertEqual(cell_window(page, box, 4.0, whole=True), (56, 88, 232, 317))

    def test_figures_in_low_rows_are_whole(self) -> None:
        from PIL import Image, ImageDraw

        from heocr.pdf.ocrtables import cell_window

        page = Image.new("L", (240, 200), 255)
        draw = ImageDraw.Draw(page)
        for y in range(20, 181, 32):  # rows of 8 points at 4 pixels a point
            draw.rectangle((20, y - 1, 220, y + 1), fill=0)
        for x in (20, 220):
            draw.rectangle((x - 1, 20, x + 1, 180), fill=0)
        for y in range(20, 180, 32):
            for x in (180, 194, 208):  # figures as high as the row lets them be, the last one close to the table's side
                draw.rectangle((x, y + 5, x + 7, y + 27), outline=0, width=3)
        for row in range(5):
            top = 5.0 + 8 * row
            left, up, right, down = cell_window(page, (5.0, top, 55.0, top + 8), 4.0, whole=True)
            with self.subTest(row=row):
                self.assertEqual((left, right), (28, 217))
                self.assertEqual((up - 4 * top, down - 4 * top), (4, 29))
        # A side of the table inside the crop goes on to the row's line: it widens nothing.
        draw.rectangle((100, 20, 102, 180), fill=0)
        bare = Image.new("L", page.size, 255)
        bare.paste(page.crop((0, 0, 170, 200)))
        self.assertEqual(cell_window(bare, (5.0, 13.0, 55.0, 21.0), 4.0, whole=True), cell_window(bare, (5.0, 13.0, 55.0, 21.0), 4.0))

    def test_dotted_dividers_in_a_cell_crop_are_no_letters(self) -> None:
        from PIL import Image, ImageDraw

        from heocr.pdf.ocrtables import cell_window

        page = Image.new("L", (400, 400), 255)
        draw = ImageDraw.Draw(page)
        for x, start in ((100, 0), (180, 3)):  # the dots of the two do not stand side by side
            for y in range(start, 400, 7):
                draw.rectangle((x + y % 2, y, x + 2 + y % 2, y + 3), fill=0)
        box = (12.0, 20.0, 60.0, 60.0)
        self.assertEqual(cell_window(page, box, 4.0, whole=True), cell_window(page, box, 4.0))

    def test_the_sides_of_a_small_box_are_no_letters(self) -> None:
        from PIL import Image, ImageDraw

        from heocr.pdf.ocrtables import cell_window
        from heocr.pdf.reader import _cell_to_read

        page = Image.new("L", (200, 200), 255)
        draw = ImageDraw.Draw(page)
        box = (10.0, 10.0, 24.0, 24.0)  # 14 points: its sides are shorter than a long line
        for line in ((40, 40, 96, 42), (40, 94, 96, 96), (48, 40, 50, 96), (94, 40, 96, 96)):
            draw.rectangle(line, fill=0)
        self.assertEqual(cell_window(page, box, 4.0, whole=True), cell_window(page, box, 4.0))
        draw.rectangle((66, 60, 69, 90), fill=0)
        self.assertEqual(cell_window(page, box, 4.0, whole=True), (48, 48, 88, 92))
        blank = Image.new("L", (400, 400), 255)
        ImageDraw.Draw(blank).rectangle((100, 311, 102, 316), fill=0)  # a speck on the edge writes nothing in a cell
        self.assertIsNone(_cell_to_read(blank, (12.0, 20.0, 60.0, 80.0), 4.0, ())[0])

    def test_isolated_cell_crop_keeps_faint_marks_and_adds_paper_margin(self) -> None:
        from PIL import Image, ImageDraw

        from heocr.pdf.ocrtables import isolated_cell_text

        cell = Image.new("L", (180, 72), 230)
        draw = ImageDraw.Draw(cell)
        draw.rectangle((62, 22, 89, 41), fill=40)
        draw.rectangle((91, 38, 97, 41), fill=175)
        crop = isolated_cell_text(cell, 0.5)
        self.assertEqual(crop.size, (34, 26))
        self.assertEqual(crop.getpixel((0, 0)), 230)

    def test_a_single_long_rule_beyond_a_complete_grid_keeps_the_table(self) -> None:
        from PIL import ImageDraw

        from heocr.pdf.ocrtables import tables_in

        image = scan(LEVELS)
        ImageDraw.Draw(image).line((px(XS[0]), px(YS[-1]), px(XS[0]), px(YS[-1] + 70)), width=3, fill=0)
        (table,) = tables_in(image, DPI / 72)
        self.assertEqual([len(row) for row in table.rows], [3, 3, 3])

    def test_a_supported_narrow_column_keeps_its_cells(self) -> None:
        from PIL import Image, ImageDraw

        from heocr.pdf.ocrtables import tables_in

        image = Image.new("L", (330, 180), 255)
        draw = ImageDraw.Draw(image)
        for y in (20, 85, 150):
            draw.line((20, y, 300, y), fill=0)
        for x in (20, 34, 167, 300):
            draw.line((x, 20, x, 150), fill=0)

        (table,) = tables_in(image, 1)
        self.assertEqual([len(row) for row in table.rows], [3, 3])
        self.assertEqual(table.xs, [20, 34, 167, 300])

    def open_grid(self, *, uneven=False, deep=False):
        """Five columns by eight rows, without a closing line at the right and with a first row cut off at the top."""
        from PIL import Image, ImageDraw

        image = Image.new("L", (400, 400), 255)
        draw = ImageDraw.Draw(image)
        top = 20 if deep else 70
        for k in range(8):
            draw.line((20, 100 + 30 * k, (330 + 6 * k) if uneven else 360, 100 + 30 * k), fill=0)
        for x in (20, 90, 160, 230, 300):
            draw.line((x, top, x, 310), fill=0)
        return image

    def test_an_outer_column_and_row_without_a_closing_line_belong_to_the_table(self) -> None:
        from heocr.pdf.ocrtables import tables_in

        (table,) = tables_in(self.open_grid(), 1)
        self.assertEqual([round(v, -1) for v in table.bbox], [20, 70, 360, 310])
        self.assertEqual([len(row) for row in table.rows], [5] * 8)
        self.assertIn("table_open_sides_closed", table.flags)

    def test_a_dark_box_with_white_letters_is_no_table(self) -> None:
        from PIL import Image, ImageDraw

        from heocr.pdf.ocrtables import tables_in

        image = Image.new("L", (400, 300), 255)
        draw = ImageDraw.Draw(image)
        draw.rectangle((40, 60, 340, 240), fill=70)
        for y in (90, 130, 170, 210):
            for x in range(60, 340, 70):
                draw.rectangle((x, y, x + 40, y + 14), fill=255)
        self.assertEqual(tables_in(image, 1), [])

    def test_the_broken_lines_of_a_black_and_white_scan_make_a_table(self) -> None:
        from PIL import ImageDraw

        from heocr.pdf.ocrtables import tables_in

        for paper, found in ((255, 1), (210, 0)):  # on a grey page a line with holes may be anything
            image = self.open_grid().point(lambda v: paper if v else 0)
            draw = ImageDraw.Draw(image)
            for x in range(14, 400, 12):
                draw.line((x, 0, x, 399), fill=paper)
            for y in range(6, 400, 12):
                draw.line((0, y, 399, y), fill=paper)
            self.assertEqual(len(tables_in(image, 1)), found)

    def test_rulings_that_end_at_different_places_or_leave_room_for_rows_close_nothing(self) -> None:
        from heocr.pdf.ocrtables import tables_in

        self.assertEqual(tables_in(self.open_grid(uneven=True), 1), [])
        self.assertEqual(tables_in(self.open_grid(deep=True), 1), [])

    def test_long_strokes_crossing_in_a_tiny_area_do_not_make_a_table(self) -> None:
        from PIL import Image, ImageDraw

        from heocr.pdf.ocrtables import tables_in

        image = Image.new("L", (300, 200), 255)
        draw = ImageDraw.Draw(image)
        # A crosshatch: every stroke is long, but only a 20 × 20 pt patch is enclosed.
        for k in (20, 30, 40):
            draw.line((0, k, 60, k), fill=0)
            draw.line((k, 0, k, 60), fill=0)
        for y in (100, 130, 160):
            draw.line((100, y, 200, y), fill=0)
        for x in (100, 150, 200):
            draw.line((x, 100, x, 160), fill=0)

        (table,) = tables_in(image, 1)
        self.assertEqual(table.bbox, [100, 100, 200, 160])

    def test_underlines_and_text_strokes_are_not_rulings(self) -> None:
        from PIL import Image, ImageDraw

        from heocr.pdf.ocrtables import image_rulings

        image = Image.new("L", (px(595), px(842)), 255)
        draw = ImageDraw.Draw(image)
        draw.rectangle([px(100), px(100), px(130), px(102)], fill=0)  # a 30 pt underline: too short
        for k in range(20):  # a block of "letters": short strokes
            draw.rectangle([px(100 + k * 8), px(200), px(104 + k * 8), px(212)], fill=0)
        horizontal, vertical = image_rulings(image, DPI / 72)
        self.assertEqual((horizontal, vertical), ([], []))



def grainy_paper(seed: int = 3):
    """Invented scan paper: grey 236 with fine grain, through JPEG at quality 40, at 150 dpi.

    Rendered at 300 dpi, JPEG's ringing around the grain becomes short bars a few pixels long, and
    Tesseract's global threshold reads them as strokes. This is the paper of the gate's synthetic
    T4 page, made from scratch.
    """
    import io
    import random

    from PIL import Image

    rng = random.Random(seed)
    paper = Image.new("L", (px(595), px(842)))
    paper.putdata([max(0, min(255, round(rng.gauss(236, 3)))) for _ in range(paper.size[0] * paper.size[1])])
    buffer = io.BytesIO()
    paper.save(buffer, "JPEG", quality=40)
    buffer.seek(0)
    return Image.open(buffer).convert("L")


def tesseract_with_heb() -> bool:
    """Whether a real Tesseract with ``heb`` is installed (the same lookup heocr itself makes)."""
    if not shutil.which("tesseract") and not os.environ.get("HEOCR_TESSERACT"):
        return False
    from heocr.ocr.tesseract import OcrUnavailable, Tesseract

    try:
        Tesseract.find(lang="heb")
    except OcrUnavailable:
        return False
    return True


@unittest.skipUnless(tesseract_with_heb(), "needs Tesseract with heb installed")
class GrainyPaperTest(unittest.TestCase):
    """Real Tesseract on invented grainy paper around a small ruled table (the T4 noise report)."""

    def test_bare_grainy_paper_is_noise_to_tesseract(self) -> None:
        # The hazard itself: without the skip, the rest of such a page is read as hundreds of characters.
        from PIL import Image

        from heocr.ocr.tesseract import Tesseract

        rendered = grainy_paper().resize((px(595) * 2, px(842) * 2), Image.BILINEAR)
        result = Tesseract.find().recognize(rendered, dpi=300)
        self.assertGreater(sum(len(line.text) for line in result.lines), 300)

    def test_a_table_on_grainy_paper_adds_no_noise(self) -> None:
        from PIL import Image

        paper, table = grainy_paper(), scan(LEVELS)
        page = Image.composite(table, paper, table.point(lambda v: 255 if v < 255 else 0))
        doc = heocr.extract(scanned_pdf(page))
        outside = "".join(b.text or "" for b in doc.blocks if b.kind != "table")
        self.assertEqual(len(outside), 0, "text read from bare paper outside the table")
        self.assertIn("ocr_rest_blank", doc.pages[0].flags)


if __name__ == "__main__":
    unittest.main()
