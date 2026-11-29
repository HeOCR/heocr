"""A MediaBox or CropBox inherited from the page tree is the page's box, as if written on the page.

PDF lets a page leave these out and take them from its /Pages parent. Invented text only."""

import unittest
from unittest import mock

from PIL import Image, ImageDraw

import heocr
from heocr.ocr.tesseract import OcrResult
from heocr.pdf.frame import frame_of, visible_box
from heocr.pdf.reader import _render
from tests.synth.pdf import PdfPage, TextLine, lines_block, make_pdf

LINES = ["שורה עליונה של עמוד בדוי", "שורה שנייה סמוך לראש העמוד", "שורה באמצע העמוד", "שורה בתחתית העמוד"]
HEIGHTS = [820.0, 800.0, 420.0, 40.0]  # two above 792, the height of the default box


def a4(**options):
    lines = [TextLine(text, 545.0, y) for text, y in zip(LINES, HEIGHTS)]
    return PdfPage(lines=lines, **options)


def table_page(**options):
    xs, ys = [100.0, 300.0, 500.0], [830.0, 800.0, 770.0]
    rules = [(xs[0], y, xs[-1], y) for y in ys] + [(x, ys[0], x, ys[-1]) for x in xs]
    lines = [TextLine(text, xs[c + 1] - 8, ys[r] - 20) for r, row in enumerate([["סכום", "שם"], ["100", "ספק"]])
             for c, text in enumerate(row)]
    return PdfPage(lines=lines + lines_block(["פסקה מתחת לטבלה"], top=700), rules=rules, **options)


def read(*pages):
    doc = heocr.extract(make_pdf(list(pages)), ocr=False)
    assert heocr.validate(doc.to_dict()) == []
    return doc


def what_was_read(doc):
    record = doc.to_dict()
    return record["pages"], record["blocks"], record["unread"], record["flags"]


def loaded(*pages):
    import pypdfium2

    return pypdfium2.PdfDocument(make_pdf(list(pages)))


class InheritedBoxTest(unittest.TestCase):
    def assert_same_as_on_the_page(self, page, inherit, **options):
        on_page = read(page(**options))
        inherited = read(page(inherit=inherit, **options))
        self.assertEqual(what_was_read(inherited), what_was_read(on_page))
        return inherited

    def test_the_fixture_inherits(self):
        data = make_pdf([a4(inherit=("MediaBox",))])
        self.assertEqual(data.count(b"/MediaBox"), 1)
        page = loaded(a4(inherit=("MediaBox",)))[0]
        self.assertEqual(tuple(round(v) for v in page.get_mediabox()), (0, 0, 612, 792))  # the raw call's default

    def test_an_inherited_media_box_keeps_every_line(self):
        doc = self.assert_same_as_on_the_page(a4, ("MediaBox",))
        self.assertEqual((doc.pages[0].width, doc.pages[0].height), (595.0, 842.0))
        for line in LINES:
            self.assertIn(line, doc.text)
        self.assertNotIn("text_outside_page", doc.pages[0].flags)

    def test_a_large_page_and_a_negative_origin(self):
        self.assert_same_as_on_the_page(a4, ("MediaBox",), width=842.0, height=1191.0)
        self.assert_same_as_on_the_page(a4, ("MediaBox",), origin=(-612.0, -30.0))

    def test_an_inherited_crop_box_with_or_without_its_own_media_box(self):
        for inherit in (("CropBox",), ("MediaBox", "CropBox")):
            with self.subTest(inherit=inherit):
                doc = self.assert_same_as_on_the_page(a4, inherit, crop=(40.0, 100.0, 560.0, 830.0))
                self.assertEqual((doc.pages[0].width, doc.pages[0].height), (520.0, 730.0))
                self.assertIn("text_outside_page", doc.pages[0].flags)  # the line at 40 is cropped off

    def test_rotated_pages_both_turned_and_sideways(self):
        for angle in (90, 180, 270):
            for how in ("turn", "rotate"):
                with self.subTest(angle=angle, how=how):
                    self.assert_same_as_on_the_page(a4, ("MediaBox",), **{how: angle})
                    self.assert_same_as_on_the_page(a4, ("MediaBox", "CropBox"), crop=(40.0, 20.0, 560.0, 835.0), **{how: angle})

    def test_a_ruled_table_above_the_default_box(self):
        doc = self.assert_same_as_on_the_page(table_page, ("MediaBox",))
        (table,) = [b for b in doc.blocks if b.kind == "table"]
        self.assertAlmostEqual(table.bbox[1], 842 - 830, delta=0.05)

    def test_a_page_with_its_own_box_overrides_the_inherited_one(self):
        pages = [a4(inherit=("MediaBox",)), a4(width=842.0, height=1191.0), a4(inherit=("MediaBox",))]
        doc = read(*pages)
        self.assertEqual([(p.width, p.height) for p in doc.pages], [(595.0, 842.0), (842.0, 1191.0), (595.0, 842.0)])
        self.assertEqual(what_was_read(doc), what_was_read(read(a4(), a4(width=842.0, height=1191.0), a4())))

    def test_a_crop_box_wholly_outside_shows_the_media_box(self):
        # pdfium gives such a page no size and cannot render it.
        whole = what_was_read(read(a4()))
        for inherit in ((), ("MediaBox",), ("MediaBox", "CropBox")):
            with self.subTest(inherit=inherit):
                doc = read(a4(crop=(700.0, 900.0, 800.0, 1000.0), inherit=inherit))
                self.assertEqual(what_was_read(doc), whole)

    def test_a_scanned_page_whose_crop_box_shows_nothing_is_read_not_raised(self):
        picture = Image.new("L", (600, 840), 255)
        ImageDraw.Draw(picture).rectangle((100, 100, 500, 130), fill=0)
        scan = PdfPage(rasters=[(0, 0, 595, 842, picture)], crop=(700.0, 900.0, 800.0, 1000.0))
        sizes = []

        def answer(image, *args, **kwargs):
            sizes.append(image.size)
            return OcrResult([])

        engine = mock.Mock(lang="heb", psm=3, version="tesseract invented", route=None, failures=0)
        engine.recognize.side_effect = answer
        with mock.patch("heocr.pdf.reader.engine_for", return_value=engine), \
             mock.patch("heocr.pdf.reader.number_engine_for", return_value=None):
            doc = heocr.extract(make_pdf([scan]), check_numbers=False)
        self.assertEqual(heocr.validate(doc.to_dict()), [])
        self.assertEqual((doc.pages[0].width, doc.pages[0].height, doc.pages[0].page_class), (595.0, 842.0, "T5"))
        self.assertAlmostEqual(sizes[0][0] / sizes[0][1], 595 / 842, delta=0.01)  # OCR saw the whole sheet

    def test_a_page_with_no_text_keeps_its_size_when_its_crop_box_shows_nothing(self):
        doc = read(PdfPage(crop=(700.0, 900.0, 800.0, 1000.0)))
        self.assertEqual((doc.pages[0].width, doc.pages[0].height), (595.0, 842.0))

    def test_the_render_is_the_frame_the_layer_is_read_in(self):
        cases = [dict(inherit=("MediaBox",)), dict(inherit=("CropBox",), crop=(40.0, 100.0, 560.0, 830.0)),
                 dict(inherit=("MediaBox",), rotate=90), dict(inherit=("MediaBox",), turn=270),
                 dict(crop=(700.0, 900.0, 800.0, 1000.0))]
        for options in cases:
            with self.subTest(**options):
                page = loaded(a4(**options))[0]
                frame = frame_of(page)
                image, scale = _render(page, frame)
                self.assertAlmostEqual(image.width, frame.width * scale, delta=1.5)
                self.assertAlmostEqual(image.height, frame.height * scale, delta=1.5)

    def test_the_visible_box_is_in_user_space(self):
        page = loaded(a4(origin=(-612.0, 0.0), inherit=("MediaBox",)))[0]
        self.assertEqual(tuple(round(v) for v in visible_box(page)), (-612, 0, -17, 842))


if __name__ == "__main__":
    unittest.main()
