"""PDF pages whose stated size cannot be right, and pages that cannot be rendered (heocr.pdf.pagesize, heocr.pdf.reader): made
pages, invented text only."""

import unittest
from io import BytesIO
from unittest import mock

import pypdfium2 as pdfium
from PIL import Image, ImageDraw

import heocr
from heocr.ocr.tesseract import OcrLine, OcrResult, OcrWord
from heocr.pdf import reader
from heocr.pdf.pagesize import MAX_RENDER_SIDE, correct_sizes, plausible_dpi, render_scale
from tests.synth.pdf import PdfPage, lines_block, make_pdf

SHEET = 1654, 2339  # pixels of an A4 sheet at 200 dpi


def scan(size=SHEET):
    page = Image.new("L", size, 255)
    for k in range(6):
        ImageDraw.Draw(page).rectangle((size[0] // 8, size[1] * (k + 2) // 12, size[0] * 7 // 8, size[1] * (k + 2) // 12 + size[1] // 80), fill=0)
    return page


def page_at(dpi: float, size=SHEET, **options) -> PdfPage:
    width, height = size[0] * 72 / dpi, size[1] * 72 / dpi
    return PdfPage(width=width, height=height, rasters=[(0, 0, width, height, scan(size))], **options)


class Engine:
    """Reads every image as one line across its upper part, and keeps the sizes it was given."""

    lang, psm, failures, version = "heb", 3, 0, "made up"

    def __init__(self):
        self.asked = []

    def recognize(self, image, dpi=300, psm=None, thresholding=None):
        self.asked.append((image.size, dpi))
        box = [image.width // 8, image.height // 6, image.width * 7 // 8, image.height // 6 + image.height // 80]
        return OcrResult([OcrLine("שורה", box, [95.0], words=[OcrWord("שורה", box, 95.0)])])


class SizesTest(unittest.TestCase):
    def sizes(self, *pages):
        pdf = pdfium.PdfDocument(make_pdf(list(pages)))
        self.addCleanup(pdf.close)
        return correct_sizes(pdf, len(pdf)), [pdf.get_page_size(k) for k in range(len(pdf))], pdf

    def assertSheet(self, size, wide=False):
        for value, right in zip(size, (842, 595) if wide else (595, 842)):
            self.assertAlmostEqual(value, right, delta=1.5)

    def test_a_scan_that_says_next_to_nothing_or_far_too_much(self):
        for dpi in (1, 2, 10, 10_000):
            with self.subTest(dpi=dpi):
                corrected, (size,), pdf = self.sizes(page_at(dpi))
                self.assertSheet(size)
                self.assertEqual(corrected[0]["dpi"], 200.0)
                self.assertAlmostEqual(corrected[0]["stated_size"][0], SHEET[0] * 72 / dpi, delta=0.1)
                ink = pdf[0].render(scale=1).to_pil().convert("L").point(lambda v: 255 if v < 128 else 0).getbbox()
                for value, right in zip(ink, (74, 140, 521, 498)):  # the picture still fills the page, the right way up
                    self.assertAlmostEqual(value, right, delta=4)

    def test_ordinary_pages_are_not_touched(self):
        for page in (page_at(72), page_at(200), page_at(1200), page_at(35, (290, 410)), PdfPage(lines=lines_block(["שלום"]))):
            corrected, (size,), _ = self.sizes(page)
            self.assertEqual(corrected, {})
            self.assertAlmostEqual(size[0], page.width, delta=0.1)

    def test_a_large_page_of_text_or_drawings_keeps_its_size(self):
        corrected, (size,), _ = self.sizes(PdfPage(width=20_000, height=15_000, lines=lines_block(["תוכנית"], right=19_000, top=14_000, size=300)))
        self.assertEqual((corrected, round(size[0])), ({}, 20_000))
        corrected, _, _ = self.sizes(PdfPage(width=20_000, height=15_000, rasters=[(0, 0, 4_000, 4_000, scan((400, 400)))]))
        self.assertEqual(corrected, {})

    def test_turned_pages_and_boxes_away_from_the_corner(self):
        corrected, (size,), _ = self.sizes(page_at(1, rotate=90))
        self.assertSheet(size, wide=True)
        corrected, (size,), pdf = self.sizes(page_at(1, origin=(5_000.0, -700.0)))
        self.assertSheet(size)
        self.assertLess(min(pdf[0].render(scale=1).to_pil().convert("L").tobytes()), 60)

    def test_the_plausible_resolution(self):
        self.assertEqual([plausible_dpi(v) for v in (1754, 2339, 3508)], [150.0, 200.0, 300.0])
        self.assertEqual(plausible_dpi(120), 300.0)  # no sheet at any usual resolution
        self.assertTrue(330 < plausible_dpi(4000) < 350)


class ReadingTest(unittest.TestCase):
    def extract(self, body, engine=None, **options):
        engine = engine or Engine()
        with mock.patch.object(reader, "engine_for", return_value=engine), mock.patch.object(reader, "number_engine_for", return_value=None):
            doc = heocr.extract(body, ocr_photo_pieces=False, ocr_try_turns=False, **options)
        self.assertEqual(heocr.validate(doc.to_dict()), [])
        return doc, engine

    def test_huge_and_tiny_scans_between_ordinary_pages(self):
        text = PdfPage(lines=lines_block(["שורה ראשונה של מכתב", "ושורה שנייה של אותו מכתב"]))
        doc, engine = self.extract(make_pdf([text, page_at(1), page_at(200), page_at(10_000), text]))
        self.assertEqual([p.route for p in doc.pages][1:4], ["ocr"] * 3)
        self.assertEqual(["page_size_corrected" in p.flags for p in doc.pages], [False, True, False, True, False])
        self.assertEqual(doc.pages[1].signals["page_size_corrected"]["dpi"], 200.0)
        for page in doc.pages:
            self.assertAlmostEqual(page.width, 595, delta=1.5)
        boxes = [next(b.bbox for b in doc.blocks if b.page == k) for k in (1, 2, 3)]
        for box in boxes:  # the same scan gives the same boxes, whatever size it states
            for value, right in zip(box, boxes[1]):
                self.assertAlmostEqual(value, right, delta=1.5)
        self.assertIn("שורה ראשונה", "".join(b.text for b in doc.blocks if b.page == 4))

    def test_a_page_of_no_size_and_image_files_of_no_resolution(self):
        flat = make_pdf([PdfPage(width=0, height=0, rasters=[(0, 0, 595, 842, scan())]), page_at(200)])
        doc, _ = self.extract(flat)
        self.assertEqual(len(doc.pages), 2)
        self.assertIn("שורה", "".join(b.text for b in doc.blocks if b.page == 1))
        for dpi in (0, 1, 10_000):
            with self.subTest(dpi=dpi):
                body = BytesIO()
                scan().save(body, "TIFF", dpi=(dpi, dpi))
                doc, _ = self.extract(body.getvalue())
                self.assertIn("dpi_assumed", doc.pages[0].flags)
                self.assertIn("שורה", doc.text)

    def test_a_large_page_with_text_and_a_picture_is_rendered_within_bounds(self):
        page = PdfPage(width=119_000, height=168_000, rasters=[(10_000, 10_000, 90_000, 60_000, scan((1600, 1100)))],
                       lines=lines_block(["כותרת של עמוד גדול", "ועוד שורה אחת"], right=110_000, top=150_000, leading=3_600, size=2_400))
        doc, engine = self.extract(make_pdf([page]))
        self.assertIn("כותרת של עמוד גדול", doc.text)
        self.assertNotIn("pdf_page_unreadable", doc.pages[0].flags)
        for (width, height), _ in engine.asked:
            self.assertLessEqual(width * height, reader.MAX_RENDER_PIXELS * 1.01)

    def test_a_render_stays_within_the_pixels_and_the_side(self):
        for size in ((119_000, 168_000), (200_000, 30), (595, 842)):
            with self.subTest(size=size):
                page = mock.Mock(get_size=mock.Mock(return_value=size))
                scale = render_scale(page, 300 / 72)
                self.assertLessEqual(size[0] * size[1] * scale ** 2, reader.MAX_RENDER_PIXELS * 1.001)
                self.assertLessEqual(max(size) * scale, MAX_RENDER_SIDE * 1.001)
        self.assertEqual(scale, 300 / 72)

    def test_a_preview_can_request_a_smaller_side_limit(self):
        page = mock.Mock(get_size=mock.Mock(return_value=(119_000, 168_000)))
        self.assertAlmostEqual(render_scale(page, 2.0, max_side=920) * 168_000, 920)

    def test_photo_probe_and_native_reread_share_the_render_cap(self):
        import pypdfium2.raw as raw

        width, height = 119_000, 168_000
        photo = mock.Mock(type=raw.FPDF_PAGEOBJ_IMAGE, container=None)
        photo.get_bounds.return_value = (0, 0, width, height)
        photo.get_px_size.return_value = (30_000, 42_000)
        page = mock.Mock()
        page.get_size.return_value = (width, height)
        page.get_objects.return_value = [photo]
        page.render.return_value.to_pil.return_value = Image.new("RGB", (4, 4))
        signals = {"images": 1, "image_coverage": 1.0}
        with mock.patch.object(reader, "is_photo", return_value=True):
            _, scale = reader._photo_in_pdf(page, signals)
        cap = (reader.MAX_RENDER_PIXELS / (width * height)) ** 0.5
        self.assertEqual(page.render.call_args_list, [mock.call(scale=cap), mock.call(scale=cap)])
        self.assertEqual(scale, cap)

    def test_a_page_that_cannot_be_rendered_does_not_lose_the_others(self):
        render, calls = reader._render, []

        def failing(page, frame=None):
            calls.append(page)
            if len(calls) == 1:
                raise pdfium.PdfiumError("Failed to fill bitmap rectangle.")
            return render(page, frame)

        with mock.patch.object(reader, "_render", failing):
            doc, _ = self.extract(make_pdf([page_at(200), page_at(200)]))
        first, second = doc.pages
        self.assertEqual((first.index, first.route), (0, "none"))
        self.assertIn("pdf_page_unreadable", first.flags)
        self.assertEqual([(u.reason, u.page) for u in doc.unread if u.page == 0], [("pdf_page_unreadable", 0)])
        self.assertIn("Failed to fill", doc.unread[0].detail)
        self.assertIn("pdf_pages_without_text", doc.flags)
        self.assertEqual((second.index, second.route), (1, "ocr"))
        self.assertIn("שורה", "".join(b.text for b in doc.blocks if b.page == 1))

    def test_a_page_that_cannot_be_loaded_does_not_lose_the_others(self):
        text = PdfPage(lines=lines_block(["שורה ראשונה של מכתב", "ושורה שנייה של אותו מכתב"]))
        load = pdfium.PdfDocument.get_page

        def broken(self, index):
            if index == 0:
                raise pdfium.PdfiumError("Failed to load page.")
            return load(self, index)

        with mock.patch.object(pdfium.PdfDocument, "get_page", broken), mock.patch.object(pdfium.PdfDocument, "__getitem__", broken):
            doc, _ = self.extract(make_pdf([text, text]), check_numbers="all")
        self.assertEqual([p.index for p in doc.pages], [0, 1])
        self.assertIn("pdf_page_unreadable", doc.pages[0].flags)
        self.assertIn("שורה ראשונה", doc.text)


if __name__ == "__main__":
    unittest.main()
