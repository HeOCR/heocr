"""Pointed suggestions on invented input."""
from io import BytesIO
from unittest import TestCase
from unittest.mock import patch

from PIL import Image, ImageDraw

from heocr import contract, extract
from heocr.contract import Page
from heocr.ocr import pointed_hint


def invented_page(vocalized_lines):
    image = Image.new('L', (740, 860), 248)
    draw = ImageDraw.Draw(image)
    for line in range(17):
        y = 24 + 47 * line
        for column in range(22):
            x = 32 + 29 * column
            draw.rectangle((x, y, x + 17, y + 20), outline=20, width=3)
            if line in vocalized_lines:
                draw.rectangle((x + 6, y + 23, x + 10, y + 26), fill=20)
    return image


def raster(*images):
    out = BytesIO()
    images[0].save(out, 'TIFF', save_all=True, append_images=images[1:])
    return out.getvalue()


class PointedHintTest(TestCase):
    def test_pointed_pages_suggest_an_explicit_kind(self):
        shown = invented_page(range(17))
        with patch('heocr.pdf.reader._ocr_page'):
            doc = extract(raster(shown, shown))
        route = doc.options['ocr']['model_route']
        self.assertEqual(doc.options['ocr']['model'], 'heocr_modern_measured')
        self.assertEqual(route['domain'], 'modern-documents')
        self.assertEqual(route['suggestion']['model'], 'pointed')
        self.assertIn('--ocr-model pointed', route['suggestion']['message'])
        self.assertEqual(route['suggestion']['sampled_pages'], [0, 1])

    def test_single_page_never_hints(self):
        source = raster(invented_page(range(17)))
        with patch("heocr.pdf.reader._ocr_page"), patch.object(pointed_hint, "sample") as sample:
            doc = extract(source)
        sample.assert_not_called()
        self.assertNotIn("suggestion", doc.options["ocr"]["model_route"])

    def test_hint_requires_five_marked_lines_in_the_sample(self):
        page = invented_page(range(17))
        for marks, shown in ((4, False), (5, True)):
            with (self.subTest(marks=marks), patch("heocr.pdf.reader._ocr_page"),
                  patch.object(pointed_hint, "sample", side_effect=[(6, 2), (6, marks - 2)])):
                doc = extract(raster(page, page))
            self.assertEqual("suggestion" in doc.options["ocr"]["model_route"], shown)

    def test_one_pointed_line_in_a_document_stays_quiet(self):
        page = invented_page([5])
        with patch('heocr.pdf.reader._ocr_page'):
            doc = extract(raster(page, page))
        self.assertNotIn('suggestion', doc.options['ocr']['model_route'])

    def test_named_model_and_opt_out_suppress_the_suggestion(self):
        page = invented_page(range(17))
        source = raster(page, page)
        for kwargs in ({'ocr_pointed': False}, {'ocr_model': 'old-print'}, {'ocr_model': 'modern-documents'}):
            with (self.subTest(kwargs=kwargs), patch('heocr.pdf.reader._ocr_page'),
                  patch.object(pointed_hint, 'sample') as sample):
                doc = extract(source, **kwargs)
            sample.assert_not_called()
            self.assertNotIn('suggestion', doc.options['ocr']['model_route'])

    def test_image_only_pdf_has_the_same_suggestion(self):
        source = BytesIO()
        page = invented_page(range(17))
        page.save(source, 'PDF', save_all=True, append_images=[page], resolution=300)

        def read_page(doc, index, _, width, height, page_class, signals, text, flags):
            doc.pages.append(Page(index, width, height, page_class, 'ocr', signals, {}, flags))

        with patch('heocr.pdf.reader._ocr_page', side_effect=read_page):
            doc = extract(source.getvalue(), check_numbers=False)
        route = doc.options['ocr']['model_route']
        self.assertEqual(route['model'], 'heocr_modern_measured')
        self.assertEqual(route['suggestion']['model'], 'pointed')

    def test_pdf_stops_optional_previews_when_its_budget_expires(self):
        page = invented_page(range(17))
        source = BytesIO()
        page.save(source, "PDF", save_all=True, append_images=[page, page], resolution=300)

        for expire_before, expected_previews in ((True, 0), (False, 1)):
            now = 0.0

            def read(doc, index, *_):
                nonlocal now
                doc.pages.append(Page(index, 175, 205, "T5", "ocr", {}, {}, []))
                if expire_before and index == 2:
                    now = 1.0

            def preview(*_):
                nonlocal now
                now = 1.0
                return page.copy()

            with (self.subTest(expire_before=expire_before),
                  patch.object(contract, "_now", side_effect=lambda: now),
                  patch.object(pointed_hint, "preview_pdf", side_effect=preview) as render,
                  patch("heocr.pdf.reader._read_page", side_effect=read)):
                doc = extract(source.getvalue(), time_limit=1, check_numbers=False)
            self.assertEqual(len(doc.pages), 3)
            self.assertEqual(render.call_count, expected_previews)
            self.assertNotIn("suggestion", doc.options["ocr"]["model_route"])

    def test_many_pages_sample_the_beginning_middle_and_end(self):
        self.assertEqual(pointed_hint.page_indexes(10), (0, 5, 9))
