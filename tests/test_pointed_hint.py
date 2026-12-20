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
    def test_pointed_pages_suggest_an_explicit_kind_without_the_model(self):
        shown = invented_page(range(17))
        with patch('heocr.pdf.reader._ocr_page'), patch('heocr.ocr._released_model_missing', return_value=True):
            doc = extract(raster(shown, shown))
        route = doc.options['ocr']['model_route']
        self.assertEqual(doc.options['ocr']['model'], 'heocr_modern_measured')
        self.assertEqual(route['domain'], 'modern-documents')
        self.assertEqual(route['suggestion']['model'], 'pointed')
        self.assertIn('--ocr-model pointed', route['suggestion']['message'])
        self.assertEqual(route['suggestion']['sampled_pages'], [0, 1])

    def test_pointed_pages_are_read_with_the_installed_pointed_model(self):
        shown = invented_page(range(17))
        for pages in ((shown,), (shown, shown)):
            with (self.subTest(pages=len(pages)), patch('heocr.pdf.reader._ocr_page'),
                  patch('heocr.ocr._released_model_missing', return_value=False)):
                doc = extract(raster(*pages))
            self.assertEqual(doc._ocr_settings['model'], 'heocr_pointed')  # chosen before any page is read
            self.assertEqual(doc._pointed_evidence['sampled_pages'], list(range(len(pages))))
            self.assertNotIn('suggestion', doc.options['ocr'].get('model_route', {}))

    def test_routed_record_names_the_evidence(self):
        from heocr.ocr import routes

        doc = extract(raster(invented_page([])), ocr=False)
        doc._ocr_settings = {'model': 'heocr_pointed'}
        doc._pointed_evidence = {'sampled_pages': [0], 'marked_lines': 9, 'checked_lines': 9}
        record = routes.fixed_record(doc, 'heocr_pointed')
        self.assertEqual((record['domain'], record['reason'], record['requested']),
                         ('pointed', 'sustained_vowel_marks', 'heocr_modern_measured'))
        self.assertEqual(record['marked_lines'], 9)

    def test_plain_page_keeps_the_default_model(self):
        with patch('heocr.pdf.reader._ocr_page'), patch('heocr.ocr._released_model_missing', return_value=False):
            doc = extract(raster(invented_page([])))
        self.assertEqual(doc._ocr_settings['model'], 'heocr_modern_measured')
        self.assertIsNone(doc._pointed_evidence)

    def test_hint_requires_five_marked_lines_in_the_sample(self):
        page = invented_page(range(17))
        for marks, shown in ((4, False), (5, True)):
            with (self.subTest(marks=marks), patch("heocr.pdf.reader._ocr_page"),
                  patch("heocr.ocr._released_model_missing", return_value=True),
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

        with (patch('heocr.pdf.reader._ocr_page', side_effect=read_page),
              patch('heocr.ocr._released_model_missing', return_value=True)):
            doc = extract(source.getvalue(), check_numbers=False)
        route = doc.options['ocr']['model_route']
        self.assertEqual(route['model'], 'heocr_modern_measured')
        self.assertEqual(route['suggestion']['model'], 'pointed')

    def test_the_sample_leaves_the_time_limit_to_the_reading(self):
        page = invented_page(range(17))
        source = BytesIO()
        page.save(source, "PDF", save_all=True, append_images=[page, page], resolution=300)
        ticks = {}
        for pointed in (False, True):
            def read(doc, index, *_):
                doc.pages.append(Page(index, 175, 205, "T5", "ocr", {}, {}, []))

            with (self.subTest(pointed=pointed),
                  patch.object(contract, "_now", return_value=0.0) as clock,
                  patch.object(pointed_hint, "preview_pdf", return_value=page.copy()) as render,
                  patch("heocr.ocr._released_model_missing", return_value=False),
                  patch("heocr.pdf.reader._read_page", side_effect=read)):
                doc = extract(source.getvalue(), time_limit=1, check_numbers=False, ocr_pointed=pointed)
            ticks[pointed] = clock.call_count
            self.assertEqual(render.call_count, 3 if pointed else 0)
            self.assertEqual(len(doc.pages), 3)
        self.assertEqual(ticks[True], ticks[False])  # the sample reads no clock

    def test_many_pages_sample_the_beginning_middle_and_end(self):
        self.assertEqual(pointed_hint.page_indexes(10), (0, 5, 9))


class PointedProbeTest(TestCase):
    """The line probe, where the raster sample finds no marks: the pointed reader reads a page's longest lines."""

    def routed(self, probe, **kwargs):
        from heocr.ocr import routes

        with (patch('heocr.pdf.reader._ocr_page'), patch('heocr.ocr._released_model_missing', return_value=False),
              patch.object(pointed_hint, 'sample', return_value=(9, 0)),
              patch.object(routes, '_probe_engines', return_value=('detector', 'reader')) as engines,
              patch.object(routes, '_probe_page', side_effect=probe) as page):
            doc = extract(raster(invented_page([])), **kwargs)
        return doc, engines, page

    def test_lines_read_with_vowel_marks_route_to_the_pointed_model(self):
        doc, _, _ = self.routed([(240, .58)])
        self.assertEqual(doc._ocr_settings['model'], 'heocr_pointed')
        self.assertEqual(doc._pointed_evidence, {'sampled_pages': [0], 'probe': 'lines', 'niqqud_letters': 240,
                                                 'niqqud_density': .58})

    def test_unpointed_lines_keep_the_default_model(self):
        for probe in ((240, 0.0), (240, .19), (29, .9)):
            with self.subTest(probe=probe):
                doc, _, _ = self.routed([probe])
                self.assertEqual(doc._ocr_settings['model'], 'heocr_modern_measured')
                self.assertIsNone(doc._pointed_evidence)

    def test_a_document_with_a_time_limit_is_not_probed(self):
        doc, engines, page = self.routed([(240, .58)], time_limit=60)
        engines.assert_not_called()
        page.assert_not_called()
        self.assertEqual(doc._ocr_settings['model'], 'heocr_modern_measured')

    def test_without_the_models_the_page_is_read_as_before(self):
        from heocr.ocr import routes

        with (patch('heocr.pdf.reader._ocr_page'), patch.object(pointed_hint, 'sample', return_value=(9, 0)),
              patch.object(routes, '_probe_engines', return_value=None), patch.object(routes, '_probe_page') as page):
            doc = extract(raster(invented_page([])))
        page.assert_not_called()
        self.assertIsNone(doc._pointed_evidence)

    def test_the_probe_reads_upside_down_lines_the_other_way_up(self):
        from heocr.ocr import routes

        class Piece:
            width, height = 400, 30

        class Detector:
            def find(self, image):
                return [Piece()]

        class Reading:
            def __init__(self, text):
                self.text = text

        class Reader:
            calls = 0

            def read_many(self, crops, alternatives=True):
                Reader.calls += 1
                return [None] if Reader.calls == 1 else [Reading('בְּרֵאשִׁית בָּרָא אֱלֹהִים אֵת הַשָּׁמַיִם וְאֵת הָאָרֶץ')]

        with (patch('heocr.ocr.pieces.upright', return_value=True),
              patch('heocr.ocr.pieces.cut', side_effect=lambda gray, piece: (gray.crop((0, 0, 40, 10)), None))):
            letters, density = routes._probe_page((Detector(), Reader()), invented_page([]))
        self.assertEqual(Reader.calls, 2)
        self.assertEqual(letters, 28)
        self.assertGreater(density, routes.POINTED_MIN_DENSITY)
