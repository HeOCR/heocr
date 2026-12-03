"""Sustained-mark routing on invented raster documents, without OCR or models."""
from io import BytesIO
from unittest import TestCase
from unittest.mock import patch

from PIL import Image, ImageDraw

from heocr import extract
from heocr.contract import Page
from heocr.models import ModelError
from heocr.ocr import pointed, pointed_probe as probe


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


def witness(wins=True):
    ordinary = {'confidence': .7, 'lexical': .7, 'density': .1, 'words': 40, 'letters': 140}
    specialist = ordinary | {'confidence': .85 if wins else .1, 'density': .6, 'lexical': .8 if wins else .1}
    return {'pair': [ordinary, specialist], 'strips': [[ordinary, specialist]] * 2}


def raster(*images):
    out = BytesIO()
    images[0].save(out, 'TIFF', save_all=True, append_images=images[1:])
    return out.getvalue()


class PointedTest(TestCase):
    def test_marks_on_a_name_or_on_most_lines(self):
        for lines, expected in ((range(17), True), ([5], False), ([], False)):
            with self.subTest(expected=expected):
                counts = pointed.evidence([invented_page(lines)])
                self.assertEqual(pointed.decision(*counts)[0], expected)

    def test_two_ordinary_pages_outvote_an_inserted_vocalized_page(self):
        ordinary = invented_page([])
        shown = invented_page(range(17))
        self.assertFalse(pointed.decision(*pointed.evidence([ordinary, shown, ordinary]))[0])

    def test_pointed_route_is_set_before_ocr_and_recorded(self):
        image = invented_page(range(17))
        with (patch('heocr.models.resolve') as model,
              patch('heocr.ocr.routes._pointed_witness', return_value=witness()) as probe_read,
              patch('heocr.pdf.reader._ocr_page') as read):
            doc = extract(raster(image, image))
        model.assert_called_once_with('heocr_pointed')
        self.assertEqual(len(probe_read.call_args.args[2]), 2)
        self.assertEqual(read.call_count, 2)
        self.assertEqual(doc._ocr_settings['model'], 'heocr_pointed')
        route = doc.options['ocr']['model_route']
        self.assertEqual((route['domain'], route['reason']), ('pointed', 'pointed_probe_won'))
        self.assertEqual(route['sampled_pages'], [0, 1])

    def test_image_only_pdf_uses_the_same_marks_rule(self):
        source = BytesIO()
        page = invented_page(range(17)).convert('RGB')
        page.save(source, 'PDF', save_all=True, append_images=[page], resolution=300)

        def read_page(doc, i, *_):
            self.assertEqual(doc._ocr_settings['model'], 'heocr_pointed')
            doc.pages.append(Page(i, 175, 205, 'T5', 'ocr', {}, {}, []))

        with (patch('heocr.models.resolve'), patch('heocr.ocr.routes._pointed_witness', return_value=witness()),
              patch('heocr.pdf.reader._read_page', side_effect=read_page)):
            doc = extract(source.getvalue(), repairs=False, check_numbers=False)
        self.assertEqual(doc.options['ocr']['model_route']['reason'], 'pointed_probe_won')

    def test_ordinary_pdf_still_uses_its_photo_when_available(self):
        source = BytesIO()
        page = invented_page([])
        page.save(source, 'PDF', resolution=300)
        photo = (page.copy(), 300 / 72)

        def read_page(doc, i, _, width, height, page_class, signals, text, flags, rendered=None, **kwargs):
            self.assertIs(rendered, photo)
            doc.pages.append(Page(i, width, height, page_class, 'ocr', signals, {}, flags))

        with (patch('heocr.pdf.reader._photo_in_pdf', return_value=photo) as read_photo,
              patch('heocr.pdf.reader._taken_by_camera', return_value=False),
              patch('heocr.pdf.reader._ocr_page_once', side_effect=read_page)):
            doc = extract(source.getvalue(), repairs=False, check_numbers=False, ocr_try_turns=False)
        read_photo.assert_called_once()
        self.assertEqual(doc.options['ocr']['model_route']['reason'], 'sparse_vowel_marks')

    def test_named_kind_and_disabled_detection_win(self):
        data = raster(invented_page(range(17)))
        for kwargs in ({'ocr_model': 'modern-literature'}, {'ocr_pointed': False}, {'ocr_model': 'modern-documents'}):
            with (self.subTest(kwargs=kwargs), patch('heocr.models.resolve') as resolve,
                  patch('heocr.pdf.reader._ocr_page')):
                result = extract(data, **kwargs)
                resolve.assert_not_called()
                self.assertEqual(result.options['ocr']['model_route']['domain'],
                                 kwargs.get('ocr_model', 'modern-documents'))

    def test_ordinary_document_records_why_it_kept_the_default(self):
        with (patch('heocr.pdf.reader._ocr_page'), patch('heocr.ocr.routes._pointed_witness') as read):
            doc = extract(raster(invented_page([5])))
        read.assert_not_called()
        route = doc.options['ocr']['model_route']
        self.assertEqual((route['domain'], route['reason']), ('modern-documents', 'sparse_vowel_marks'))

    def test_a_short_sample_records_why_it_kept_the_default(self):
        image = invented_page(range(17)).crop((0, 0, 280, 237))
        with patch('heocr.pdf.reader._ocr_page'):
            doc = extract(raster(image))
        route = doc.options['ocr']['model_route']
        self.assertEqual((route['domain'], route['reason']), ('modern-documents', 'too_few_strips'))

    def test_missing_specialist_keeps_ordinary_and_records_why(self):
        with (patch('heocr.models.resolve', side_effect=ModelError('missing')),
              patch('heocr.pdf.reader._ocr_page')):
            image = invented_page(range(17))
            doc = extract(raster(image, image))
        route = doc.options['ocr']['model_route']
        self.assertEqual(route['domain'], 'modern-documents')
        self.assertEqual(route['reason'], 'pointed_model_unavailable')
        self.assertEqual(route['unavailable'], 'heocr_pointed')

    def test_marks_are_not_enough_to_switch(self):
        image = invented_page(range(17))
        with (patch('heocr.models.resolve'), patch('heocr.pdf.reader._ocr_page'),
              patch('heocr.ocr.routes._pointed_witness', return_value=witness(wins=False))):
            doc = extract(raster(image, image))
        self.assertEqual(doc._ocr_settings['model'], 'heocr_modern_measured')
        self.assertEqual(doc.options['ocr']['model_route']['reason'], 'pointed_probe_did_not_win')

    def test_samples_at_most_three_pages(self):
        self.assertEqual(probe.page_indexes(10), (0, 5, 9))
