"""The automatic choice between a modern document and a book, on invented pages."""
from io import BytesIO
from unittest import TestCase
from unittest.mock import patch

from PIL import Image, ImageDraw

from heocr import extract
from heocr.ocr import print_kind

BOOK, MODERN, OLD = [(3.0, -1.0)] * 16, [(-3.0, 0.0)] * 16, [(3.0, 1.0)] * 16


def page(columns=1, size=(1240, 1754)):
    image = Image.new('L', size, 246)
    draw = ImageDraw.Draw(image)
    width = (size[0] - 160) // columns
    for column in range(columns):
        for line in range(50):
            y = 80 + 32 * line + 7 * column  # the lines of two columns do not stand level
            for x in range(80 + column * width, 80 + (column + 1) * width - 40, 22):
                draw.rectangle((x, y, x + 13, y + 15), outline=30, width=3)
    return image


def raster(*images):
    out = BytesIO()
    images[0].save(out, 'TIFF', save_all=True, append_images=images[1:])
    return out.getvalue()


class ChooseTest(TestCase):
    def test_books_by_the_print_of_their_pages(self):
        self.assertEqual(print_kind.choose([BOOK]), 'modern-literature')
        self.assertEqual(print_kind.choose([OLD, OLD, []]), 'old-print')

    def test_a_book_may_open_with_one_modern_page(self):
        self.assertEqual(print_kind.choose([MODERN, OLD, OLD]), 'old-print')

    def test_anything_unsure_stays_a_modern_document(self):
        for pages in ([], [[]], [MODERN], [BOOK, MODERN], [MODERN, BOOK, MODERN], [BOOK[:print_kind.MIN_PIECES - 1]],
                      [[(0.5, 0.0)] * 16], [[(4.0, 0.0)] * 10 + [(-0.1, 0.0)] * 6]):
            with self.subTest(pages=pages):
                self.assertIsNone(print_kind.choose(pages))


class PiecesTest(TestCase):
    def test_narrow_columns_give_pieces_of_single_lines(self):
        for columns in (1, 2, 3):
            found = print_kind.pieces(page(columns))
            self.assertEqual(len(found), print_kind.PIECES)
            self.assertTrue(all(piece.shape[0] == 48 for piece in found))

    def test_an_empty_or_tiny_page_gives_none(self):
        self.assertEqual(print_kind.pieces(Image.new('L', (1240, 1754), 250)), [])
        self.assertEqual(print_kind.pieces(Image.new('L', (90, 40), 250)), [])

    def test_the_bundled_classifier_reads_a_page(self):
        found = print_kind.scores(page())
        self.assertEqual(len(found), print_kind.PIECES)
        self.assertIsNone(print_kind.choose([found]))  # boxes are no book


class RouteTest(TestCase):
    def read(self, scores, pages=1, **options):
        with (patch('heocr.pdf.reader._ocr_page'), patch('heocr.ocr._released_model_missing', return_value=False),
              patch('heocr.ocr.print_kind.scores', side_effect=scores) as looked):
            return extract(raster(*[page()] * pages), **options), looked

    def test_a_book_is_read_with_the_model_of_its_print(self):
        from heocr.ocr import routes

        for scores, model in (([OLD], 'heocr_phist_measured'), ([BOOK], 'heocr_literature')):
            doc, _ = self.read(scores)
            self.assertEqual(doc._ocr_settings['model'], model)
            record = routes.fixed_record(doc, model)
            self.assertEqual((record['reason'], record['requested']), ('book_print', 'heocr_modern_measured'))
            self.assertEqual(doc.components['print_kind:heocr_print_kind.npz'], f'sha256:{print_kind.SHA256}')
            self.assertEqual((record['sampled_pages'], record['book_pages']), ([0], 1))

    def test_three_pages_at_most_are_looked_at(self):
        doc, looked = self.read([MODERN, OLD, OLD], pages=5)
        self.assertEqual(looked.call_count, 3)
        self.assertEqual(doc._print_evidence['sampled_pages'], [0, 2, 4])

    def test_a_modern_document_keeps_the_default(self):
        doc, _ = self.read([MODERN])
        self.assertEqual(doc._ocr_settings['model'], 'heocr_modern_measured')
        self.assertIsNone(doc._print_evidence)

    def test_a_named_model_is_never_replaced(self):
        for options in ({'ocr_model': 'modern-documents'}, {'ocr_model': 'old-print'}, {'ocr_pointed': False}):
            _, looked = self.read([OLD], **options)
            looked.assert_not_called()

    def test_vowel_marks_are_still_looked_for_on_the_pages_of_a_book(self):
        with patch('heocr.ocr.routes.pointed_line_reader_here', return_value=True):
            doc, _ = self.read([OLD])
        self.assertTrue(doc._pointed_pass)

    def test_an_unreadable_page_does_not_stop_the_choice(self):
        doc, _ = self.read([OSError('broken page'), OLD, OLD], pages=3)
        self.assertEqual(doc._ocr_settings['model'], 'heocr_phist_measured')
        self.assertEqual(doc._print_evidence['sampled_pages'], [1, 2])

    def test_without_the_classifier_the_default_stands(self):
        with patch('heocr.ocr.print_kind.load', side_effect=OSError('no file')):
            doc, looked = self.read([OLD])
        looked.assert_not_called()
        self.assertEqual(doc._ocr_settings['model'], 'heocr_modern_measured')

    def test_without_the_book_model_the_default_stands(self):
        with (patch('heocr.pdf.reader._ocr_page'), patch('heocr.ocr._released_model_missing', return_value=True),
              patch('heocr.ocr.print_kind.scores', return_value=OLD)):
            doc = extract(raster(page()))
        self.assertEqual(doc._ocr_settings['model'], 'heocr_modern_measured')
