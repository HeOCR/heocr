"""Invented layers whose text map cannot represent the printed alphabet."""

import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import heocr
from tests.synth.fake_tesseract import NOTHING
from tests.synth.pdf import PdfPage, lines_block, make_pdf

FAKE = [sys.executable, str(Path(__file__).parent / "synth" / "fake_tesseract.py")]
PROSE = "ציפור עברה בשדה וירדה אל הגינה"
CODES = {c: chr(0xE210 + i) for i, c in enumerate(sorted(set(PROSE) - {" "}))}
PRIVATE = PROSE.translate(str.maketrans(CODES))
GOOD = "הסירה הקטנה שבה אל הנמל"


def sample(*rows, **options):
    return make_pdf([PdfPage(lines=lines_block(list(rows)), **options)])


class FontCodesTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        (Path(folder.name) / "heb.traineddata").write_bytes(b"fake heb model")
        patcher = mock.patch.dict(os.environ, FAKE_TESSDATA=folder.name)
        patcher.start()
        self.addCleanup(patcher.stop)
        os.environ.pop("TESSDATA_PREFIX", None)

    def test_no_neighbour_required(self):
        for repairs in [True, False]:
            with self.subTest(repairs=repairs):
                doc = heocr.extract(sample(PROSE, PROSE, remap=CODES), ocr=False, repairs=repairs)
                p, = doc.pages
                self.assertEqual(p.signals["private_use_next_to_hebrew"], 0)
                self.assertEqual((p.page_class, p.route, p.coverage["status"]), ("T3", "none", "unread"))
                self.assertIn("text_layer_unreadable_codes", p.flags)
                self.assertEqual(doc.blocks, [])
                failure, = doc.unread
                self.assertEqual(failure.reason, "ocr_route_unavailable")
                self.assertIn("font codes", failure.detail)
                self.assertIn("turned off", failure.detail)
                self.assertEqual(heocr.validate(doc.to_dict()), [])

    def test_reads_the_picture(self):
        doc = heocr.extract(sample(PROSE, PROSE, remap=CODES), tesseract=FAKE, ocr_model="heb")
        p, = doc.pages
        self.assertEqual((p.page_class, p.route), ("T3", "ocr"))
        self.assertIn("text_layer_ignored_broken_mapping", p.flags)
        self.assertTrue(doc.blocks)
        self.assertFalse(set(doc.text) & set(CODES.values()))
        self.assertEqual(heocr.validate(doc.to_dict()), [])

    def test_signs_instead_of_words(self):
        signs = "©§®!¶¢#¿ ¡¤@%&©§ ‰¶©®$!#§"
        doc = heocr.extract(sample(signs, signs), ocr=False)
        self.assertEqual(doc.pages[0].page_class, "T3")

    def test_real_alphabets_symbols_and_numbers_survive(self):
        for font, line in [
            ("Body", GOOD + " \ue539 \ue543 \ue555"),
            ("Body", "٠١٢٣٤٥ 12345 2.5 100,200 3.14159"),
            ("Body", "∑ ∫ ≤ ≠ ∂ ∇ ∈ ∞ ℵ ∩ ∪ ⊗ ± × ÷ ≡"),
            ("Body", "♭ ♮ ♯ ♩ ♪ ♫ ♬ ♭ ♮ ♯ ♩ ♪ ♫ ♬"),
            ("Body", "⠋⠕⠝⠞ ⠑⠎⠞ ⠁⠃⠉⠙⠑⠋ ⠏⠁⠛⠑"),
            ("Body", "الهواء لطيف والماء بارد هذا اليوم"),
            ("Body", "የአበባ ቀለም በአትክልቱ ውስጥ ይታያል"),
            ("Body", "ʃ ʒ ɲ ǀ ɪ ə ɨ ɐ ɡ ɢ ʀ ʁ ɾ ɽ ɴ"),
            ("Body", "\ue000\ue001" * 18),
            ("Wingdings", PRIVATE),
            ("CambriaMath", PRIVATE),
            ("Bravura", PRIVATE),
            ("Code128", PRIVATE),
        ]:
            with self.subTest(font=font, line=line):
                doc = heocr.extract(sample(line, line, font_name=font), ocr=False)
                self.assertEqual(doc.pages[0].route, "text_layer")
                self.assertNotIn("unreadable_font_codes", doc.pages[0].signals)
                self.assertTrue(doc.blocks)

    def test_only_private_folio_with_word_images(self):
        images = [(120 + 49 * i, 490 + 18 * j, 40, 12) for i in range(6) for j in range(4)]
        strips = [(80 + 108 * i, 490 + 18 * j, 99, 8) for i in range(4) for j in range(3)]
        for boxes, expected in [(images, "T3"), (strips, "T3"), (images[:3], "T1"), ([], "T1")]:
            doc = heocr.extract(sample("\ue010\ue012", images=boxes), ocr=False)
            self.assertEqual(doc.pages[0].page_class, expected)
        doc = heocr.extract(sample(GOOD, images=images), ocr=False)
        self.assertEqual(doc.pages[0].page_class, "T1")

    def test_no_alphabet_in_a_handful_of_bullets(self):
        doc = heocr.extract(sample(*["\ue512 " + GOOD] * 16), ocr=False)
        self.assertEqual(doc.pages[0].route, "text_layer")
        self.assertFalse(doc.unread)

    def test_bad_line_before_native_prose(self):
        with mock.patch.dict(os.environ, FAKE_LINE="שורה אחרת"):
            doc = heocr.extract(sample(PRIVATE, GOOD), tesseract=FAKE, ocr_model="heb")
        self.assertEqual(doc.text.split(), ("שורה אחרת " + GOOD).split())
        self.assertEqual([b.source for b in doc.blocks], ["ocr", "text_layer"])
        self.assertFalse(doc.pages[0].coverage["selection_safe"])

    def test_good_lines_survive_unavailable_or_empty_crop(self):
        for enabled in (False, True):
            with mock.patch.dict(os.environ, FAKE_LINE=NOTHING):
                doc = heocr.extract(sample(GOOD, PRIVATE), tesseract=FAKE, ocr_model="heb", ocr=enabled)
            self.assertEqual(doc.text.strip(), GOOD)
            self.assertEqual(doc.pages[0].coverage["status"], "partial")
            failure, = doc.unread
            self.assertEqual(failure.reason, "font_code_line_unread")
            self.assertIsNotNone(failure.bbox)
            self.assertEqual(heocr.validate(doc.to_dict()), [])

    def test_only_bad_line_goes_to_ocr(self):
        with mock.patch.dict(os.environ, FAKE_LINE="הטקסט נקרא"):
            doc = heocr.extract(sample(GOOD, PRIVATE, "סוף המכתב"), tesseract=FAKE, ocr_model="heb")
        p, = doc.pages
        self.assertEqual(p.route, "text_layer+ocr_regions")
        self.assertEqual(p.coverage["font_lines_ocr"], 1)
        self.assertEqual(p.coverage["status"], "read")
        self.assertEqual(doc.unread, [])
        self.assertEqual(doc.text.split(), (GOOD + " הטקסט נקרא סוף המכתב").split())
        block, = [b for b in doc.blocks if b.source == "ocr"]
        self.assertEqual(block.ocr["psm"], 7)
        self.assertIn("from_font_code_line", block.flags)
        self.assertEqual(heocr.validate(doc.to_dict()), [])
