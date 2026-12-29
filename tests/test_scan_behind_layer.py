"""A scan with a useless hidden text layer is read as the same scan without one."""
from __future__ import annotations

import os
import random
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import pypdfium2 as pdfium
from PIL import Image, ImageDraw

import heocr
from heocr.contract import Block, Document, Page
from heocr.pdf import reader
from tests.synth.pdf import PdfPage, TextLine, make_pdf
from tests.test_ocr import FAKE

ENGLISH = ("The box was not on the table, and they had to look for it in the garden behind the house. "
           "All that was left from the picnic was one plate, which their neighbour took with her.").split()


HEBREW = "בבוקר יצאנו לדרך עם הילדים ועצרנו ליד הגשר הישן כדי לשתות מים ולנוח מעט לפני העלייה".split()


def garbage(count=40, seed=1):
    pick = random.Random(seed)
    return ["".join(pick.choice("nmvwplrtDEJTYbyxiuo") for _ in range(pick.randint(3, 7))) for _ in range(count)]


def rows(words):
    return [TextLine(" ".join(words[i:i + 6]), 60, 760 - 20 * (i // 6), rtl=False) for i in range(0, len(words), 6)]


def paper():
    scan = Image.new("L", (1240, 1754), 255)
    draw = ImageDraw.Draw(scan)
    for row in range(14):
        for x in range(200, 1050, 16):
            draw.rectangle([x, 200 + 60 * row, x + 9, 224 + 60 * row], fill=0)
    return scan


def scan(words=(), **page):
    return make_pdf([PdfPage(lines=rows(list(words)), rasters=[(0, 0, 595, 842, paper())], **{"invisible": True, **page})])


class DirectionTest(unittest.TestCase):
    def direction(self, body, reads_rtl=True):
        with pdfium.PdfDocument(body) as pdf:
            return reader.document_is_rtl(pdf, confirm_hebrew=(lambda page: True) if reads_rtl else None)

    def test_letters_an_engine_made_of_hebrew_print_count_as_hebrew(self):
        self.assertIs(self.direction(scan(garbage())), True)
        self.assertIs(self.direction(scan(garbage()), reads_rtl=False), False)

    def test_noise_alone_cannot_override_the_layer(self):
        with pdfium.PdfDocument(scan(garbage())) as pdf:
            self.assertIs(reader.document_is_rtl(pdf), False)
            self.assertIs(reader.document_is_rtl(pdf, confirm_hebrew=lambda page: False), False)

    def test_a_language_in_latin_letters_stays_left_to_right(self):
        self.assertIs(self.direction(scan(ENGLISH)), False)

    def test_lists_without_running_text_keep_their_script(self):
        for labels, names, addresses, codes in (
            ("Stock Price Balance", "Robin Stone Alex Lake", "Oak Road Pine Street", "Box Rack Shelf"),
            ("Bestand Preis Saldo", "Klara Berg Lars Bach", "Alter Weg Neuer Platz", "Fach Regal Halle"),
        ):
            for content in (labels, names, addresses, codes):
                for words in (content.split(), [word for i in range(9) for word in (content + f" {i + 101}").split()]):
                    with self.subTest(content=content, length=len(words)):
                        self.assertIs(self.direction(scan(words)), False)
            identifiers = [f"{code}-aBxQp{i:03d}" for i in range(10) for code in codes.split()]
            with self.subTest(identifiers=codes):
                self.assertIs(self.direction(scan(identifiers)), False)

    def test_ruled_number_tables_with_row_labels(self):
        for headings in (("District", "Sales", "Costs"), ("Bezirk", "Umsatz", "Kosten")):
            image = Image.new("L", (595, 842), 255)
            draw = ImageDraw.Draw(image)
            lines = []
            for i in range(24):
                values = (headings[0] + f" {i}", str(700 + i), str(100 + i)) if i else headings
                y = 60 + i * 28
                for x, value in zip((60, 220, 380), values):
                    draw.rectangle((x, y, x + 160, y + 28), outline=0)
                    draw.text((x + 5, y + 6), value, fill=0)
                    lines.append(TextLine(value, x + 5, 842 - y - 16, rtl=False))
            page = PdfPage(lines=lines, invisible=True, rasters=[(0, 0, 595, 842, image)])
            with self.subTest(headings=headings):
                self.assertIs(self.direction(make_pdf([page])), False)

    def test_only_confident_hebrew_print_can_override_mixed_case_text(self):
        doc = mock.Mock(_deadline=None)
        with pdfium.PdfDocument(scan(garbage())) as pdf, mock.patch.object(reader, "engine_for") as engine:
            recognize = engine.return_value.recognize

            def direction():
                return reader.document_is_rtl(pdf, confirm_hebrew=lambda p: reader._printed_hebrew(doc, p))

            pointed = "שָׁלוֹם, בֹּקֶר טוֹב לְכֻלָּם!".split()
            for text, confidence, expected in ((ENGLISH, 96, False), (HEBREW, 15, False), (HEBREW[:2], 95, False),
                                               (HEBREW[:1] * 10, 95, False), (pointed, 95, True)):
                words = [reader.OcrWord(word, [0, 0, 1, 1], confidence) for word in text]
                recognize.return_value = reader.OcrResult([reader.OcrLine(" ".join(text), [0, 0, 1, 1], words=words)])
                with self.subTest(text=text[:2], confidence=confidence):
                    self.assertIs(direction(), expected)
            recognize.side_effect = reader.OcrUnavailable("no reading")
            self.assertIs(direction(), False)
            engine.return_value = None
            self.assertIs(direction(), False)
            self.assertEqual(recognize.call_count, 6)

    def test_numbers_alone_have_no_script(self):
        self.assertIsNone(self.direction(scan([str(i) for i in range(100, 145)])))

    def test_too_few_words_say_nothing(self):
        self.assertIs(self.direction(scan(garbage(10))), False)

    def test_only_hidden_text_behind_a_whole_page_picture_is_judged(self):
        self.assertIs(self.direction(scan(garbage(), invisible=False)), False)
        self.assertIs(self.direction(make_pdf([PdfPage(lines=rows(garbage()), invisible=True)])), False)


class SamePictureTest(unittest.TestCase):
    def setUp(self):
        models = tempfile.TemporaryDirectory()
        self.addCleanup(models.cleanup)
        (Path(models.name) / "heb.traineddata").write_bytes(b"fake heb model")
        env = mock.patch.dict(os.environ, {"FAKE_TESSDATA": models.name})
        env.start()
        self.addCleanup(env.stop)

    def test_the_language_it_is_read_in_decides(self):
        for lang, rtl in ((None, True), ("eng", False)):
            options = {"ocr_lang": lang} if lang else {}
            with self.subTest(lang=lang):
                self.assertIs(heocr.extract(scan(garbage()), tesseract=FAKE, **options)._rtl, rtl)

    def read(self, body, **options):
        """The document, and the class each of its pages was read as."""
        with mock.patch.object(reader, "_ocr_page", wraps=reader._ocr_page) as read:
            doc = heocr.extract(body, tesseract=FAKE, **options)
        return doc, [call.args[5] for call in read.call_args_list]

    def test_a_scan_reads_the_same_with_and_without_a_useless_layer(self):
        bare, _ = self.read(scan())
        self.assertEqual(bare.pages[0].page_class, "T5")
        self.assertIn("שלום עולם", bare.text)
        doc, read_as = self.read(scan(garbage()))
        self.assertEqual((read_as[0], doc.pages[0].page_class), ("T5", "T4"))
        self.assertEqual(doc.to_dict()["blocks"], bare.to_dict()["blocks"])
        self.assertEqual(set(doc.pages[0].flags) - set(bare.pages[0].flags), {"foreign_ocr_layer", "text_layer_ignored"})
        self.assertEqual(heocr.validate(doc.to_dict()), [])

    def test_a_hidden_layer_does_not_switch_the_page_layout_model(self):
        for words, looks in (((), 1), (garbage(), 0), (HEBREW, 0), (ENGLISH, 0)):
            with self.subTest(words=words[:2]), mock.patch("heocr.ocr.pointed_hint.preview_pdf", return_value=None) as preview:
                heocr.extract(scan(words), tesseract=FAKE)
                self.assertEqual(preview.call_count, looks)
        with mock.patch("heocr.ocr.pointed_hint.preview_pdf", return_value=None) as preview:
            heocr.extract(scan(HEBREW, invisible=False), tesseract=FAKE)  # text that shows is read as text
        self.assertEqual(preview.call_count, 0)

    def test_a_sheet_with_a_layer_is_not_given_to_the_handwriting_routes(self):
        """They return the written lines alone: the print of a sheet filled in by hand would be lost."""
        for words, asked in ((garbage(), False), ((), True)):
            with self.subTest(words=words[:2]), mock.patch("heocr.handwriting_page.gate", return_value=False) as gate:
                heocr.extract(scan(words), tesseract=FAKE)
                self.assertIs(gate.called, asked)

    def test_a_scan_in_several_pictures_left_unread_is_tried_in_pieces(self):
        """With a layer or without one: a page short for its ink gets the second reading."""
        two = [(0, 0, 595, 842, paper()), (0, 0, 595, 842, paper())]
        for words in (garbage(), ()):
            with self.subTest(words=words[:2]), mock.patch.object(reader, "_ocr_photo_pieces", return_value=(None, None)) as pieces:
                doc = heocr.extract(make_pdf([PdfPage(lines=rows(list(words)), rasters=two, invisible=True)]), tesseract=FAKE)
                self.assertIn("ocr_short_for_ink", doc.pages[0].flags)
                self.assertTrue(pieces.called)

    def test_pieces_of_a_scan_with_a_layer_must_read_clearly_more(self):
        """Pointed print averages just under a sure word: a few letters more are no reason to take the pieces."""
        def pieces(longer):
            def read(doc, index, width, height, page_class, signals, *rest, **options):
                doc.blocks.append(Block(kind="text", text="א" * longer, page=index, bbox=[0, 0, 9, 9], source="ocr",
                                        ocr={"mean_confidence": 75.0}))
                doc.pages.append(Page(index, width, height, page_class, "ocr", signals, {}, ["ocr_photo_pieces"]))
                return 75.0, None
            return read

        for layer, longer, taken in ((1.0, 110, False), (1.0, 130, True), (0.0, 110, True)):
            signals = {"invisible_share": layer, "images": 2, "image_coverage": 1.0}
            doc = Document("0" * 64, 0, "pdf", "header")
            doc.blocks.append(Block(kind="text", text="א" * 100, page=0, bbox=[0, 0, 9, 9], source="ocr", ocr={"mean_confidence": 63.0}))
            doc.pages.append(Page(0, 595, 842, "T5", "ocr", signals, {}, ["ocr_short_for_ink"]))
            with self.subTest(layer=layer, longer=longer), mock.patch.object(reader, "_reads_photos", return_value=True), \
                    mock.patch.object(reader, "_ocr_photo_pieces", side_effect=pieces(longer)):
                reader._read_misread_tables_by_pieces(doc, 0, object(), 595, 842, "T5", signals, None, [], (None, 4.0), None, (0, 0, 0))
                self.assertEqual(len(doc.blocks[0].text) == longer, taken)

    def test_a_page_left_with_little_text_is_read_the_other_way_too(self):
        """Its other reading replaces it only with clearly more sure letters."""
        def reading(texts):
            def read(doc, index, page, width, height, page_class, signals, text, flags, *rest, **options):
                words = texts[page_class]
                doc.blocks.append(Block(kind="text", text=words, page=index, bbox=[0, 0, 9, 9], source="ocr",
                                        ocr={"mean_confidence": 90.0}))
                doc.pages.append(Page(index, width, height, page_class, "ocr", signals, {},
                                      list(flags) + (["ocr_short_for_ink"] if page_class == "T5" else [])))
            return read

        few, many = "שלום", " ".join(HEBREW)
        for texts, wins in (({"T5": few, "T4": many}, many), ({"T5": many, "T4": few}, many), ({"T5": many, "T4": many + " עוד"}, many)):
            with self.subTest(wins=texts), mock.patch.object(reader, "_ocr_page", side_effect=reading(texts)):
                doc = heocr.extract(scan(garbage()), tesseract=FAKE)
                self.assertEqual(([b.text for b in doc.blocks], len(doc.pages), doc.pages[0].page_class), ([wins], 1, "T4"))

    def test_ocr_asked_for_reads_the_scan_not_its_layer(self):
        doc, read_as = self.read(scan(ENGLISH), force_ocr=True)
        self.assertEqual((read_as[0], doc.pages[0].page_class), ("T5", "T4"))

    def test_text_that_shows_is_no_layer_behind_a_scan(self):
        doc, read_as = self.read(scan(ENGLISH, invisible=False), force_ocr=True)
        self.assertEqual(read_as, [doc.pages[0].page_class])
        self.assertNotEqual(read_as, ["T5"])


if __name__ == "__main__":
    unittest.main()
