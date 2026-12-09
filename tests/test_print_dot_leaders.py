"""Transcribing a printed leader uses its ink and keeps nearby numerals intact."""

from io import BytesIO
from unittest import TestCase
from unittest.mock import Mock, patch

from PIL import Image, ImageDraw

import heocr
from heocr.cli import _parser
from heocr.contract import Block, Document, Line
from heocr.ocr.dot_leaders import apply, propose
from heocr.ocr.tesseract import OcrLine, OcrResult, OcrWord


def fixture(*, count=20, missing=None, level=0):
    image = Image.new("L", (580, 340), 250)
    pen = ImageDraw.Draw(image)
    left = [25, 75, 106, 96]
    right = [116 + count * 14, 75, 198 + count * 14, 96]
    for box in (left, right):
        for x in range(box[0], box[2] - 4, 16):
            pen.rectangle((x, box[1], x + 2, box[3] - 1), fill=0)
    for i in range(count):
        if i != missing:
            x = 118 + i * 14
            pen.ellipse((x, 92 - level, x + 3, 95 - level), fill=0)
    raw = OcrLine('מס"ד ... −12.50%', [25, 75, right[2], 96], [95, 95], words=[
        OcrWord('מס"ד', right, 95),
        OcrWord("−12.50%", left, 95),
    ])
    return image, raw


class PrintedDotLeaderTest(TestCase):
    def test_printed_count_and_repair_preserve_number_location_and_logical_order(self):
        for count in (12, 20, 25):
            with self.subTest(count=count):
                image, source = fixture(count=count)
                line = Line("מס״ד. ... −12.50%", source.bbox[:],
                            number_boxes=[{"text": "−12.50%", "start": 10, "end": 17, "bbox": [25, 75, 106, 96]}])
                block = Block(kind="text", source="ocr", text=line.text, lines=[line])
                doc = Document(sha256="fixture", size=0, format="image", format_evidence="fixture")
                expected = "מס״ד " + "." * count + " −12.50%"
                self.assertEqual(apply(doc, [block], {id(line): source}, image, 300), ([count], count - 4))
                self.assertEqual(block.text, expected)
                number, = line.to_dict()["number_boxes"]
                self.assertEqual(line.text[number["start"]:number["end"]], "−12.50%")
                self.assertEqual(number["bbox"], [25, 75, 106, 96])
                self.assertEqual(block.repairs[0]["rule"], "ocr_printed_dot_leaders")
                self.assertEqual(apply(doc, [block], {id(line): source}, image, 300), ([], 0))

    def test_ambiguous_spacing_marks_and_values_stay_as_read(self):
        for kwargs in ({"count": 3}, {"missing": 7}, {"level": 15}):
            with self.subTest(kwargs=kwargs):
                image, source = fixture(**kwargs)
                self.assertEqual(propose(image, 300, source, source.text), [])
        image, source = fixture()
        for text in ('מס"ד ... +12.50%', 'מס"ד , ... −12.50%', 'מס"ד ... −12.50% מס"ד ... −12.50%'):
            with self.subTest(text=text):
                self.assertEqual(propose(image, 300, source, text), [])

    def test_option_uses_scan_records_and_respects_no_repairs(self):
        self.assertFalse(_parser().parse_args(["invented.png"]).ocr_print_dot_leaders)
        self.assertTrue(_parser().parse_args(["invented.png", "--ocr-print-dot-leaders"]).ocr_print_dot_leaders)
        image, raw = fixture()
        png = BytesIO()
        image.save(png, "PNG", dpi=(300, 300))
        for requested, repairs in ((False, True), (True, False), (True, True)):
            with self.subTest(requested=requested, repairs=repairs):
                engine = Mock(lang="heb", psm=3, version="tesseract fixture", route=None, failures=0)
                engine.recognize.return_value = OcrResult([raw])
                with (patch("heocr.pdf.reader.engine_for", return_value=engine),
                      patch("heocr.pdf.reader.number_engine_for", return_value=None),
                      patch("heocr.pdf.reader._taken_by_camera", return_value=False),
                      patch("heocr.pdf.reader.short_for_ink", return_value=(False, 0))):
                    doc = heocr.extract(png.getvalue(), ocr_print_dot_leaders=requested, repairs=repairs,
                                        check_numbers=False, ocr_line_reader=False, ocr_try_turns=False,
                                        ocr_recover_lines=False)
                enabled = requested and repairs
                self.assertEqual(doc.pages[0].signals.get("ocr_printed_dot_leaders"), [20] if enabled else None, (doc.text, doc.pages[0].flags, doc.pages[0].signals))
                if enabled:
                    self.assertIn("." * 20, doc.text)
                self.assertEqual(heocr.validate(doc.to_dict()), [])

    def test_drop_and_print_are_mutually_exclusive(self):
        with self.assertRaisesRegex(ValueError, "Choose either"):
            heocr.extract(b"", ocr_print_dot_leaders=True, ocr_drop_leaders=True)


class GazetteCoverDotLeaderTest(TestCase):
    def read_cover(self, *, masthead="רשומות", title="ספר החוקים", folio="24", level=0, **options):
        sheet, body = fixture(level=level)
        image = Image.new("L", (580, 500), 250)
        image.paste(sheet, (0, 140))
        body.bbox[1] += 140
        body.bbox[3] += 140
        for word in body.words:
            y0, y1 = word.bbox[1], word.bbox[3]
            word.bbox[1], word.bbox[3] = y0 + 140, y1 + 140
        body.words[-1].text = folio
        body.text = 'מס"ד ... ' + folio
        pen = ImageDraw.Draw(image)
        lines = []
        for text, (x0, y0, x1, y1) in ((masthead, (245, 27, 334, 55)), (title, (190, 78, 372, 107))):
            box = [x0, y0, x1, y1]
            for x in range(x0, x1 - 4, 16):
                pen.rectangle((x, y0, x + 4, y1 - 1), fill=0)
            lines.append(OcrLine(text, box, [95], words=[OcrWord(text, box, 95)]))
        png = BytesIO()
        image.save(png, "PNG", dpi=(300, 300))
        engine = Mock(lang="heb", psm=3, version="tesseract fixture", route=None, failures=0)
        engine.recognize.return_value = OcrResult([*lines, body])
        with (patch("heocr.pdf.reader.engine_for", return_value=engine),
              patch("heocr.pdf.reader.number_engine_for", return_value=None),
              patch("heocr.pdf.reader._taken_by_camera", return_value=False),
              patch("heocr.pdf.reader.short_for_ink", return_value=(False, 0))):
            doc = heocr.extract(png.getvalue(), check_numbers=False, ocr_line_reader=False, ocr_try_turns=False,
                                ocr_recover_lines=False, **options)
        self.assertEqual(heocr.validate(doc.to_dict()), [])
        return doc

    def test_default_under_gazette_title_and_explicit_disable(self):
        doc = self.read_cover()
        self.assertIn('מס"ד ' + "." * 20 + " 24", doc.text)
        self.assertEqual(doc.pages[0].signals["ocr_printed_dot_leaders"], [20])
        self.assertNotIn("print_dot_leaders", doc.options["ocr"])
        doc = self.read_cover(ocr_print_dot_leaders=False)
        self.assertNotIn("ocr_printed_dot_leaders", doc.pages[0].signals)
        self.assertIs(doc.options["ocr"]["print_dot_leaders"], False)
        self.assertIsNone(_parser().parse_args(["invented.png"]).ocr_print_dot_leaders)
        self.assertIs(_parser().parse_args(["invented.png", "--no-ocr-print-dot-leaders"]).ocr_print_dot_leaders, False)

    def test_default_requires_paired_headings_folio_and_ink_band(self):
        alternatives = ({"masthead": "חוברת"}, {"title": "גיליון ספר החוקים"}, {"folio": "−24.10%"},
                        {"level": 15}, {"repairs": False}, {"ocr_drop_leaders": True})
        for case in alternatives:
            with self.subTest(case=case):
                doc = self.read_cover(**case)
                self.assertNotIn("ocr_printed_dot_leaders", doc.pages[0].signals)
                self.assertNotIn("." * 20, doc.text)
