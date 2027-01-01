"""``ocr_flag_numbers``: flags for numbers the OCR text may have missed (drawn pages and scripted engines, no
Tesseract). Invented text only."""

import unittest
from io import BytesIO
from unittest import mock

from PIL import Image, ImageDraw

import heocr
from heocr.contract import Block, Cell, Document, Line, Unread
from heocr.ocr.tesseract import OcrLine, OcrResult, OcrWord
from heocr.pdf import numberflags
from heocr.pdf.ocrtables import isolated_cell_text_geometry
from heocr.pdf.reader import _cell_number_boxes, _unrotate_records, _unturn_photo_records

WIDTH, HEIGHT = 1000, 600
HEADING = (600, 80, 900, 120)  # drawn, and read by the scripted page engine
DROPPED = (100, 300, 240, 340)  # drawn, and left out of the page engine's reading


def word_ink(pen, box):
    x0, y0, x1, y1 = box
    for x in range(x0, x1 - 8, 20):
        pen.rectangle((x, y0, x + 12, y1 - 1), fill=0)


def picture(boxes=(HEADING, DROPPED), extra=None):
    page = Image.new("L", (WIDTH, HEIGHT), 255)
    pen = ImageDraw.Draw(page)
    for box in boxes:
        word_ink(pen, box)
    if extra:
        extra(pen)
    return page


def png(image):
    body = BytesIO()
    image.save(body, "PNG")
    return body.getvalue()


def result(*words):
    """An OcrResult of one line from (text, box, confidence) words."""
    if not words:
        return OcrResult([])
    each = [OcrWord(text, list(box), conf) for text, box, conf in words]
    box = [min(w.bbox[0] for w in each), min(w.bbox[1] for w in each), max(w.bbox[2] for w in each), max(w.bbox[3] for w in each)]
    return OcrResult([OcrLine(" ".join(w.text for w in each), box, [w.confidence for w in each], ("1", "1"), each)])


def engine(lang, answer):
    fake = mock.Mock(lang=lang, psm=3, version="tesseract invented", route=None, failures=0)
    fake.recognize.side_effect = lambda image, *args, **kwargs: answer(image)
    return fake


class MissingNumbersTest(unittest.TestCase):
    def missing(self, text, *words):
        found = numberflags.missing_numbers(text, result(*[(w, (0, 0, 10, 10), c) for w, c in words]))
        return [w.text for w in found]

    def test_a_number_the_text_lacks_is_missing(self):
        self.assertEqual(self.missing("עד ימים", ("14", 90)), ["14"])
        self.assertEqual(self.missing("", ("1,250.00", 90), ("7%", 90)), ["1,250.00", "7%"])

    def test_a_number_the_text_has_is_not_however_it_is_punctuated(self):
        self.assertEqual(self.missing("סך 1,250 ₪", ("1250", 90)), [])
        self.assertEqual(self.missing("סך 1 250 ₪", ("1,250", 90)), [])
        self.assertEqual(self.missing("ביום 3.5.2026", ("3.5.2026", 90), ("אבג", 90)), [])

    def test_a_repeated_number_must_be_there_as_often(self):
        self.assertEqual(self.missing("14 ימים", ("14", 90), ("14", 90)), ["14"])

    def test_a_short_number_is_not_found_inside_a_longer_one(self):
        self.assertEqual(self.missing("2500", ("5", 90)), ["5"])

    def test_unsure_readings_and_words_that_are_not_numbers_raise_nothing(self):
        self.assertEqual(self.missing("", ("14", numberflags.MIN_CONFIDENCE - 1), ("a4b", 99), ("|", 99), ("—", 99)), [])


class CellNumbersTest(unittest.TestCase):
    def found(self, text, second, first=()):
        words = result(*[(word, (100 * i, 0, 100 * i + 80, 30), 90.0) for i, word in enumerate(second)])
        read = result(*[(word, box, confidence) for word, box, confidence in first])
        return [w.text for w in numberflags.missing_in_cell(text, words, read)]

    def test_more_numbers_than_the_text_holds(self):
        self.assertEqual(self.found("", ["14"]), ["14"])
        self.assertEqual(self.found("עד 14", ["14", "30"]), ["30"])

    def test_a_digit_read_differently_is_not_a_missing_number(self):
        self.assertEqual(self.found("72%", ["12%"]), [])
        self.assertEqual(self.found("7,721 ₪", ["1,721"]), [])

    def test_a_number_read_over_a_confident_hebrew_word_is_ignored(self):
        self.assertEqual(self.found("ימים", ["027"], first=[("ימים", (0, 0, 80, 30), 91.0)]), [])
        self.assertEqual(self.found("ימים", ["027"], first=[("ימים", (0, 0, 80, 30), 30.0)]), ["027"])
        self.assertEqual(self.found("ימים", ["027"], first=[("ימים", (300, 0, 380, 30), 91.0)]), ["027"])


class RegionTest(unittest.TestCase):
    def test_only_word_shaped_ink_outside_the_words_read_is_a_region(self):
        def clutter(pen):
            pen.line((50, 500, 950, 500), fill=0, width=3)  # a rule across the page
            pen.line((970, 40, 970, 560), fill=0, width=3)  # a rule down the page
            pen.rectangle((400, 420, 401, 421), fill=0)  # a speck
            pen.rectangle((600, 200, 900, 460), fill=40)  # a picture

        rest = numberflags.paint_out(picture(extra=clutter), [HEADING], 4)
        found, capped = numberflags.regions(rest, 40)
        self.assertFalse(capped)
        (box,) = found
        for got, want in zip(box, (DROPPED[0], DROPPED[1], DROPPED[2] - 8, DROPPED[3])):
            self.assertAlmostEqual(got, want, delta=14)

    def test_the_number_of_regions_is_capped(self):
        boxes = [(x, y, x + 60, y + 30) for x in range(20, 900, 150) for y in range(20, 560, 80)]
        found, capped = numberflags.regions(picture(boxes), 30)
        self.assertEqual(len(found), numberflags.MAX_REGIONS)
        self.assertTrue(capped)

    def test_a_blank_page_has_none(self):
        self.assertEqual(numberflags.regions(Image.new("L", (300, 300), 255), 40), ([], False))


class RecordTest(unittest.TestCase):
    def page_engine(self):
        return engine("heb", lambda image: result(("כותרת", HEADING, 92.0)))

    def number_engine(self, text="1,250", confidence=91.0):
        def read(image):
            box = image.convert("L").point(lambda value: 255 if value < 128 else 0).getbbox()
            return result((text, box, confidence)) if box else result()

        return engine("eng", read)

    def extract(self, main, numbers, image=None, **options):
        with mock.patch("heocr.pdf.reader.engine_for", return_value=main), \
             mock.patch("heocr.pdf.reader.number_engine_for", return_value=numbers):
            doc = heocr.extract(png(image or picture()), **options)
        self.assertEqual(heocr.validate(doc.to_dict()), [])
        return doc

    def flags_of(self, doc):
        return [u for u in doc.to_dict()["unread"] if u["reason"] == "number_possibly_missed"]

    def test_it_is_off_by_default(self):
        numbers = self.number_engine()
        doc = self.extract(self.page_engine(), numbers, check_numbers=False)
        self.assertEqual(self.flags_of(doc), [])
        self.assertEqual(numbers.recognize.call_count, 0)
        self.assertNotIn("flag_numbers", doc.options["ocr"])

    def test_ink_outside_the_words_read_gets_a_located_flag_with_both_readings(self):
        doc = self.extract(self.page_engine(), self.number_engine(), ocr_flag_numbers=True)
        (entry,) = self.flags_of(doc)
        self.assertEqual(entry["scope"], "part_line")
        self.assertEqual(entry["page"], 0)
        page = doc.pages[0]
        expected = [v * page.width / WIDTH for v in DROPPED]
        x0, y0, x1, y1 = entry["bbox"]
        overlap = max(0, min(x1, expected[2]) - max(x0, expected[0])) * max(0, min(y1, expected[3]) - max(y0, expected[1]))
        self.assertGreater(overlap, 0.5 * (expected[2] - expected[0]) * (expected[3] - expected[1]))
        self.assertEqual([r["model"] for r in entry["readings"]], ["heb", "eng"])
        self.assertEqual([r["text"] for r in entry["readings"]], ["", "1,250"])

    def test_two_omissions_in_the_same_region_get_separate_word_boxes(self):
        def read(image):
            x0, y0, x1, y1 = image.point(lambda value: 255 if value < 128 else 0).getbbox()
            mid = (x0 + x1) // 2
            return result(("24", (x0, y0, mid, y1), 98.0), ("36", (mid, y0, x1, y1), 98.0))

        doc = self.extract(self.page_engine(), engine("eng", read), ocr_flag_numbers=True)
        left, right = self.flags_of(doc)
        self.assertEqual([left["readings"][1]["text"], right["readings"][1]["text"]], ["24", "36"])
        self.assertEqual(left["bbox"][2], right["bbox"][0])

    def test_word_boxes_locate_numbers_that_the_first_engine_emits(self):
        def read(image):
            return result(("קוד", (800, 80, 900, 120), 90.0),
                          ("24", (640, 80, 690, 120), 99.0),
                          ("R16", (700, 80, 760, 120), 99.0))

        image = picture(boxes=(HEADING,))
        plain = self.extract(engine("heb", read), self.number_engine(), image, check_numbers=False)
        flagged = self.extract(engine("heb", read), self.number_engine(), image,
                               check_numbers=False, ocr_flag_numbers=True)
        self.assertEqual(flagged.text, plain.text)
        self.assertNotIn("number_boxes", plain.blocks[0].to_dict(0)["lines"][0])
        line = flagged.blocks[0].to_dict(0)["lines"][0]
        scale = flagged.pages[0].width / WIDTH
        self.assertEqual(line["number_boxes"],
                         [{"text": "24", "start": 4, "end": 6,
                           "bbox": [round(p * scale, 3) for p in (640, 80, 690, 120)]}])
        line["number_boxes"][0]["start"] = 5
        record = flagged.to_dict()
        record["blocks"][0]["lines"][0] = line
        self.assertTrue(any("number_boxes" in error for error in heocr.validate(record)))

    def test_rectified_cell_word_box_accounts_for_padding_resize_and_offset(self):
        cell = Image.new("L", (200, 100), 255)
        ImageDraw.Draw(cell).rectangle((30, 20, 109, 59), fill=0)
        crop, origin, steps = isolated_cell_text_geometry(cell, 0.5)
        ink = crop.point(lambda value: 255 if value < 128 else 0).getbbox()
        observed = result(("₪450−", ink, 99.0))
        boxes = _cell_number_boxes("₪450−", observed, (origin, steps), (10, 20, 210, 120), 2, (5, 3))
        self.assertEqual(boxes, [{"text": "₪450−", "start": 0, "end": 5, "bbox": [25, 23, 65, 43]}])
        self.assertIsNone(_cell_number_boxes("₪451−", observed, (origin, steps), (10, 20, 210, 120), 2, (5, 3)))

    def test_deskew_and_photo_unturn_restore_grid_and_flag_boxes(self):
        box = [40, 20, 60, 30]

        def number_boxes():
            return [{"text": "15", "start": 0, "end": 2, "bbox": box.copy()}]

        cases = (
            ("deskew", lambda doc: _unrotate_records(doc, 0, 0, 0, 5, (50, 40)),
             [40.91, 19.20, 61.71, 30.91], [38.74, 17.04, 63.87, 33.08], [26.40, 12.92, 37.24, 23.75]),
            ("photo", lambda doc: _unturn_photo_records(doc, 0, 0, 0, 30, (120, 128), (80, 100)),
             [39.68, 1.89, 62.00, 20.56], [36.95, 0, 64.73, 23.29], [29.19, 0, 42.85, 3.73]),
        )
        for name, restore, word_box, cell_box, flag_box in cases:
            with self.subTest(transform=name):
                doc = Document(sha256="f" * 64, size=0, format="image", format_evidence=[])
                line = Line("15", box.copy(), number_boxes=number_boxes())
                cell = Cell("15", bbox=[38, 18, 62, 32], number_boxes=number_boxes())
                flag = Unread("part_line", numberflags.FLAG, page=0, bbox=[25, 15, 35, 25])
                doc.blocks.extend([Block("text", page=0, lines=[line]), Block("table", page=0, cells=[[cell]])])
                doc.unread.append(flag)

                restore(doc)

                self.assertEqual(line.to_dict()["number_boxes"][0]["bbox"], word_box)
                self.assertEqual(cell.to_dict()["number_boxes"], line.to_dict()["number_boxes"])
                self.assertEqual(cell.to_dict()["bbox"], cell_box)
                self.assertEqual(flag.to_dict(),
                                 {"scope": "part_line", "reason": numberflags.FLAG, "page": 0, "bbox": flag_box})

    def test_a_joined_number_uses_only_its_source_word_boxes(self):
        observed = result(("1,", (10, 10, 20, 30), 99.0), ("250", (20, 10, 50, 30), 99.0))
        self.assertEqual(numberflags.number_locations("1,250", observed.lines[0].words, list),
                         [{"text": "1,250", "start": 0, "end": 5, "bbox": [10, 10, 50, 30]}])
        self.assertEqual(numberflags.number_locations("1,252", observed.lines[0].words, list), [])

    def test_word_spans_exclude_punctuation_and_ambiguous_attached_currency(self):
        observed = result(("(€18),", (20, 0, 65, 30), 99.0), ("12₪34", (70, 0, 110, 30), 99.0))
        line = observed.lines[0]
        self.assertEqual(numberflags.number_locations(line.text, line.words, list),
                         [{"text": "€18", "start": 1, "end": 4, "bbox": [20, 0, 65, 30]}])

    def test_the_text_is_the_same_with_and_without_the_flags(self):
        plain = self.extract(self.page_engine(), self.number_engine())
        flagged = self.extract(self.page_engine(), self.number_engine(), ocr_flag_numbers=True)
        self.assertEqual(flagged.text, plain.text)
        self.assertEqual(flagged.markdown, plain.markdown)
        self.assertEqual(flagged.tables_csv(), plain.tables_csv())
        self.assertEqual([b.to_dict(0) for b in flagged.blocks], [b.to_dict(0) for b in plain.blocks])
        self.assertEqual(flagged.pages[0].coverage, plain.pages[0].coverage)
        self.assertEqual(flagged.pages[0].flags, plain.pages[0].flags)

    def test_no_number_in_the_second_reading_no_flag(self):
        for numbers in (self.number_engine("xx"), self.number_engine(confidence=20.0), engine("eng", lambda image: result())):
            self.assertEqual(self.flags_of(self.extract(self.page_engine(), numbers, ocr_flag_numbers=True)), [])

    def test_the_words_read_are_painted_out_of_what_the_second_reader_sees(self):
        numbers = self.number_engine()
        self.extract(self.page_engine(), numbers, ocr_flag_numbers=True, check_numbers=False)
        (crop,) = [call.args[0] for call in numbers.recognize.call_args_list]
        self.assertLess(crop.width, WIDTH / 3)  # the region, not the page
        self.assertEqual(numbers.recognize.call_args.kwargs["psm"], 7)

    def test_without_a_second_model_the_record_says_the_flags_are_unavailable(self):
        main = self.page_engine()
        doc = self.extract(main, main, ocr_flag_numbers=True)
        self.assertIn("number_flags_unavailable", doc.flags)
        self.assertEqual(self.flags_of(doc), [])

    def test_a_document_deadline_allows_number_checks_with_budget(self):
        numbers = self.number_engine()
        plain = self.extract(self.page_engine(), numbers, time_limit=60, check_numbers=False)
        flagged = self.extract(self.page_engine(), numbers, time_limit=60, check_numbers=False,
                               ocr_flag_numbers=True)
        self.assertEqual(plain.text, flagged.text)
        self.assertEqual(numbers.recognize.call_count, 1)
        self.assertEqual(len(self.flags_of(flagged)), 1)

    def test_budget_reports_located_checks_skipped_after_the_critical_line(self):
        from heocr.pdf.reader import _flag_numbers_outside
        from heocr.contract import Document

        doc = Document("0" * 64, 0, "png", "test")
        doc._deadline = 10
        gray = Image.new("L", (600, 400), 255)
        first, critical = (75, 30, 120, 75), (75, 220, 120, 265)
        with mock.patch("heocr.pdf.numberflags.regions", side_effect=lambda *_, priority: (sorted([first, critical], key=priority), False)), \
             mock.patch("heocr.contract._now", side_effect=[0, 10]):
            _flag_numbers_outside(doc, 0, self.number_engine("12"), self.page_engine(), gray,
                                  [], [], 1, [critical])
        (skipped,) = doc.unread
        self.assertEqual(skipped.reason, "number_check_not_run")
        self.assertEqual(skipped.bbox, list(first))

    def test_signed_numbers_in_an_invented_raster(self):
        # The drafted body carries a positive and a negative amount on one line.
        image = Image.new("L", (1400, 1250), 255)
        pen = ImageDraw.Draw(image)
        for box in ((950, 400, 1020, 440), (800, 400, 850, 440),
                    (670, 400, 730, 440), (590, 400, 640, 440)):
            word_ink(pen, box)
        pen.line((850, 420, 865, 420), fill=0, width=3)
        pen.line((858, 413, 858, 427), fill=0, width=3)
        pen.line((640, 420, 656, 420), fill=0, width=3)
        main = engine("heb", lambda crop: result(
            ("סכום", (950, 400, 1020, 440), 95), ("2.25+", (800, 400, 850, 440), 95),
            ("ושינוי", (670, 400, 730, 440), 95), ("3.50−", (590, 400, 640, 440), 95),
        ))
        doc = self.extract(main, None, image, check_numbers=False, ocr_photo_pieces=False)
        self.assertIn("+2.25", doc.text)
        self.assertIn("−3.50", doc.text)
        self.assertNotIn("2.25+", doc.text)
        self.assertTrue(any(r["rule"] == "ocr_sign_order" for b in doc.blocks for r in b.repairs))

    def test_invented_faint_table_records_raw_and_normalized_numbers(self):
        from heocr.contract import Document
        from heocr.pdf.ocrtables import tables_in
        from heocr.pdf.reader import _ocr_tables

        # Redraw the invented faint table's three columns, five rows and wider label column.
        image = Image.new("L", (1400, 1250), 255)
        pen = ImageDraw.Draw(image)
        xs, ys = (136, 506, 841, 1270), (260, 390, 520, 650, 780, 910)
        for y in ys:
            pen.line((xs[0], y, xs[-1], y), fill=90, width=4)
        for x in xs:
            pen.line((x, ys[0], x, ys[-1]), fill=90, width=4)
        for top in ys[:-1]:
            for left in xs[:-1]:
                word_ink(pen, (left + 70, top + 50, left + 245, top + 85))
        doc = Document("0" * 64, 0, "png", "test")
        doc._rtl = True
        doc._ocr_settings = {"flag_numbers": True}
        doc._deadline = 60
        scale = 300 / 72
        grids = tables_in(image, scale)
        self.assertTrue(grids)
        def first_read(crop):
            # The rightmost column is wider and does not contain the amount.
            text = "תיאור" if crop.width > 400 else "2.25+"
            return result((text, (5, 5, 70, 45), 95))

        main = engine("heb", first_read)
        second = self.number_engine("1,250")
        def budget(*_):
            return second if second.recognize.call_count == 0 else None

        with mock.patch("heocr.pdf.reader.number_engine_for", return_value=second), \
             mock.patch("heocr.pdf.reader._bounded_number_flagger", side_effect=budget):
            doc.blocks, _ = _ocr_tables(doc, 0, main, image, scale, grids)
        from heocr.repairs import repair_ocr_sign_order

        repair_ocr_sign_order(doc)
        cells = [cell for block in doc.blocks for row in block.cells for cell in row if cell.text]
        self.assertIn("number_check_not_run", cells[0].flags)
        numeric = [cell for cell in cells if cell.normalized_number]
        self.assertTrue(numeric)
        self.assertNotIn("number_check_not_run", numeric[0].flags)
        self.assertEqual(numeric[0].text, "+2.25")
        self.assertEqual(numeric[0].readings[0]["text"], "2.25+")
        self.assertEqual(numeric[0].normalized_number, {"sign": "+", "digits": "2.25", "unit": ""})
        self.assertEqual(second.recognize.call_count, 1)

    def test_a_table_cell_read_without_its_number_is_flagged_and_keeps_its_text(self):
        xs, ys = (100, 400, 700, 900), (100, 200, 300)

        def ruled(pen):
            for y in ys:
                pen.line((xs[0], y, xs[-1], y), fill=0, width=4)
            for x in xs:
                pen.line((x, ys[0], x, ys[-1]), fill=0, width=4)
            for r in range(2):
                for c in range(3):
                    word_ink(pen, (xs[c] + 40, ys[r] + 30, xs[c] + 180, ys[r] + 70))

        def cell_answer(image):
            return result(("ימים", (180, 10, 198, 40), 90.0))  # away from where the number is read

        main = engine("heb", lambda image: result() if image.width >= WIDTH else cell_answer(image))
        numbers = self.number_engine("14")
        image = picture(boxes=(), extra=ruled)
        plain = self.extract(engine("heb", main.recognize.side_effect), self.number_engine("14"), image, check_numbers=False)
        doc = self.extract(main, numbers, image, ocr_flag_numbers=True, check_numbers=False)
        (table,) = [b for b in doc.blocks if b.kind == "table"]
        flagged = [c for row in table.cells for c in row if "number_possibly_missed" in c.flags]
        self.assertEqual(len(flagged), 6)
        self.assertEqual({c.text for c in flagged}, {"ימים"})
        self.assertEqual([(r["model"], r["text"]) for r in flagged[0].readings], [("heb", "ימים"), ("eng", "14")])
        page_scale = doc.pages[0].width / WIDTH
        record_table = next(b for b in doc.to_dict()["blocks"] if b["kind"] == "table")
        self.assertEqual(record_table["page"], 0)
        for actual, expected in zip(record_table["cells"][0][0]["bbox"], (700, 100, 900, 200)):
            self.assertAlmostEqual(actual, expected * page_scale, delta=1)
        self.assertEqual(doc.text, plain.text)
        self.assertEqual(doc.markdown, plain.markdown)
        self.assertEqual(doc.tables_csv(), plain.tables_csv())
        # The spreadsheet now highlights cells needing review. Values stay verbatim.
        self.assertNotEqual(doc.to_xlsx(), plain.to_xlsx())
        self.assertEqual(heocr.extract(doc.to_xlsx()).tables_csv(), heocr.extract(plain.to_xlsx()).tables_csv())
        self.assertEqual(doc.to_docx(), plain.to_docx())
        self.assertEqual(self.flags_of(doc), [])  # the table's ink is its cells' business

    def test_the_option_needs_ocr(self):
        with self.assertRaisesRegex(ValueError, "needs OCR"):
            heocr.extract(png(picture()), ocr=False, ocr_flag_numbers=True)

    def test_a_reading_that_starts_like_a_path_is_content(self):
        doc = self.extract(self.page_engine(), self.number_engine(), ocr_flag_numbers=True)
        record = doc.to_dict()
        next(u for u in record["unread"] if u["reason"] == "number_possibly_missed")["readings"][1]["text"] = "/2."
        self.assertEqual(heocr.validate(record), [])


if __name__ == "__main__":
    unittest.main()
