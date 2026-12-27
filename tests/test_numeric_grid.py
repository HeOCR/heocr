"""Dense numerical cells, conservative fallback and scan-only option routing."""

from io import BytesIO
import unittest
from unittest.mock import Mock, patch

import heocr
from heocr.cli import _parser
from heocr.ocr.tesseract import OcrLine, OcrResult, OcrWord
from heocr.pdf import numeric_grid
from tests.synth.numeric_scan import mixed_sheet, numeric_sheet, pale_cell_sheet, wide_cell_sheet


def rows(count=20, cols=10, label=None):
    lines = []
    for r in range(count):
        y = 20 + r * 30
        words = [OcrWord(str(1234 + r * 13 + c), [x, y, x + 24, y + 10], 96)
                 for c in range(cols) for x in [25 + 92 * c]]
        if label:
            words.append(OcrWord(label, [900, y, 950, y + 10], 88))
        lines.append(OcrLine(" ".join(w.text for w in words), [25, y, words[-1].bbox[2], y + 10],
                             [w.confidence for w in words], ("1", str(r)), words))
    return OcrResult(lines)


class NumericGridTest(unittest.TestCase):
    def test_boxes_follow_logical_order_and_each_word_survives_once(self):
        result = rows(label="שורה")
        table, rtl = numeric_grid.reconstruct(result, 960, default_rtl=False)
        self.assertTrue(rtl)
        self.assertEqual((len(table.rows), len(table.rows[0])), (20, 11))
        self.assertEqual(table.rows[0][0][0].text, "שורה")
        self.assertEqual(table.rows[0][-1][0].text, "1234")
        self.assertGreater(table.cell_boxes[0][0][0], table.cell_boxes[0][-1][0])
        self.assertCountEqual([id(w) for line in result.lines for w in line.words],
                              [id(w) for row in table.rows for cell in row for piece in cell for w in piece.words])

    def test_wide_sentences_in_ruled_cells_allow_the_numeric_probe(self):
        from heocr.pdf.reader import _automatic_sheet

        for columns in (2, 3):
            for angle in (0, 90, 180, 270):
                image = wide_cell_sheet(columns).rotate(angle, expand=True)
                with self.subTest(columns=columns, angle=angle), patch(
                    "heocr.ocr.table_turns.numeric_turn", return_value=None
                ) as probe:
                    self.assertFalse(_automatic_sheet(Mock(_deadline=None, _ocr_settings={}), 0, Mock(),
                                                      image, 2, 525, 550, "T5", {}, None, []))
                    probe.assert_called_once()

    def test_faint_broken_rules_do_not_veto_supported_tracks(self):
        for length, skew in ((.2, 1), (.25, -1.5), (.3, 2)):
            sheet = pale_cell_sheet(length, skew)
            for turn in (0, 90, 180, 270):
                with self.subTest(length=length, skew=skew, turn=turn):
                    self.assertTrue(numeric_grid.candidate(sheet.rotate(turn, expand=True)))

    def test_mixed_prose_can_request_a_probe_but_cannot_force_a_table(self):
        from heocr.pdf.reader import _automatic_sheet

        for angle in (0, 90, 180, 270):
            image = mixed_sheet().rotate(angle, expand=True)
            with self.subTest(angle=angle), patch("heocr.ocr.table_turns.numeric_turn", return_value=None) as probe:
                self.assertFalse(_automatic_sheet(Mock(_deadline=None, _ocr_settings={}), 0, Mock(),
                                                 image, 2, 480, 525, "T5", {}, None, []))
                probe.assert_called_once()

    def test_prose_without_repeated_tracks_still_skips_orientation_reads(self):
        from heocr.pdf.reader import _automatic_sheet

        for angle in (0, 90, 180, 270):
            image = mixed_sheet(labels=False).rotate(angle, expand=True)
            with self.subTest(angle=angle), patch("heocr.ocr.table_turns.numeric_turn") as probe:
                self.assertFalse(_automatic_sheet(Mock(_deadline=None, _ocr_settings={}), 0, Mock(),
                                                 image, 2, 480, 525, "T5", {}, None, []))
                probe.assert_not_called()

    def test_sparse_columns_and_prose_abstain(self):
        for result in (rows(2), rows(cols=2), rows()):
            if result.words == 200:
                for line in result.lines:
                    for word in line.words:
                        word.text = "prose"
            self.assertIsNone(numeric_grid.reconstruct(result, 960, default_rtl=True))

    def test_rule_removal_is_confined_to_ocr_copy(self):
        from PIL import ImageDraw
        image = numeric_sheet()
        ImageDraw.Draw(image).line((0, 10, 959, 10), fill=0)
        cleaned = numeric_grid._unrule(image, 300)
        self.assertEqual(image.getpixel((300, 10)), 0)
        self.assertEqual(cleaned.getpixel((300, 10)), 255)
        self.assertEqual(image.crop((0, 20, 960, 640)).tobytes(), cleaned.crop((0, 20, 960, 640)).tobytes())

    def test_a_coloured_stamp_is_taken_out_before_the_sheet_is_read(self):
        from PIL import Image, ImageChops, ImageDraw

        sheet = numeric_sheet().convert("RGB")
        ink = Image.new("RGB", sheet.size, "white")
        ImageDraw.Draw(ink).ellipse((300, 200, 620, 420), outline=(60, 80, 200), width=9)
        stamped = ImageChops.multiply(sheet, ink)
        for turn, option in ((0, "colour"), (180, "colour"), (0, False)):
            with self.subTest(turn=turn, option=option):
                stream = BytesIO()
                stamped.rotate(turn).save(stream, "PNG", dpi=(300, 300))
                engine, seen = Mock(lang="heb", psm=3, version="invented", route=None, failures=0), []

                def recognize(image, dpi, psm=3):
                    seen.append(image)
                    return rows(20)

                engine.recognize.side_effect = recognize
                with patch("heocr.pdf.reader.engine_for", return_value=engine), \
                     patch("heocr.pdf.numeric_grid.candidate", return_value=True), \
                     patch("heocr.pdf.scantables.page_boxes", return_value=[]), \
                     patch("heocr.ocr.table_turns.numeric_turn", return_value=turn):
                    doc = heocr.extract(stream.getvalue(), ocr_under_stamps=option, ocr_photo_pieces=False,
                                        ocr_line_reader=False, check_numbers=False)
                page = doc.pages[0]
                self.assertIn("ocr_numeric_grid", page.flags)
                self.assertEqual("ocr_under_stamps_read" in page.flags, bool(option))
                ring = seen[1 if option else 0].convert("L").crop((440, 196, 480, 212))
                self.assertEqual(ring.getextrema()[0] > 200, bool(option))
                if option:
                    (left, top, right, bottom), = page.signals["ocr_under_stamps"]["places"]
                    expected = [340, 220, 660, 440] if turn else [300, 200, 620, 420]
                    for found, wanted in zip((left, top, right, bottom), expected):
                        self.assertAlmostEqual(found, wanted * .24, delta=5)  # a patch has a margin
                self.assertEqual(heocr.validate(doc.to_dict()), [])

    def test_a_page_has_to_be_a_sheet_with_its_stamps_and_without_them(self):
        from PIL import Image, ImageChops, ImageDraw

        ink = Image.new("RGB", numeric_sheet().size, "white")
        ImageDraw.Draw(ink).ellipse((300, 200, 620, 420), outline=(60, 80, 200), width=9)
        stream = BytesIO()
        ImageChops.multiply(numeric_sheet().convert("RGB"), ink).save(stream, "PNG", dpi=(300, 300))
        for stamped, clean, expected in ((2, 20, False), (20, 2, False), (20, 20, True)):  # rows found
            with self.subTest(stamped=stamped, clean=clean):
                engine = Mock(lang="heb", psm=3, version="invented", route=None, failures=0)

                def recognize(image, dpi, psm=3):
                    ring = image.convert("L").crop((440, 196, 480, 212))
                    return rows(stamped if ring.getextrema()[0] < 200 else clean)

                engine.recognize.side_effect = recognize
                engine.recognize_batch.return_value = []  # the last look for lost lines
                with patch("heocr.pdf.reader.engine_for", return_value=engine), \
                     patch("heocr.pdf.numeric_grid.candidate", return_value=True), \
                     patch("heocr.pdf.scantables.page_boxes", return_value=[]), \
                     patch("heocr.ocr.table_turns.numeric_turn", return_value=0):
                    doc = heocr.extract(stream.getvalue(), ocr_under_stamps="colour", ocr_photo_pieces=False,
                                        ocr_line_reader=False, check_numbers=False)
                self.assertEqual("ocr_numeric_grid" in doc.pages[0].flags, expected)

    def test_strong_grid_skips_proposals_and_weak_or_disabled_uses_them(self):
        stream = BytesIO()
        numeric_sheet().save(stream, "PNG", dpi=(300, 300))
        for enabled, count, expected in [(True, 20, True), (True, 2, False), (False, 20, False)]:
            with self.subTest(enabled=enabled, count=count):
                engine = Mock(lang="heb", psm=3, version="invented", route=None, failures=0)
                engine.recognize.side_effect = lambda *args, **kwargs: rows(count)
                proposer = Mock(record={"name": "tableformer"})
                proposer.page_tables.return_value = []
                with patch("heocr.pdf.reader.engine_for", return_value=engine), \
                     patch("heocr.tableformer.TableFormerProposer", return_value=proposer):
                    doc = heocr.extract(stream.getvalue(), tables="tableformer", tables_models="unused",
                                        ocr_numeric_grid=enabled, ocr_scan_tables=False, ocr_try_turns=False,
                                        ocr_photo_pieces=False, ocr_line_reader=False, check_numbers=False)
                self.assertEqual(proposer.page_tables.called, not expected)
                self.assertEqual("ocr_numeric_grid" in doc.pages[0].flags, expected)
                if expected:
                    table, = [b for b in doc.blocks if b.kind == "table"]
                    self.assertEqual((len(table.cells), len(table.cells[0])), (20, 10))
                    self.assertIn("ocr_numeric_grid", table.flags)
                    self.assertEqual(heocr.validate(doc.to_dict()), [])

    def test_words_read_in_the_ruling_are_dropped_from_the_table(self):
        from PIL import Image, ImageDraw

        from heocr.pdf.ocrrows import Piece

        page = Image.new("L", (960, 640), 235)
        draw = ImageDraw.Draw(page)
        draw.line([(0, 139), (960, 139)], 40)  # rulings, a speck and a real letter
        draw.line([(325, 0), (325, 640)], 40)
        draw.point((130, 200), 40)
        draw.line([(640, 319), (648, 319), (648, 330)], 20, 2)
        draw.line([(824, 504), (829, 504)], 40)  # a black dash and a faint one
        draw.line([(824, 564), (829, 564)], 190)
        table, _ = numeric_grid.reconstruct(rows(), 960, default_rtl=False)

        def add(row, column, *words):
            words = [OcrWord(text, box, 60) for text, box in words]
            line = OcrLine(" ".join(w.text for w in words), words[0].bbox, [60] * len(words), ("2", "1"), words)
            table.rows[row][column].append(Piece(line, words))

        number = "7,310", [480, 320, 510, 330]
        add(2, 3, ("₪", [325, 80, 325.5, 98]))  # these four go
        add(4, 5, ("2", [500, 139, 530, 139.5]))
        add(6, 1, (":", [130, 200, 130.4, 200.4]))
        add(8, 3, ("₪", [325, 250, 325.5, 262]), ("|", [325, 263, 325.5, 280]))
        add(10, 3, ("--", [340, 324, 350, 324.5]))  # a dash
        add(10, 5, number, ("|", [470, 318, 470.5, 334]))  # beside a real word
        add(10, 6, ("ו", [646, 320, 646.5, 329]))  # on real print
        add(12, 4, (".", [400, 380, 401, 381]))  # a dot
        add(16, 8, ("₪", [824, 504, 829, 504.5]))  # dashes that OCR took for other signs
        add(18, 8, (":", [824, 564, 829, 564.5]))
        add(14, 5, ("₪", [515, 440, 523, 450]))  # a sign of ordinary size
        add(16, 6, ("total", [580, 499, 610, 499.5]))  # a word whose box is wrong

        def texts(t):
            return [[[piece.text for piece in cell] for cell in row] for row in t.rows]

        before = texts(table)
        out, dropped = numeric_grid.without_thin_words(table, page)
        self.assertEqual(dropped, 5)
        self.assertEqual(texts(table), before)  # the table given is left as it was
        for row, column in ((2, 3), (4, 5), (6, 1), (8, 3)):
            before[row][column].pop()
        self.assertEqual(texts(out), before)
        self.assertEqual((out.cell_boxes, out.lines), (table.cell_boxes, table.lines))
        self.assertEqual(numeric_grid.without_thin_words(out, page), (out, 0))

    def test_requires_ocr(self):
        self.assertTrue(_parser().parse_args(["--ocr-numeric-grid", "scan.pdf"]).ocr_numeric_grid)
        with self.assertRaisesRegex(ValueError, "ocr_numeric_grid needs OCR"):
            heocr.extract(b"", ocr=False, ocr_numeric_grid=True)
