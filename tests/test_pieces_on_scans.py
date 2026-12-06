"""A scan whose tables the ordinary reading reports as misread is read piece by piece too (heocr.pdf.reader): a scripted
ordinary reading, made-up detector and reader, invented text only."""

import math
import unittest
from io import BytesIO
from unittest import mock

from PIL import Image, ImageDraw, ImageFont

import heocr
from heocr.contract import Block, Cell, Line, Page, Unread
from heocr.ocr import pieces
from heocr.ocr.pieces import Piece
from heocr.ocr.tesseract import OcrLine
from heocr.pdf import reader
from tests.test_photo_pieces import Reader

LINES = [Piece((600, 250 + 60 * k), 900, 30, 0.0) for k in range(3)]
READ = ["ראשונה אחת", "שנייה שתיים", "שלישית שלוש"]


def scan() -> Image.Image:
    """A flat scan: one level of paper everywhere."""
    page = Image.new("L", (1200, 1600), 255)
    ImageDraw.Draw(page).rectangle((150, 235, 1050, 265), fill=0)
    return page


def ordinary(text: str, reasons=(), confidence=90.0):
    def read(doc, index, page, width, height, page_class, signals, page_text, flags, rendered=None, **options):
        doc.blocks.append(Block(kind="text", text=text, page=index, bbox=[10.0, 10.0, 90.0, 40.0], source="ocr",
                                ocr={"status": "unverified", "mean_confidence": confidence}))
        doc.unread.extend(Unread(scope="block", reason=reason, page=index) for reason in reasons)
        doc.pages.append(Page(index, width, height, page_class, "ocr", dict(signals), {"chars_total": 0, "chars_read": len(text)}, list(flags)))

    return read


class PiecesOnScansTest(unittest.TestCase):
    found = LINES

    def extract(self, once, engine, image=None, *, dpi=200, **options):
        body = BytesIO()
        (image or scan()).save(body, "PNG", dpi=(dpi, dpi))
        detector = mock.Mock()
        detector.find.side_effect = lambda image: self.found
        options.setdefault("ocr_try_turns", False)
        with mock.patch.object(reader, "engine_for", return_value=engine), mock.patch.object(reader, "number_engine_for", return_value=None), \
                mock.patch.object(reader, "_ocr_page_once", once), mock.patch.object(pieces, "detector_for", return_value=detector):
            doc = heocr.extract(body.getvalue(), check_numbers=False, **options)
        self.assertEqual(heocr.validate(doc.to_dict()), [])
        return doc

    def test_misread_table_cells_send_the_page_to_the_piece_reader(self):
        for reason in ("table_cell_garbled", "table_cell_not_a_number"):
            with self.subTest(reason=reason):
                engine = Reader(list(READ))
                doc = self.extract(ordinary("טקסט", [reason]), engine)
                self.assertEqual([line.text for block in doc.blocks for line in block.lines], READ)
                self.assertIn("ocr_pieces_for_misread_tables", doc.pages[0].flags)
                self.assertEqual(len(doc.pages), 1)
                self.assertEqual([u.reason for u in doc.unread], [])  # what the replaced reading reported goes with it

    def test_photo_retry_keeps_signers_with_explicit_captions(self):
        self.found = [Piece((x, y), 140, 30, 0.0) for y in (250, 287) for x in (850, 350)]
        engine = Reader(["ליה נווה", "אדם ורדי", "חתימת המשכירה", "חתימת השוכר"])
        doc = self.extract(ordinary("טקסט", ["table_cell_garbled"]), engine)
        self.assertEqual([block.text for block in doc.blocks], ["ליה נווה\nחתימת המשכירה", "אדם ורדי\nחתימת השוכר"])

    def test_proposed_field_row_is_joined_only_in_the_reading_that_survives(self):
        def scan_read(check):
            def read(doc, index, page, width, height, page_class, signals, page_text, flags, *args, **options):
                reasons = ["table_cell_garbled"] if check else []
                ordinary("מספר חשבון:", reasons)(doc, index, page, width, height, page_class, signals, page_text, flags)
                caption = Line("מספר חשבון:", [180.0, 40.0, 280.0, 52.0])
                number = Line("123456", [90.0, 40.0, 130.0, 52.0],
                              number_boxes=[{"text": "123456", "start": 0, "end": 6, "bbox": [90.0, 40.0, 130.0, 52.0]}])
                doc.blocks[-1].lines = [caption]
                doc.blocks[-1].ocr.update(engine="tesseract", words=2, mean_confidence=70.0)
                doc.blocks.append(Block("text", number.text, page=index, bbox=number.bbox, source="ocr", lines=[number],
                                        ocr={"status": "unverified", "engine": "tesseract", "words": 1, "mean_confidence": 95.0},
                                        checks={"number_readings": [{"first": "123455", "second": "123456",
                                                                     "first_confidence": 52.0, "second_confidence": 95.0}]}))
                sources = {id(caption): OcrLine(caption.text, caption.bbox, [80.0, 60.0]),
                           id(number): OcrLine(number.text, number.bbox, [95.0], numbers_replaced=1)}
                return [(caption, number, False)], sources
            return read

        kept = self.extract(scan_read(False), Reader([]))
        (line,) = kept.blocks[0].lines
        self.assertEqual(line.text, "מספר חשבון: 123456")
        self.assertEqual(line.text[line.number_boxes[0]["start"]:line.number_boxes[0]["end"]], "123456")
        self.assertEqual(len(kept.blocks), 1)
        self.assertEqual(kept.blocks[0].checks["number_readings"], [{"first": "123455", "second": "123456",
                                                                  "first_confidence": 52.0, "second_confidence": 95.0}])
        self.assertEqual(kept.blocks[0].ocr["words"], 3)
        self.assertEqual(kept.blocks[0].ocr["mean_confidence"], 78.33)
        self.assertEqual(kept.blocks[0].ocr["number_words_replaced"], 1)
        retried = self.extract(scan_read(True), Reader(list(READ)))
        self.assertEqual([line.text for block in retried.blocks for line in block.lines], READ)
        self.assertIn("ocr_pieces_for_misread_tables", retried.pages[0].flags)

    def test_a_table_made_of_some_of_its_columns_is_read_again(self):
        rows = [(name, str(12 + k), str(340 + k), str(900 + k)) for k, name in enumerate(("כוסות", "ספרים", "מדפים", "ערכות", "מנורות"))]
        centres = (1050, 750, 450, 150)
        self.found = [Piece((x, 300 + 70 * k), 130, 34, 0.0) for k in range(5) for x in centres]
        points = 72 / 200

        def box(x, k):
            return [v * points for v in (x - 60, 283 + 70 * k, x + 60, 317 + 70 * k)]

        def read(doc, index, page, width, height, page_class, signals, page_text, flags, *rest, **options):
            ocr = {"status": "unverified", "mean_confidence": 71.0}
            bounds = [*box(centres[-1], 0)[:2], *box(centres[0], 4)[2:]]
            doc.blocks.append(Block(kind="table", page=index, bbox=bounds, source="ocr", flags=["unruled_table"],
                                    cells=[[Cell(row[0]), Cell(row[3])] for row in rows], ocr=ocr))  # the names and the sums only
            for column in (1, 2):
                lines = [Line(row[column], box(centres[column], k)) for k, row in enumerate(rows)]
                doc.blocks.append(Block(kind="text", page=index, bbox=[*lines[0].bbox[:2], *lines[-1].bbox[2:]], source="ocr",
                                        text="\n".join(line.text for line in lines), lines=lines, ocr=ocr))
            doc.pages.append(Page(index, width, height, page_class, "ocr", dict(signals), {"chars_total": 0, "chars_read": 60}, list(flags)))

        doc = self.extract(read, Reader([value for row in rows for value in row]))
        self.assertIn("ocr_pieces_for_misread_tables", doc.pages[0].flags)
        (table,) = [block for block in doc.blocks if block.kind == "table"]
        self.assertEqual([tuple(cell.text for cell in row) for row in table.cells], rows)

    def test_loose_cells_between_table_fragments_retry_a_faint_shallow_scan(self):
        angle, dpi = .45, 300
        image = Image.new("L", (1400, 1800), 247)
        pen = ImageDraw.Draw(image)
        font = ImageFont.load_default(size=40)
        rows = [(str(120 + row), str(37 + row), str(260 + row)) for row in range(8)]
        positions = (1150, 700, 250)
        pitch = 82
        radians = math.radians(angle)
        slope = math.tan(radians)
        to_points = 72 / dpi

        def box(x, y):
            return [v * to_points for v in (x - 35, y - 18, x + 35, y + 18)]

        self.found = []
        row_boxes = []
        for row, values in enumerate(rows):
            y = 350 + row * pitch
            boxes = []
            for x, value in zip(positions, values, strict=True):
                pen.text((x, y), value, fill=155, anchor="mm", font=font)
                tilted_y = y + slope * (image.width / 2 - x)
                boxes.append(box(x, tilted_y))
                self.found.append(Piece((x, tilted_y), 120, 36, -radians))
            row_boxes.append(boxes)
        image = image.rotate(angle, resample=Image.Resampling.BICUBIC, fillcolor=247)

        def read(doc, index, page, width, height, page_class, signals, page_text, flags, *rest, **options):
            doc.pages.append(Page(index, width, height, page_class, "ocr", dict(signals),
                                  {"chars_total": 0, "chars_read": sum(len(value) for row in rows for value in row)},
                                  list(flags)))
            ocr = {"status": "unverified", "mean_confidence": 71.0}
            for start, end in ((0, 4), (5, 8)):
                boxes = [b for row in row_boxes[start:end] for b in row]
                bounds = [fn(b[i] for b in boxes) for i, fn in enumerate((min, min, max, max))]
                doc.blocks.append(Block(kind="table", page=index, bbox=bounds, source="ocr", flags=["unruled_table"],
                                        cells=[[Cell(value) for value in row] for row in rows[start:end]], ocr=ocr))
            for value, bounds in zip(rows[4], row_boxes[4], strict=True):
                doc.blocks.append(Block(kind="text", page=index, bbox=bounds, source="ocr", text=value,
                                        lines=[Line(value, bounds)], ocr=ocr))

        engine = Reader([value for row in rows for value in row])
        result = self.extract(read, engine, image, dpi=dpi)
        self.assertIn("ocr_pieces_for_misread_tables", result.pages[0].flags)
        (table,) = [block for block in result.blocks if block.kind == "table"]
        self.assertEqual([tuple(cell.text for cell in row) for row in table.cells], rows)

    def ruled(self, cells, *, drawn, table_flags=()):
        """An ordinary reading with a table drawn with lines and some misread cells, and its page with or without those lines."""
        image = Image.new("L", (1200, 1600), 255)
        pen = ImageDraw.Draw(image)
        xs, ys = (100, 400, 700, 1000), (200, 280, 360, 440, 520)
        if drawn:
            for x in xs:
                pen.line((x, ys[0], x, ys[-1]), width=3)
            for y in ys:
                pen.line((xs[0], y, xs[-1], y), width=3)
        self.found = [Piece(((a + b) / 2, (c + d) / 2), 180, 34, 0.0) for c, d in zip(ys, ys[1:]) for b, a in zip(xs[::-1], xs[-2::-1])]
        for piece in self.found:
            pen.rectangle((piece.centre[0] - 80, piece.centre[1] - 12, piece.centre[0] + 80, piece.centre[1] + 12), fill=0)

        def read(doc, index, page, width, height, page_class, signals, page_text, flags, *rest, **options):
            doc.blocks.append(Block(kind="table", page=index, bbox=[36.0, 72.0, 360.0, 187.2], source="ocr", flags=["ocr_unverified", *table_flags],
                                    cells=[[Cell(text) for text in row] for row in cells], ocr={"status": "unverified", "mean_confidence": 70.0}))
            doc.unread += [Unread(scope="block", reason="table_cell_garbled", page=index)] * 4
            doc.pages.append(Page(index, width, height, page_class, "ocr", dict(signals), {"chars_total": 0, "chars_read": 60}, list(flags)))

        return read, image

    def test_the_pieces_are_put_into_the_cells_of_a_table_drawn_with_lines(self):
        cells = [["שם", "עיר", "רחוב"], ["גלית", "רמלה", "הדקל"], ["אורן", "עכו", "הזית"], ["נועה", "לוד", "התמר"]]
        read, image = self.ruled([[text[::-1] for text in row] for row in cells], drawn=True)
        doc = self.extract(read, Reader([text for row in cells for text in row]), image)
        (table,) = [block for block in doc.blocks if block.kind == "table"]
        self.assertEqual([[cell.text for cell in row] for row in table.cells], cells)
        self.assertIn("ruled_table", table.flags)
        self.assertIn("ocr_pieces_for_misread_tables", doc.pages[0].flags)

    def test_a_table_drawn_with_lines_is_not_given_up_for_pieces_without_its_cells(self):
        cells = [["שם", "עיר", "רחוב"], ["גלית", "רמלה", "הדקל"], ["אורן", "עכו", "הזית"], ["נועה", "לוד", "התמר"]]
        read, image = self.ruled(cells, drawn=False)
        doc = self.extract(read, Reader([text for row in cells for text in row]), image)
        self.assertNotIn("ocr_pieces_for_misread_tables", doc.pages[0].flags)
        (table,) = doc.blocks
        self.assertEqual([[cell.text for cell in row] for row in table.cells], cells)

    def test_a_table_with_lines_between_its_rows_only_gives_way_to_the_pieces(self):
        cells = [["שם", "עיר", "רחוב"], ["גלית", "רמלה", "הדקל"], ["אורן", "עכו", "הזית"], ["נועה", "לוד", "התמר"]]
        read, image = self.ruled([[text[::-1] for text in row] for row in cells], drawn=False)

        def rows_only(doc, *rest, **options):
            read(doc, *rest, **options)
            doc.blocks[-1].flags.append("table_horizontal_rules")

        doc = self.extract(rows_only, Reader([text for row in cells for text in row]), image)
        self.assertIn("ocr_pieces_for_misread_tables", doc.pages[0].flags)
        (table,) = [block for block in doc.blocks if block.kind == "table"]
        self.assertEqual([[cell.text for cell in row] for row in table.cells], cells)

    def test_a_table_that_left_ink_unread_in_its_cells_gives_way_to_the_pieces(self):
        cells = [["שם", "עיר", "רחוב"], ["גלית", "רמלה", "הדקל"], ["אורן", "עכו", "הזית"], ["נועה", "לוד", "התמר"]]
        read, image = self.ruled([[text if k else "" for k, text in enumerate(row)] for row in cells], drawn=False,
                                 table_flags=["ruled_table", "table_cells_ink_unread"])
        doc = self.extract(read, Reader([text for row in cells for text in row]), image)
        self.assertIn("ocr_pieces_for_misread_tables", doc.pages[0].flags)

    def test_lines_that_only_frame_blocks_of_text_give_way_to_the_pieces(self):
        cells = [["שם", "עיר", "רחוב"], ["גלית", "רמלה", "הדקל"], ["אורן", "עכו", "הזית"], ["נועה", "לוד", "התמר"]]
        tall = [[text + "\n" * reader.FRAME_LINES for text in row] for row in cells]  # cells of many lines: the lines are a frame
        read, image = self.ruled(tall, drawn=False, table_flags=["ruled_table"])
        doc = self.extract(read, Reader([text for row in cells for text in row]), image)
        self.assertIn("ocr_pieces_for_misread_tables", doc.pages[0].flags)

    def test_a_tinted_page_with_a_straight_closed_grid_is_no_photo(self):
        image = Image.new("L", (1200, 1600), 255)
        pen = ImageDraw.Draw(image)
        for k in range(16):  # a picture: many tones
            pen.rectangle((100 + 60 * k, 900, 160 + 60 * k, 1500), fill=40 + 12 * k)
        signals, flags = {"image_format": "png"}, []
        self.assertFalse(reader._ruled_straight((image, 200 / 72), signals, flags))
        for x in (100, 400, 700, 1000):
            pen.line((x, 200, x, 520), width=3)
        for y in (200, 280, 360, 440, 520):
            pen.line((100, y, 1000, y), width=3)
        self.assertTrue(reader._ruled_straight((image, 200 / 72), signals, flags))
        self.assertFalse(reader._ruled_straight((image, 200 / 72), {"image_format": "jpeg"}, ["dpi_assumed"]))
        shade = Image.linear_gradient("L").resize(image.size).point(lambda v: 150 + v // 3)  # a photo held straight: its light falls off
        photo = Image.composite(shade, image, image.point(lambda v: 255 if v == 255 else 0))
        self.assertFalse(reader._ruled_straight((photo, 200 / 72), signals, flags))

    def test_a_page_that_reads_well_is_not_touched(self):
        engine = Reader([])
        doc = self.extract(ordinary("טקסט", ["ocr_short_for_ink"]), engine)
        self.assertEqual(engine.batches, 0)
        self.assertEqual([block.text for block in doc.blocks], ["טקסט"])
        self.assertNotIn("ocr_photo_pieces", doc.pages[0].flags)

    def test_a_page_with_boxes_found_by_their_ink_keeps_the_reading_that_has_them(self):
        def read(doc, index, page, width, height, page_class, signals, *rest, **options):
            ordinary("☒ כן", ["table_cell_garbled"])(doc, index, page, width, height, page_class, {**signals, "ocr_checkboxes": {}}, *rest, **options)
        doc = self.extract(read, Reader(list(READ)))
        self.assertEqual(doc.text.strip(), "☒ כן")
        self.assertNotIn("ocr_pieces_for_misread_tables", doc.pages[0].flags)

    def test_the_ordinary_reading_stays_when_it_has_far_more_sure_letters(self):
        engine = Reader(list(READ))
        doc = self.extract(ordinary("מילה " * 40, ["table_cell_garbled"]), engine)
        self.assertEqual(engine.batches, 1)  # the pieces were read ...
        self.assertEqual([block.text for block in doc.blocks], ["מילה " * 40])  # ... and not kept
        self.assertEqual([u.reason for u in doc.unread], ["table_cell_garbled"])
        self.assertNotIn("ocr_pieces_for_misread_tables", doc.pages[0].flags)

    def test_unreadable_pieces_leave_the_ordinary_reading(self):
        engine = Reader(["א", "ב", "ג"], confidence=20.0)
        doc = self.extract(ordinary("טקסט", ["table_cell_garbled"]), engine)
        self.assertEqual([block.text for block in doc.blocks], ["טקסט"])
        self.assertEqual(len(doc.pages), 1)
        self.assertEqual([u.reason for u in doc.unread], ["table_cell_garbled"])

    def unconfirmed(self, numbers):
        """``lone.confirm_lines`` as if nothing had borne out the given numbers."""
        def mark(engine, gray, lines, other=None):
            for line in lines:
                for word in line.words:
                    word.unconfirmed = word.text in numbers
        return mock.patch.object(reader.lone, "confirm_lines", side_effect=mark)

    def test_figures_of_a_recovered_table_that_nothing_bears_out_are_flagged(self):
        self.found = [Piece((x, 300 + 60 * row), 200, 30, 0.0) for row in range(5) for x in (1000, 600, 200)]
        texts = [f"{name}{row}" for row in range(5) for name in ("שם", "1", "2")]
        with self.unconfirmed({"13"}):
            doc = self.extract(ordinary("טקסט", ["table_cell_garbled"]), Reader(texts))
        (table,) = [block for block in doc.blocks if block.kind == "table"]
        self.assertEqual([cell.text for row in table.cells for cell in row if "table_figures_unconfirmed" in cell.flags], ["13"])
        self.assertIn("table_figures_unconfirmed", table.flags)
        self.assertIn("table_figures_unconfirmed", doc.pages[0].flags)
        self.assertEqual(doc.pages[0].signals["ocr_table_figures_unconfirmed"], 1)
        with self.unconfirmed(set()):
            doc = self.extract(ordinary("טקסט", ["table_cell_garbled"]), Reader(texts))
        self.assertNotIn("table_figures_unconfirmed", str(doc.to_dict()))

    def test_rows_that_are_no_table_are_flagged_line_by_line(self):
        self.found = [Piece((x, 300 + 60 * row), 300, 30, 0.0) for row in range(2) for x in (900, 300)]
        with self.unconfirmed({"17"}):
            doc = self.extract(ordinary("טקסט", ["table_cell_garbled"]), Reader(["תפוז", "12", "אגס", "17"]))
        (block,) = doc.blocks
        self.assertEqual([line.get("flags") for line in block.to_dict(0)["lines"]], [None, ["table_figures_unconfirmed"]])
        self.assertIn("table_figures_unconfirmed", block.flags)
        self.assertEqual(block.checks["figures_unconfirmed"], [{"line": 1, "text": "17"}])

    GOODS = [("שולחן", "3", "380", "1,140"), ("כיסא", "16", "95", "1,520"), ("מדף", "2", "610", "1,220"), ("ארון", "9", "350", "350")]

    def goods(self):
        self.found = [Piece((x, 300 + 60 * row), 160, 30, 0.0) for row in range(4) for x in (1050, 750, 450, 150)]
        return [text for row in self.GOODS for text in row]

    def test_a_row_of_a_price_list_that_does_not_multiply_up_is_flagged(self):
        with self.unconfirmed({"380", "350"}):  # a right figure nothing bore out, and the row that is wrong
            doc = self.extract(ordinary("טקסט", ["table_cell_garbled"]), Reader(self.goods()))
        (table,) = [block for block in doc.blocks if block.kind == "table"]
        self.assertEqual([[cell.text for cell in row if "table_figures_unconfirmed" in cell.flags] for row in table.cells],
                         [[], [], [], ["9", "350", "350"]])
        self.assertEqual(doc.pages[0].signals["ocr_table_figures_unconfirmed"], 3)
        with self.unconfirmed({"380"}), mock.patch.object(reader, "ARITHMETIC_CLEARS", False):
            doc = self.extract(ordinary("טקסט", ["table_cell_garbled"]), Reader(self.goods()))
        self.assertEqual(doc.pages[0].signals["ocr_table_figures_unconfirmed"], 4)

    def test_one_misread_cell_in_a_good_table_leaves_the_page_alone(self):
        def table(cells):
            return [Block(kind="table", cells=[[Cell("מילה")] * cells], page=0)]
        bad = [Unread(scope="block", reason="table_cell_garbled", page=0)]
        for cells, misread, fires in ((30, 1, False), (30, 2, False), (30, 3, True), (120, 3, False), (120, 4, True), (5, 1, True), (0, 1, True), (30, 0, False)):
            with self.subTest(cells=cells, misread=misread):
                self.assertEqual(reader._misread_tables(table(cells), bad * misread), fires)

    def test_the_switch_that_turns_the_photo_reader_off_covers_scans_too(self):
        engine = Reader([])
        doc = self.extract(ordinary("טקסט", ["table_cell_garbled"]), engine, ocr_photo_pieces=False)
        self.assertEqual(engine.batches, 0)
        self.assertEqual([block.text for block in doc.blocks], ["טקסט"])


if __name__ == "__main__":
    unittest.main()
