"""Light text on dark boxes is turned for OCR; blacked-out boxes, letters, ticks and pictures are left alone."""
import importlib.util
import unittest
from types import SimpleNamespace

HAVE = importlib.util.find_spec("PIL") is not None and importlib.util.find_spec("numpy") is not None
SCALE = 300 / 72


@unittest.skipUnless(HAVE, "Pillow and NumPy are optional")
class DarkBoxes(unittest.TestCase):
    def setUp(self):
        from PIL import Image, ImageDraw

        self.image = Image.new("L", (900, 700), 250)
        self.draw = ImageDraw.Draw(self.image)

    def seven(self, x, y, level=250, size=30):
        """A drawn 7: strokes, no font needed."""
        self.draw.line((x, y, x + size * 0.6, y, x + size * 0.2, y + size), fill=level, width=5)

    def turn(self):
        from heocr.ocr import darkboxes

        return darkboxes.turn(self.image, SCALE, 250)

    def test_a_number_in_a_dark_square_is_turned(self):
        for fill in (0, 60, 130):
            with self.subTest(fill=fill):
                self.draw.rectangle((400, 300, 470, 370), fill=fill)
                self.seven(426, 320)
                turned, boxes = self.turn()
                self.assertEqual(len(boxes), 1)
                self.assertTrue(all(abs(a - b) <= 2 for a, b in zip(boxes[0], (400, 300, 471, 371))), boxes)
                self.assertGreater(turned.getpixel((408, 308)), 240)  # the fill is paper now
                self.assertLess(turned.getpixel((434, 320)), 60)  # the digit is ink
                self.assertEqual(turned.getpixel((100, 100)), 250)
                self.assertEqual(self.image.getpixel((408, 308)), fill)  # the page itself stays

    def test_a_page_without_such_a_box_is_the_same_image(self):
        self.draw.line((50, 50, 850, 50), fill=0, width=6)
        self.seven(100, 100, level=0)
        turned, boxes = self.turn()
        self.assertIs(turned, self.image)
        self.assertEqual(boxes, [])

    def test_preview_rejects_rules_print_and_solid_fill_before_the_full_pass(self):
        from unittest.mock import patch

        from heocr.pdf.reader import _DarkScan, _read_dark_boxes

        self.draw.rectangle((150, 150, 650, 210), fill=0)
        for x in range(50, 800, 45):
            self.seven(x, 300, level=0)
        self.draw.line((50, 400, 850, 400), fill=0, width=6)
        for mode in ("L", "RGB"):
            scan = _DarkScan(None, self.image.convert(mode), SCALE, None, None, [])
            with patch("heocr.ocr.darkboxes.turn", side_effect=AssertionError("full pass")):
                _read_dark_boxes(None, 0, 0, scan)

    def test_preview_keeps_a_small_section_square_between_samples(self):
        from heocr.ocr.darkboxes import preview

        for shift in range(6):
            self.draw.rectangle((0, 0, 899, 699), fill=250)
            x = 200 + shift
            self.draw.rectangle((x, 240, x + 55, 295), fill=50)
            self.seven(x + 18, 252)
            self.assertIsNotNone(preview(self.image, SCALE), shift)

    def test_a_blacked_out_box_is_left_alone(self):
        self.draw.rectangle((300, 300, 600, 360), fill=0)
        self.assertEqual(self.turn()[1], [])

    def test_the_hole_of_a_large_letter_is_not_text(self):
        self.draw.rectangle((400, 300, 520, 420), fill=0)
        self.draw.rectangle((430, 330, 490, 390), fill=250)
        self.assertEqual(self.turn()[1], [])

    def test_dark_print_of_its_own_on_the_fill_is_not_lost(self):
        self.draw.rectangle((300, 300, 700, 400), fill=130)
        self.seven(330, 330)
        for x in range(400, 660, 40):
            self.seven(x, 330, level=0)
        self.assertEqual(self.turn()[1], [])

    def test_a_light_button_on_a_dark_bar_stays(self):
        self.draw.rectangle((100, 300, 800, 420), fill=30)
        for x in range(140, 440, 40):
            self.seven(x, 340)
        self.draw.rectangle((560, 325, 760, 395), fill=250)
        self.seven(640, 345, level=0)
        turned, boxes = self.turn()
        self.assertEqual(len(boxes), 1)
        self.assertGreater(turned.getpixel((600, 360)), 240)
        self.assertLess(turned.getpixel((648, 345)), 60)
        self.assertLess(turned.getpixel((148, 340)), 60)

    def test_a_shaded_picture_is_no_box(self):
        for x in range(300, 600):
            self.draw.line((x, 300, x, 500), fill=(x - 300) // 2)
        for x in range(330, 560, 50):
            self.seven(x, 380)
        self.assertEqual(self.turn()[1], [])


@unittest.skipUnless(HAVE, "Pillow and NumPy are optional")
class LocalRead(unittest.TestCase):
    def setUp(self):
        from PIL import Image, ImageDraw

        self.image = Image.new("L", (900, 700), 255)
        self.pen = ImageDraw.Draw(self.image)
        self.boxes = [[600, y, 670, y + 70] for y in (100, 230, 360)]
        self.ticks = []
        self.blocks = []

    def lines(self, tick=False):
        from heocr.contract import Block, Line
        from heocr.ocr.tickboxes import TickBox

        for box in self.boxes:
            x, y, right, bottom = [v / SCALE for v in box]
            if tick:
                self.ticks.append(TickBox(tuple(box), "☒", .4, "square"))
            line = Line(("☒ " if tick else "") + "דוגמה לסעיף", [10, y + 1, right if tick else x - 5, bottom - 1], _inserted=tick)
            self.blocks.append(Block("text", text=line.text, lines=[line], source="ocr", bbox=list(line.bbox)))

    def read(self, *values, reader=None, stop=False, cell_lines=None):
        from PIL import Image

        from heocr.ocr import darkboxes

        texts = iter(values)

        class Engine:
            def recognize(self, image, dpi, psm):
                return SimpleNamespace(lines=[SimpleNamespace(text=next(texts))])

        original = Image.new("L", self.image.size, 255)
        for pixels in self.boxes:
            original.paste(self.image.crop(pixels).point(lambda v: 255 - v), pixels)
        return darkboxes.recover(self.blocks, 0, 0, self.image, self.boxes, SCALE, self.ticks, Engine, reader, lambda: stop,
                                 original=original, cell_lines=cell_lines)

    def test_different_numbers_replace_only_their_own_ticks(self):
        from heocr.ocr.tickboxes import TickBox

        self.lines(tick=True)
        other = TickBox((10, 5, 60, 55), "☑", .3, "square")
        self.ticks.append(other)
        self.assertEqual(self.read("1", "2", "3."), (3, 1, [other], []))
        self.assertEqual([b.text for b in self.blocks], ["1 דוגמה לסעיף", "2 דוגמה לסעיף", "3. דוגמה לסעיף"])

    def test_same_marks_even_with_different_stops_are_ticks(self):
        self.lines(tick=True)
        for values in (("7", "7.", "7)"), ("v", "", "4")):
            self.assertEqual(self.read(*values), (0, 0, self.ticks, []))
        self.assertTrue(all(b.text.startswith("☒ ") for b in self.blocks))

    def test_no_target_on_a_different_row_or_between_two_columns(self):
        from copy import deepcopy

        self.lines()
        self.blocks[0].lines[0].bbox[1] -= 22
        self.blocks[0].lines[0].bbox[3] -= 22
        self.blocks.append(deepcopy(self.blocks[1]))
        self.assertEqual(self.read()[0], 0)
        self.assertTrue(all(b.text == "דוגמה לסעיף" for b in self.blocks))

    def test_unmarked_text_and_existing_number_positions_survive(self):
        self.lines()
        block = self.blocks[0]
        line = block.lines[0]
        block.text = line.text = "דוגמה לסעיף 42"
        line.number_boxes = [dict(text="42", start=12, end=14, bbox=[10, 24, 17, 35])]
        before = line.text
        self.assertEqual(self.read("11", "12", "13")[0], 3)
        self.assertEqual(block.text, "11 " + before)
        self.assertEqual(line.to_dict()["number_boxes"][0]["start"], 15)
        self.assertEqual(line.bbox[2], self.boxes[0][2] / SCALE)

    def test_a_single_unidentified_mark_is_not_a_missing_word(self):
        self.boxes = self.boxes[:1]
        self.assertEqual(self.read()[3], [])

    def heading(self):
        self.boxes = [[100, 100, 500, 180]]
        for x in (180, 210, 240, 300, 330, 360):
            self.pen.rectangle((x, 120, x + 18, 155), outline=20, width=4)
        return [v / SCALE for v in self.boxes[0]]

    @staticmethod
    def reader(*texts):
        values = iter(texts)
        return SimpleNamespace(version="test", sha256="a" * 64, read_many=lambda crops: [
            SimpleNamespace(text=next(values), confidence=.98) for _ in crops])

    def read_bar(self, image):
        from heocr.contract import Document, Page
        from heocr.pdf.reader import _DarkScan, _read_dark_boxes

        doc = Document("0" * 64, 1, "png", "synthetic")
        page = Page(0, 216, 168, "T5", "ocr", {}, {"chars_ocr": 0}, [])
        doc.pages.append(page)
        scan = _DarkScan(page, image, SCALE, None, self.reader(*(["כותרת"] * 20)), [])
        _read_dark_boxes(doc, 0, 0, scan)
        return doc

    def test_a_word_crossing_a_shade_boundary_needs_the_whole_bar(self):
        from PIL import ImageDraw

        for direction in (-1, 1):
            for smooth in (True, False):
                with self.subTest(direction=direction, smooth=smooth):
                    image = self.image.copy()
                    pen = ImageDraw.Draw(image)
                    for x in range(100, 800):
                        level = 80 + direction * ((x - 450) // 10)
                        pen.line((x, 200, x, 300), fill=level)
                    if not smooth:
                        # Different upper and lower margins make the far end uncertain.
                        pen.rectangle((104, 202, 130, 209), fill=20)
                    for x in range(290, 615, 29):
                        pen.rectangle((x, 230, x + 17, 265), outline=255, width=4)
                    doc = self.read_bar(image)
                    page = doc.pages[0]
                    self.assertTrue(page.signals.get("ocr_dark_boxes"))
                    if smooth:
                        self.assertEqual([b.text for b in doc.blocks], ["כותרת"])
                        self.assertEqual(doc.blocks[0].bbox, [v / SCALE for v in (100, 200, 800, 301)])
                        self.assertFalse(doc.unread)
                    else:
                        self.assertFalse(doc.blocks)
                        self.assertNotIn("ocr_dark_boxes_read", page.signals)
                        self.assertIn("ocr_dark_box_unread", page.flags)
                        self.assertTrue(doc.unread)
                        self.assertTrue(all(u.reason == "ocr_dark_box_unread" and u.bbox for u in doc.unread))

    def test_a_steep_fade_can_warn_but_cannot_supply_a_word(self):
        from unittest.mock import patch

        from heocr.ocr import darkboxes

        for x in range(100, 800):
            self.pen.line((x, 200, x, 300), fill=25 + (x - 100) * 120 // 700)
        for x in range(320, 560, 28):
            self.pen.rectangle((x, 230, x + 17, 265), outline=255, width=4)
        # No one shade of the fill survived as an ordinary candidate.
        with patch.object(darkboxes, "_fills", return_value=[]):
            doc = self.read_bar(self.image)
        self.assertFalse(doc.blocks)
        self.assertEqual([u.reason for u in doc.unread], ["ocr_dark_box_unread"])
        self.assertEqual(doc.unread[0].bbox, [v / SCALE for v in (100, 200, 800, 301)])

    def test_unruled_table_pieces_cover_only_the_lettering_they_kept(self):
        from heocr.contract import Block, Cell

        box = self.heading()
        cell = Cell("מספר פריט")
        self.blocks = [Block("table", cells=[[cell]], bbox=box, source="ocr")]
        # A continuing fill makes the crop uncertain even without a separate reading.
        from unittest.mock import patch

        with patch("heocr.ocr.darkboxes._uncertain_edge", return_value=True):
            pieces = [(cell, cell.text, box)]
            self.assertFalse(self.read(cell_lines=pieces)[3])
            self.assertIsNone(cell.bbox)
            for lost in ([(cell, cell.text, [0, 0, 10, 10])], [(cell, "שם אחר", box)],
                         [(Cell(cell.text), cell.text, box)], [(cell, cell.text, [24, 24, 65, 43])]):
                self.assertEqual(self.read(cell_lines=lost)[3], [box])

    def test_a_rule_separates_cells_with_the_same_fill(self):
        import numpy as np

        from heocr.ocr.darkboxes import _uncertain_edge

        gray = np.full((150, 700), 250, dtype=np.uint8)
        gray[25:125, 50:650] = 95
        box = [350, 25, 650, 125]
        self.assertTrue(_uncertain_edge(gray, box, SCALE))
        for level in (30, 200):
            gray[25:125, 351:353] = level
            self.assertFalse(_uncertain_edge(gray, box, SCALE))
            gray[50:85, 351:353] = 255
            gray[25:50, 351:353] = gray[85:125, 351:353] = 95
            self.assertTrue(_uncertain_edge(gray, box, SCALE))

    def test_a_flat_bar_must_leave_space_beyond_both_ends_of_the_word(self):
        from PIL import ImageDraw

        for start in (101, 195, 329):
            with self.subTest(start=start):
                image = self.image.copy()
                pen = ImageDraw.Draw(image)
                pen.rectangle((100, 200, 500, 300), fill=25)
                for x in range(start, start + 151, 30):
                    pen.rectangle((x, 230, x + 20, 265), outline=255, width=4)
                doc = self.read_bar(image)
                self.assertEqual([b.text for b in doc.blocks], ["כותרת"] if start == 195 else [])
                self.assertEqual([u.reason for u in doc.unread], [] if start == 195 else ["ocr_dark_box_unread"])

    def test_unoccupied_heading_gets_its_own_location(self):
        box = self.heading()
        self.assertEqual(self.read(reader=self.reader("שם פרטי", "שם פרטי")), (1, 6, [], []))
        self.assertEqual(self.blocks[0].bbox, box)
        self.assertEqual(self.blocks[0].lines[0].text, "שם פרטי")

    def test_only_an_unread_row_of_letters_gets_a_warning(self):
        box = self.heading()
        self.assertEqual(self.read(reader=self.reader("שם פרטי", "שם שני")), (0, 0, [], [box]))
        self.assertEqual(self.read(reader=self.reader(), stop=True), (0, 0, [], []))
        self.assertFalse(self.blocks)

    def test_graphic_with_a_plausible_but_inconsistent_reading_gets_no_warning(self):
        self.boxes = [[100, 100, 500, 180]]
        self.pen.polygon([(130, 123), (195, 140), (130, 155), (142, 140)], fill=20)
        self.assertEqual(self.read(reader=self.reader("שם פרטי", "שם שני")), (0, 0, [], []))

    def test_a_label_already_on_its_own_line_is_neither_repeated_nor_flagged(self):
        from heocr.contract import Block, Line

        self.heading()
        line = Line("שם  פרטי", [25, 45, 116, 54])
        self.blocks = [Block("text", text=line.text, lines=[line], bbox=line.bbox, source="ocr")]
        for other in ("שם שני", "שם פרטי"):
            self.assertEqual(self.read(reader=self.reader("שם פרטי", other)), (0, 0, [], []))
            self.assertEqual([b.text for b in self.blocks], ["שם  פרטי"])

    def test_a_crossing_line_is_never_rewritten_or_duplicated(self):
        from heocr.contract import Block, Line

        self.heading()
        line = Line("מילים משני הצדדים", [10, 25, 170, 36])
        self.blocks = [Block("text", text=line.text, lines=[line], bbox=line.bbox, source="ocr")]
        self.assertEqual(self.read(reader=self.reader()), (0, 0, [], []))
        self.assertEqual([b.text for b in self.blocks], ["מילים משני הצדדים"])

    def test_heading_stays_in_its_first_row_even_if_the_fill_crosses_a_rule(self):
        from heocr.contract import Block, Cell

        x, y, r, bottom = self.heading()
        self.pen.rectangle((180, 158, 330, 176), fill=20)
        self.pen.rectangle((180, 151, 380, 158), fill=255)
        header = Cell("שם", bbox=[x, y, r, y + 12])
        body = Cell("125", bbox=[x, y + 12, r, bottom + 12])
        self.blocks = [Block("table", cells=[[header], [body]], source="ocr", bbox=[x, y, r, bottom + 12])]
        self.assertEqual(self.read(reader=self.reader("שם פרטי", "שם פרטי", "של עובד", "של עובד"))[0], 1)
        self.assertEqual(header.text, "שם פרטי\nשל עובד")
        self.assertEqual(body.text, "125")
        self.assertEqual(len(self.blocks[0].cells), 2)

    def test_vertical_label_replaces_only_complete_fragments(self):
        from heocr.contract import Block, Line

        self.boxes = [[100, 60, 160, 580]]
        for y in range(100, 490, 50):
            self.pen.rectangle((110, y, 146, y + 20), fill=20)
        for i in range(4):
            line = Line("א", [26, 30 + 13 * i, 32, 39 + 13 * i])
            self.blocks.append(Block("text", source="ocr", lines=[line], text=line.text, bbox=line.bbox))
        line = Line("כותרת סמוכה", [50, 35, 150, 42])
        neighbor = Block("text", source="ocr", lines=[line], text=line.text, bbox=line.bbox)
        self.blocks.append(neighbor)
        reader = self.reader("טקסט הפוך", "אחר", "כותרת בצד", "כותרת בצד")
        self.assertEqual(self.read(reader=reader)[0], 1)
        self.assertEqual([b.text for b in self.blocks], ["כותרת בצד", "כותרת סמוכה"])
        self.assertIs(self.blocks[-1], neighbor)

    def test_vertical_label_keeps_a_block_also_containing_body_text(self):
        from heocr.contract import Block, Line

        self.boxes = [[100, 60, 160, 580]]
        lines = [Line("א", [26, 30 + 13 * i, 32, 39 + 13 * i]) for i in range(4)]
        lines.append(Line("טקסט סמוך", [50, 35, 150, 42]))
        self.blocks = [Block("text", source="ocr", lines=lines, text="\n".join(l.text for l in lines))]
        self.assertEqual(self.read(reader=self.reader())[0], 0)
        self.assertEqual(len(self.blocks[0].lines), 5)

    def test_filling_empty_header_clears_only_its_own_unread_warning(self):
        from heocr.contract import Block, Cell
        from heocr.pdf.reader import _refresh_dark_headers

        box = self.heading()
        header = Cell("", bbox=box, flags=["ocr_empty_with_ink"])
        flags = ["table_cells_ink_unread"]
        self.blocks = [Block("table", cells=[[header]], bbox=box, source="ocr", flags=list(flags))]
        first = SimpleNamespace(bbox=box, reason="table_row_ink_unread")
        other = SimpleNamespace(bbox=[10, 10, 30, 20], reason="table_row_ink_unread")
        doc = SimpleNamespace(blocks=self.blocks, unread=[first, other])
        self.assertEqual(self.read(reader=self.reader("שם פרטי", "שם פרטי"))[0], 1)
        _refresh_dark_headers(doc, 0, 0, flags)
        self.assertEqual(doc.unread, [other])
        self.assertEqual(flags, [])
        self.assertEqual(self.blocks[0].flags, [])
        self.assertEqual(header.text, "שם פרטי")
        self.assertNotIn("ocr_empty_with_ink", header.flags)

    def test_a_different_complete_heading_is_not_an_improvement(self):
        from heocr.contract import Block, Cell

        box = self.heading()
        cell = Cell("שם משפחה", bbox=box)
        self.blocks = [Block("table", cells=[[cell]], bbox=box, source="ocr")]
        self.assertEqual(self.read(reader=self.reader("שם פרטי", "שם פרטי"))[0], 0)
        self.assertEqual(cell.text, "שם משפחה")

    def test_a_redacted_or_numeric_header_is_left_alone(self):
        from heocr.contract import Block, Cell

        box = self.heading()
        for cell in (Cell("", bbox=box, flags=["redaction_box"]), Cell("שם 42", bbox=box)):
            self.blocks = [Block("table", cells=[[cell]], bbox=box, source="ocr")]
            self.assertEqual(self.read(reader=self.reader("שם פרטי", "שם פרטי"))[0], 0)


@unittest.skipUnless(HAVE, "Pillow and NumPy are optional")
class PageRead(unittest.TestCase):
    def test_normal_layout_sees_the_original_page_and_a_lone_symbol_is_not_a_word(self):
        from io import BytesIO
        from unittest.mock import Mock, patch

        from PIL import Image, ImageDraw

        import heocr
        from heocr.ocr.tesseract import OcrLine, OcrResult, OcrWord

        image = Image.new("L", (1200, 600), 255)
        pen = ImageDraw.Draw(image)
        pen.rectangle((400, 300, 470, 370), fill=20)
        pen.line((426, 320, 444, 320, 432, 350), fill=255, width=5)
        pen.rectangle((200, 120, 320, 146), fill=10)
        body = BytesIO()
        image.save(body, "PNG", dpi=(300, 300))
        calls = []

        def recognize(page, **kwargs):
            if page.size == image.size:
                calls.append(page.convert("L").getpixel((410, 310)))
            word = OcrWord("כותרת", [200, 120, 320, 146], 96)
            return OcrResult([OcrLine(word.text, word.bbox, [96], words=[word])])

        engine = Mock(lang="heb", psm=3, version="tesseract invented", route=None, failures=0)
        engine.recognize.side_effect = recognize
        with patch("heocr.pdf.reader.engine_for", return_value=engine), patch("heocr.pdf.reader.number_engine_for", return_value=None):
            doc = heocr.extract(body.getvalue(), check_numbers=False, ocr_tick_boxes=False, ocr_recover_lines=False)
        self.assertEqual(heocr.validate(doc.to_dict()), [])
        self.assertTrue(calls)
        self.assertTrue(all(v < 50 for v in calls))
        self.assertEqual(doc.pages[0].signals["ocr_dark_boxes"], 1)
        self.assertNotIn("ocr_dark_box_unread", doc.pages[0].flags)
        self.assertFalse(any(u.reason == "ocr_dark_box_unread" for u in doc.unread))

    def test_misread_tables_get_the_second_reading_before_boxes_are_added(self):
        from io import BytesIO
        from unittest.mock import Mock, patch

        from PIL import Image, ImageDraw

        import heocr
        from heocr.contract import Block, Line, Page
        from heocr.ocr.tesseract import OcrLine, OcrResult, OcrWord
        from heocr.pdf import reader

        image = Image.new("L", (1200, 900), 255)
        pen = ImageDraw.Draw(image)
        rows = (200, 400)
        for y in rows:
            pen.rectangle((800, y, 870, y + 70), fill=20)
            pen.line((826, y + 20, 844, y + 20, 832, y + 50), fill=255, width=5)
            pen.rectangle((420, y + 15, 770, y + 50), fill=10)
        body = BytesIO()
        image.save(body, "PNG", dpi=(300, 300))
        calls = []
        digits = iter(("1", "2"))

        def recognize(page, **kwargs):
            if kwargs.get("psm") == 7:
                calls.append("box")
                return OcrResult([OcrLine(next(digits), [0, 0, 20, 40], [98])])
            words = [OcrWord("קריאה", [420, y + 15, 770, y + 50], 95) for y in rows]
            return OcrResult([OcrLine(w.text, w.bbox, [95], words=[w]) for w in words])

        def pieces(doc, index, width, height, kind, signals, text, flags, rendered, *args, **kwargs):
            calls.append("pieces")
            for y in rows:
                box = [v / rendered[1] for v in (420, y + 15, 770, y + 50)]
                line = Line("מילים מן הקריאה השנייה", box)
                doc.blocks.append(Block("text", line.text, lines=[line], bbox=box, page=index, source="ocr",
                                        ocr={"status": "unverified", "mean_confidence": 99}))
            doc.pages.append(Page(index, width, height, kind, "ocr", dict(signals), {"chars_ocr": 36}, ["ocr_photo_pieces"]))
            kwargs["dark_scans"].append(reader._DarkScan(doc.pages[-1], *rendered, engine, None, []))
            return 99, None

        engine = Mock(lang="heb", psm=3, version="tesseract invented", route=None, failures=0)
        engine.recognize.side_effect = recognize
        with (patch.object(reader, "engine_for", return_value=engine),
              patch.object(reader, "number_engine_for", return_value=None),
              patch.object(reader, "_misread_tables", return_value=True),
              patch.object(reader, "_ocr_photo_pieces", side_effect=pieces)):
            doc = heocr.extract(body.getvalue(), check_numbers=False, ocr_tick_boxes=False, ocr_recover_lines=False,
                                ocr_try_turns=False, ocr_photo_pieces=True)
        self.assertEqual(calls, ["pieces", "box", "box"])
        self.assertIn("ocr_pieces_for_misread_tables", doc.pages[0].flags)
        self.assertEqual(doc.pages[0].signals["ocr_dark_boxes_read"], 2)
        self.assertEqual([b.text for b in doc.blocks], ["1 מילים מן הקריאה השנייה", "2 מילים מן הקריאה השנייה"])
        self.assertEqual(heocr.validate(doc.to_dict()), [])


if __name__ == "__main__":
    unittest.main()
