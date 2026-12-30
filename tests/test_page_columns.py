"""Two columns of text on a scanned page keep their whole-page OCR: drawn pages and a scripted engine, invented text only."""

from io import BytesIO
import random
import unittest
from unittest.mock import Mock, patch

import heocr
import numpy as np
from PIL import Image, ImageDraw

from heocr.contract import Block, Cell, Line
from heocr.ocr.tesseract import OcrLine, OcrResult, OcrWord
from heocr.pdf import ocrrows, page_columns, reader

SIZE = 1000, 1400
LEFT, RIGHT = (60, 480), (520, 940)
ROWS = range(200, 1200, 25)


def print_word(draw, x0, x1, y):
    """A word of upright strokes with white between them."""
    for x in range(x0, max(x0 + 1, x1 - 2), 7):
        draw.rectangle((x, y, x + 2, y + 11), fill=40)
        draw.rectangle((x, y, x + 5, y + 1), fill=40)


def words(draw, x0, x1, y, seed=0):
    """A line of running text from ``x0`` to ``x1``: words a normal space apart."""
    rng, x = random.Random(1000 * y + x0 + seed), x0
    while x < x1:
        end = min(x1, x + rng.randint(25, 70))
        print_word(draw, x, end, y)
        x = end + 9


def cells(draw, columns, y, wide=45):
    for x in columns:
        print_word(draw, x, x + wide, y)


def sheet(left=words, right=words, rows=ROWS, head=True, foot=False):
    image = Image.new("L", SIZE, 235)
    draw = ImageDraw.Draw(image)
    for y in rows:
        for (x0, x1), fill in ((LEFT, left), (RIGHT, right)):
            fill(draw, x0, x1, y)
    if head:
        words(draw, 60, 940, 100)
    if foot:
        words(draw, 60, 940, 1300)
    return image


def table_row(draw, x0, x1, y):
    cells(draw, range(x0, x1 - 40, 125), y)


class FindTest(unittest.TestCase):
    def test_two_columns_of_text(self):
        for name, image in {"text": sheet(), "with a foot": sheet(foot=True), "no heading": sheet(head=False),
                            "a list of numbers in one column": sheet(left=table_row)}.items():
            with self.subTest(name):
                columns = page_columns.find(image)
                self.assertIsNotNone(columns)
                self.assertAlmostEqual(columns.x, 0.5, delta=0.01)
                if name != "no heading":
                    self.assertTrue(112 / 1400 <= columns.top <= 200 / 1400, columns)

    def test_more_columns_than_the_two_leave_the_page_whole(self):
        """Above or below the two the page would be read across, and lines of two columns mixed."""
        def bent(top):  # a sheet that is not flat: a line of the left column goes over the gap where that moves aside
            image = Image.new("L", SIZE, 235)
            draw = ImageDraw.Draw(image)
            for y in ROWS:
                aside = 32 if (y < 450 if top else y > 950) else 0
                words(draw, LEFT[0], LEFT[1] + aside, y)
                words(draw, RIGHT[0] + aside, RIGHT[1], y)
            return image

        def second_pair():
            image = sheet(rows=range(200, 800, 25))
            draw = ImageDraw.Draw(image)
            words(draw, 400, 600, 840)
            for y in range(880, 1200, 25):
                words(draw, *LEFT, y)
                words(draw, *RIGHT, y)
            return image

        for name, image in {"bent at the foot": bent(False), "bent at the head": bent(True), "a second pair": second_pair()}.items():
            with self.subTest(name):
                self.assertIsNone(page_columns.find(image))
                with patch.object(page_columns, "_more_columns", return_value=False):
                    self.assertIsNotNone(page_columns.find(image))  # it is this rule that leaves the page whole

    def test_wide_text_or_a_table_above_or_below_is_no_more_columns(self):
        def wide(draw, y):
            words(draw, 60, 940, y)

        def table(draw, y):
            cells(draw, (80, 220, 360, 560, 700, 850), y)

        for name, fill in {"text": wide, "table": table}.items():
            for rows, others in ((range(500, 1200, 25), range(150, 450, 25)), (range(200, 900, 25), range(950, 1250, 25))):
                with self.subTest(name, others=others):
                    image = sheet(rows=rows, head=False)
                    draw = ImageDraw.Draw(image)
                    for y in others:
                        fill(draw, y)
                    self.assertIsNotNone(page_columns.find(image))

    def test_a_table_over_both_columns_stays_whole(self):
        """Names at one side and a post beside each at the other, with the white of the columns between them."""
        def page(text, table, last=0, right=lambda y: 0):
            image = Image.new("L", SIZE, 235)
            draw = ImageDraw.Draw(image)
            for y in text:
                for x0, x1 in (LEFT, RIGHT):
                    words(draw, x1 - 220 if y == last else x0, x1, y)
            for k, y in enumerate(table):
                words(draw, 300 - 30 * (k % 3), 470, y)
                words(draw, 760 - 25 * (k % 4), 930 - right(k), y)
            return image

        under, over = page(range(100, 800, 25), range(850, 1200, 35), last=775), page(range(650, 1300, 25), range(150, 600, 35))
        columns = page_columns.find(under)
        self.assertTrue(785 / 1400 <= columns.bottom <= 852 / 1400, columns)
        columns = page_columns.find(over)
        self.assertTrue(575 / 1400 <= columns.top <= 652 / 1400, columns)
        between = page(range(100, 500, 25), range(550, 850, 35))
        draw = ImageDraw.Draw(between)
        for y in range(900, 1300, 25):
            words(draw, *LEFT, y)
            words(draw, *RIGHT, y)
        self.assertIsNone(page_columns.find(between))
        for name, image in {"few rows": page(range(100, 1000, 25), range(1050, 1180, 35)),
                            "headings, each in the middle of its column": page(range(100, 800, 25), range(850, 1200, 35), right=lambda k: 40 * (k % 4))}.items():
            with self.subTest(name), patch.object(page_columns, "_own_rows", side_effect=lambda ink, middle, top, bottom: (top, bottom)):
                self.assertGreater(page_columns.find(image).bottom, 1150 / 1400)
        beside = page(range(100, 800, 25), range(850, 1200, 35))
        words(ImageDraw.Draw(beside), 300, 470, 1216)  # the list in one column goes on
        words(ImageDraw.Draw(beside), 700, 930, 1200)
        with patch.object(page_columns, "_own_rows", side_effect=lambda ink, middle, top, bottom: (top, bottom)):
            self.assertGreater(page_columns.find(beside).bottom, 1200 / 1400)

    def test_a_ruling_on_a_slanted_sheet_closes_a_table(self):
        """The old wording beside the new, in lines as full as a text's: only the rulings over and under it say that it is a table."""
        image = sheet(rows=range(200, 1000, 25), head=False)
        draw = ImageDraw.Draw(image)
        for y in (170, 1017):
            draw.rectangle((60, y, 940, y + 1), fill=40)
        for y in (130, 1057):
            words(draw, 60, 940, y)
        for degrees in (0, 0.5, -0.5, 0.8, -0.8):
            with self.subTest(degrees):
                self.assertIsNone(page_columns.find(image.rotate(degrees, resample=Image.Resampling.BICUBIC, fillcolor=235)))

    def test_a_sheet_not_laid_straight(self):
        for degrees in (-1.7, 1.7):
            columns = page_columns.find(sheet().rotate(degrees, resample=Image.Resampling.BICUBIC, fillcolor=235))
            self.assertIsNotNone(columns)
            self.assertGreater(columns.lean * degrees, 0)  # turned to the left, the gap runs to the right on its way down

    def test_a_row_that_belongs_to_the_page(self):
        """The gap runs on between a page's number at one side and its title at the other: that row is in neither column."""
        def with_rows(*rows):
            image = sheet(head=False)
            draw = ImageDraw.Draw(image)
            for y, high in rows:
                for x0, x1 in ((60, 110), (700, 940)):
                    if high < 20:
                        words(draw, x0, x1, y)
                    else:  # a mark in the corner of the sheet
                        draw.rectangle((x0, y, x0 + 60, y + high), outline=40, width=4)
            return image

        last = ROWS[-1] + 12
        for name, image, above, below in (("foot", with_rows((1260, 12)), 0, 1260), ("head", with_rows((130, 12)), 142, 1400),
                                          ("a mark under the foot", with_rows((1230, 12), (1310, 60)), 0, 1230),
                                          ("a slanted sheet", with_rows((1260, 12)).rotate(1.0, Image.Resampling.BICUBIC, fillcolor=235), 0, 1262)):
            with self.subTest(name):
                columns = page_columns.find(image)
                self.assertIsNotNone(columns)
                self.assertTrue(above <= columns.top * 1400 <= ROWS[0] and last - 4 <= columns.bottom * 1400 <= below + 4, columns)

    def test_lines_far_apart_belong_to_their_column(self):
        """With wide line spacing every row has much white above and below it, and the first and last ones are still the columns'."""
        rows = range(200, 1200, 40)
        for name, foot in (("columns alone", None), ("a number and a title at the foot", 1270)):
            with self.subTest(name):
                image = sheet(rows=rows, head=False)
                if foot:
                    for x0, x1 in ((60, 110), (700, 940)):
                        words(ImageDraw.Draw(image), x0, x1, foot)
                columns = page_columns.find(image)
                self.assertIsNotNone(columns)
                self.assertTrue(columns.top * 1400 <= rows[0] and rows[-1] + 8 <= columns.bottom * 1400 <= (foot or 1400) + 4, columns)

    def test_first_rows_of_figures_belong_to_their_column(self):
        """Figures are lower than letters and leave more white above them, on lines as far apart as all the others."""
        def low(draw, x0, x1, y):
            if y in ROWS[:2]:
                draw.rectangle((x0, y + 3, x0 + 90, y + 11), fill=40)
            else:
                words(draw, x0, x1, y)

        columns = page_columns.find(sheet(left=low, right=low, head=False))
        self.assertIsNotNone(columns)
        self.assertLessEqual(columns.top * 1400, ROWS[0] + 3)

    def test_a_heading_over_both_columns(self):
        """A word space of it stands in the gap, which then seems to begin above the heading: it is not cut in two."""
        def sheet_with(*heading):
            image = sheet(head=False)
            for x0, x1 in heading:
                print_word(ImageDraw.Draw(image), x0, x1, 180)
            return image

        self.assertGreater(page_columns.find(sheet_with((400, 494), (506, 600))).top * 1400, 188)
        self.assertLess(page_columns.find(sheet_with((60, 480), (520, 940))).top * 1400, 180)  # a line of each column

    def test_footnotes_under_a_ruling(self):
        """The first line of the page's notes leaves a word space at the gap, the next one goes across: both are the page's."""
        def sheet_with(*lines):
            image = sheet(head=False)
            draw = ImageDraw.Draw(image)
            draw.rectangle((720, 1194, 940, 1195), fill=40)  # the last line of the columns ends at 1186
            for y, *parts in lines:
                for x0, x1 in parts:
                    words(draw, x0, x1, y)
            return image

        first, across, own = (1206, LEFT, RIGHT), (1231, (60, 470), (470, 940)), (1231, LEFT, RIGHT)
        columns = page_columns.find(sheet_with(first, across))
        self.assertTrue(1186 <= columns.bottom * 1400 <= 1206, columns)
        self.assertGreater(page_columns.find(sheet_with(first, own)).bottom * 1400, 1240)  # each column has notes of its own

    def test_marks_beside_the_print_are_no_headings(self):
        """The dark edge of a scan and marks on it leave no white at the gap: only so many rows may, and a heading is one of them."""
        ink, rows = np.zeros((1000, 900), bool), []
        for y, spans in ((0, [(0, 449), (450, 900)]), (30, [(300, 449), (450, 900)]), (900, [(0, 449), (450, 500)]),
                         (200, [(380, 443), (456, 520)]), (160, [(120, 440), (458, 480)]),
                         *((y, [(0, 432), (468, 900)]) for y in range(240, 880, 20))):
            for start, end in spans:
                ink[y:y + 12, start:end] = True
            rows.append((y, y + 12))
        self.assertEqual(page_columns._uncrossed(ink, 450, 0, 1000, sorted(rows)), (212, 1000))

    def test_what_is_no_page_of_two_columns(self):
        def across(draw, x0, x1, y):
            words(draw, 60, 940, y)

        def narrow(draw, x0, x1, y):
            words(draw, x0, x1 if x0 == LEFT[0] else x0 + 200, y)

        def entry(draw, x0, x1, y):
            """A list's entries, or a poem's halves: few are as long as the column is wide."""
            words(draw, x1 - (x1 - x0 if y % 125 == 75 else 200 + y % 90), x1, y)

        def leader(draw, x0, x1, y):
            """A title, and dots that lead to its page number."""
            words(draw, x1 - 150, x1, y)
            for x in range(x0, x1 - 160, 12):
                draw.rectangle((x, y + 9, x + 2, y + 11), fill=40)

        ruled = sheet(table_row, words)
        ImageDraw.Draw(ruled).line((60, 1206, 940, 1206), fill=40, width=4)
        sideways = Image.new("L", SIZE, 235)
        draw = ImageDraw.Draw(sideways)
        for x in [*range(80, 480, 25), *range(530, 930, 25)]:  # the rows of a table on its side
            for y in range(200, 1200, 130):
                draw.rectangle((x, y, x + 11, y + 60), fill=40)
        for name, image in {"a table": sheet(table_row, table_row), "one column": sheet(across, across), "a column and notes": sheet(right=narrow),
                            "a list": sheet(entry, entry), "a table of contents": sheet(leader, leader),
                            "a few lines": sheet(rows=range(200, 340, 25)), "a ruling below both": ruled, "a table on its side": sideways,
                            "nothing": Image.new("L", SIZE, 235), "a line": Image.new("L", (900, 60), 235)}.items():
            with self.subTest(name):
                self.assertIsNone(page_columns.find(image))


def on_its_head(image) -> bool:
    """Whether the bar over each letter that ``print_word`` draws lies under it."""
    dark = (np.asarray(image.convert("L")) < 100).sum(1)
    first, last = dark[1:][(dark[:-1] == 0) & (dark[1:] > 0)], dark[:-1][(dark[1:] == 0) & (dark[:-1] > 0)]
    return first.sum() < last.sum()


class ReadTest(unittest.TestCase):
    def read(self, image):
        """What the reader makes of ``image`` with an engine that reads one line of each column wherever it sees print."""
        def recognize(page, dpi=300, psm=None, **_):
            self.modes.append(psm)
            gray, lines = page.convert("L"), []
            if on_its_head(page):
                found = [OcrWord("סגןח", [x, y, x + 90, y + 12], 70) for y in ROWS for x in range(520, 900, 105)]
                return OcrResult([OcrLine(w.text, w.bbox, [70], ("1", str(n)), [w]) for n, w in enumerate(found)])
            for n, y in enumerate([100, *ROWS, 1300]):
                for name, (x0, x1) in (("ימין", RIGHT), ("שמאל", LEFT)):
                    if gray.crop((x0, y, x1, y + 12)).getextrema()[0] < 100:
                        found = [OcrWord(text, [x0 + 105 * k, y, x0 + 105 * k + 90, y + 12], 95) for k, text in enumerate((name, "שורה", "בגינה", str(n)))]
                        lines.append(OcrLine(" ".join(w.text for w in found), [x0, y, x1, y + 12], [95] * 4, ("1", str(len(lines))), found))
            return OcrResult(lines)

        self.modes = []
        engine = Mock(psm=3, lang="heb", hebrew_page=True, version="invented", route=None, failures=0)
        engine.recognize.side_effect = recognize
        engine.recognize_batch.side_effect = lambda images, *a, **k: [OcrResult([]) for _ in images]
        stream = BytesIO()
        image.save(stream, "PNG", dpi=(120, 120))
        with patch.object(reader, "engine_for", return_value=engine), patch.object(reader, "_ocr_number_engine", return_value=None):
            return heocr.extract(stream.getvalue())

    def test_same_ocr_calls_with_or_without_the_gap(self):
        image = sheet(head=False)
        with patch.object(page_columns, "find", return_value=None):
            whole = self.read(image)
            modes = self.modes
        with patch.object(page_columns, "order", wraps=page_columns.order) as order:
            doc = self.read(image)
        self.assertTrue(order.called)
        self.assertEqual(self.modes, modes)
        self.assertNotIn(4, self.modes)
        self.assertCountEqual([line.text for b in doc.blocks for line in b.lines or []],
                              [line.text for b in whole.blocks for line in b.lines or []])
        self.assertEqual(doc.unread, whole.unread)


class OrderTest(unittest.TestCase):
    def setUp(self):
        self.image = sheet(head=False)
        self.columns = page_columns.Columns(0.5, 0, 0.1, 0.9, (15, 15))
        gap = patch.object(page_columns, "find", return_value=self.columns)
        self.addCleanup(gap.stop)
        gap.start()

    def order(self, blocks, tables=None, first=0):
        return page_columns.order(blocks, first, self.image, 2, tables or {})

    def test_only_order_changes(self):
        def line(text, box):
            return Block("text", text, bbox=box, lines=[Line(text, box)])

        prior = Block("text", "דף אחר")
        title = line("שער", [100, 25, 400, 34])
        right = line("כּוֹתֶרֶת 1820—1834", [261, 100, 467, 109])
        left = line("מילה בקצה לבחור", [34, 100, 240, 109])
        chart = line("שרטוט", [320, 160, 440, 170])
        table = Block("table", bbox=[50, 170, 190, 260], cells=[[Cell("א"), Cell("ב")], [Cell("ג"), Cell("ד")]])
        note = line("הערה", [40, 650, 467, 660])
        blocks = [prior, right, left, note, title, table, chart]
        before = [b.to_dict(0) for b in blocks]
        self.assertTrue(self.order(blocks, first=1))
        self.assertEqual(blocks, [prior, title, right, chart, left, table, note])
        self.assertCountEqual([b.to_dict(0) for b in blocks], before)
        self.assertFalse(self.order(blocks, first=1))

    def test_ambiguous_or_paired_blocks_leave_the_page_untouched(self):
        left = Block("text", "שמאל", bbox=[30, 110, 240, 118])
        right = Block("text", "ימין", bbox=[260, 110, 470, 118])
        for more in ([Block("table", bbox=[30, 50, 470, 170])], [Block("text", bbox=[30, 220, 470, 235])],
                     [Block("table", bbox=[30, 200, 240, 365]), Block("table", bbox=[260, 200, 470, 365])],
                     [Block("text", bbox=[30, 600, 240, 660])], [Block("text")]):
            blocks = [left, right, *more]
            self.assertFalse(self.order(blocks))
            self.assertEqual(blocks, [left, right, *more])

    def test_prose_paired_as_rows_keeps_the_recognised_cells(self):
        left = Block("text", "המשך משמאל", bbox=[30, 108, 240, 117])
        right = Block("text", "המשך מימין", bbox=[260, 108, 470, 117])
        lines = [("לְיַד הדרך צמח עץ " + letter, "בבית הסמוך גרה משפחה " + letter) for letter in "אבגד"]
        def piece(x, y):
            word = OcrWord("הדפסה", [x, y, x + 390, y + 12], 92)
            return ocrrows.Piece(OcrLine(word.text, word.bbox, paragraph=(str(x), "1")), [word])

        table = ocrrows.TableRows([[[piece(x, y)] for x in (530, 60)] for y in range(260, 360, 25)])
        paired = Block("table", bbox=[30, 130, 460, 174], cells=[[Cell(a), Cell(b)] for a, b in lines],
                       source="ocr", flags=["unruled_table", "ocr_unverified"])
        blocks = [left, right, paired]
        rows = {id(paired): table}
        for name, value in (("horizontal_rules", True), ("header_rows", 1), ("detector_score", 0.7), ("spans", {(0, 0): 2})):
            with patch.object(table, name, value):
                self.assertFalse(self.order(blocks, rows))
        with patch.object(table.rows[1][0][0].line, "paragraph", ("530", "2")):
            self.assertFalse(self.order(blocks, rows))
        for text in ("א. רשימה", "חשבונית מספר מאה 15", "יוסף כהן"):
            with patch.object(paired.cells[0][0], "text", text):
                self.assertFalse(self.order(blocks, rows))
        self.assertTrue(self.order(blocks, rows))
        self.assertEqual(blocks[::2], [right, left])
        for k, block in enumerate(blocks[1::2]):
            self.assertEqual([line.text for line in block.lines], [row[k] for row in lines])
            self.assertEqual(block.text, "\n".join(row[k] for row in lines))
            self.assertEqual(block.flags, ["ocr_unverified"])

    def test_isolated_imprint_and_folio_follow_both_columns(self):
        left = Block("text", "שמאל", bbox=[30, 100, 240, 610])
        right = Block("text", "ימין", bbox=[260, 100, 470, 610])
        imprint = Block("text", "רשומות", bbox=[30, 655, 240, 663])
        number = Block("text", "5", bbox=[410, 655, 470, 663])
        stamp = Block("text", "משרד", bbox=[370, 666, 470, 671])
        blocks = [left, right, imprint, number, stamp]
        with patch.object(page_columns, "find", return_value=page_columns.Columns(0.5, 0, 0, 1, (20, 20))):
            self.assertTrue(self.order(blocks))
        self.assertEqual(blocks, [right, left, imprint, number, stamp])

    def test_heading_ink_can_reach_the_columns_but_a_paragraph_cannot_straddle_them(self):
        left = Block("text", "שמאל", bbox=[30, 110, 240, 118])
        right = Block("text", "ימין", bbox=[260, 110, 470, 118])
        title = Line("הסבר", [200, 61, 300, 71])
        head = Block("text", title.text, bbox=title.bbox, lines=[title])
        blocks = [left, head, right]
        self.assertTrue(self.order(blocks))
        self.assertEqual(blocks, [head, right, left])
        head.lines.append(Line("ממשיך", [260, 80, 470, 91]))
        blocks = [left, head, right]
        self.assertFalse(self.order(blocks))
        self.assertEqual(blocks, [left, head, right])

    def test_a_small_note_under_both_columns_precedes_the_folio(self):
        right = Block("text", "ימין", bbox=[260, 110, 470, 626])
        left = Block("text", "שמאל", bbox=[30, 110, 240, 626])
        note = Block("text", "הערה", bbox=[300, 636, 470, 642], lines=[Line("הערה", [300, 636, 470, 642])])
        folio = Block("text", "עמוד", bbox=[30, 666, 240, 675])
        blocks = [right, left, note, folio]
        with patch.object(page_columns, "find", return_value=page_columns.Columns(0.5, 0, 0, 0.94, (20, 20))):
            self.assertFalse(self.order(blocks))
        self.assertEqual(blocks, [right, left, note, folio])
