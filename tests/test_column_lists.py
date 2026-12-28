"""Small lists inside a column of text become tables where they stand (heocr.pdf.column_lists)."""

import unittest

from heocr.contract import Block, Cell, Line
from heocr.ocr.tesseract import OcrLine, OcrWord
from heocr.pdf import page_foot
from heocr.pdf.column_lists import _shares, cells_from_text, lists_in_columns, numbered_items, numbered_list, put_list
from heocr.pdf.ocrrows import Piece, TableRows

WIDTH = 1000
RIGHT, LEFT = 960, 480  # where the two text columns begin


def row(y, *cells):
    """One printed line of cells ``(right edge, text)``; each word is 11 pixels a letter, with 8 between two words."""
    words = []
    for x, text in cells:
        for word in text.split():
            words.append(OcrWord(word, [x - 11 * len(word), y, x, y + 20], 95.0))
            x -= 11 * len(word) + 8
    left = min(w.bbox[0] for w in words)
    return OcrLine(" ".join(w.text for w in words), [left, y, max(w.bbox[2] for w in words), y + 20], words=words)


def text(right, top, count=6):
    """Running text of one column: the spaces of one line are not under those of the next."""
    lines = ["מילים קצרות בתוך שורה של טקסט רגיל", "עוד שורה ארוכה עם כמה מילים אחרות", "שורות כאלה ממלאות את הטור כולו כאן"]
    return [row(top + 30 * k, (right, lines[k % 3])) for k in range(count)]


def rows(found):
    return [[" ".join(piece.text for piece in cell) for cell in r] for r in found.rows]


PLANS = [("סוג", "מספר"), ("שינוי", "ק/ 12"), ("כפיפות", "ק/ 305"), ("החלפה", "ק/ 7")]


def plans(right=RIGHT, top=400, pairs=PLANS, second=110):
    return [row(top + 30 * k, (right, a), (right - second, b)) for k, (a, b) in enumerate(pairs)]


class NumberedItemsTests(unittest.TestCase):
    def test_a_column_of_numbered_items(self):
        def column(*texts, cells=None):
            blocks = [Block("text", "\n".join(texts), lines=[Line(text, [0, 0, 9, 9]) for text in texts])]
            return blocks + ([Block("table", cells=[[Cell(text) for text in row] for row in cells])] if cells else [])

        self.assertTrue(numbered_list(column("1. פריט", "2. 3.5.2019", ".3 פריט", "שורה נוספת", "4 פריט")))
        self.assertTrue(numbered_list(column("פריט", cells=[["1.", "פריט"], ["2.", "פריט"], ["3.", "פריט"]])))
        self.assertFalse(numbered_list(column("3.5.2019", "120 פריטים", "פריט", "1. פריט")))
        self.assertFalse(numbered_list(column("1. פריט", "2. פריט")))
        self.assertFalse(numbered_list([]))

    def test_items_counted_one_by_one(self):
        def table(*rows):
            line = row(100, *((900 - 200 * k, text) for k, text in enumerate(filter(None, sum(rows, ())))))
            words = iter(line.words)
            return TableRows([[[Piece(line, [next(words)])] if text else [] for text in cells] for cells in rows])

        for rows in ((("1.", "צבע"), ("2.", "3.10.2030"), (".3", "עץ")), (("גג", "6"), ("קיר", "7"), ("רצפה", "8."))):
            self.assertTrue(numbered_items(table(*rows)))
        for rows in ((("1.", "צבע"), ("3.", "עץ")), (("גוש", "שטח"), ("1", "24"), ("2", "30")), (("1", ""), ("", "עץ")),
                     (("1.", "צבע", "20"), ("2.", "עץ", "30"))):
            self.assertFalse(numbered_items(table(*rows)))


class FindTests(unittest.TestCase):
    def found(self, *parts):
        return lists_in_columns([line for part in parts for line in part], WIDTH)

    def page(self, *parts):
        return self.found(text(RIGHT, 100), text(LEFT, 100, 20), *parts)

    def test_a_list_in_one_column_is_found_with_its_rows(self):
        found = self.page(plans())
        self.assertEqual([rows(table) for table in found], [[list(pair) for pair in PLANS]])

    def test_each_text_column_is_looked_at_alone(self):
        found = self.found(text(RIGHT, 100), text(LEFT, 100), plans(), plans(LEFT), text(RIGHT, 600), text(LEFT, 600))
        self.assertEqual([[len(r) for r in table.rows] for table in found], [[2] * 4] * 2)

    def test_two_pairs_of_columns_with_a_short_last_row(self):
        lines = [row(400 + 30 * k, (RIGHT, "שינוי"), (850, f"ק/ {k + 1}2"), (710, "כפיפות"), (600, f"ק/ {k}4")) for k in range(3)]
        found = self.page([*lines, row(490, (RIGHT, "החלפה"), (850, "ק/ 88"))])
        self.assertEqual([[len([c for c in r if c]) for r in table.rows] for table in found], [[4, 4, 4, 2]])

    def test_a_long_cell_that_leaves_a_narrow_gap_stays_in_the_list(self):
        found = self.page(plans(pairs=[*PLANS, ("ללא שינויי", "ק/ 9")], second=125))
        self.assertEqual(rows(found[0])[-1], ["ללא שינויי", "ק/ 9"])

    @staticmethod
    def pairs(*lines):
        """Two pairs of columns side by side: a kind and a number, twice on each line."""
        return [row(400 + 30 * k, *zip((RIGHT, 850, 710, 600), cells)) for k, cells in enumerate(lines)]

    PAIRS = [("שינוי", "ק/ 12", "כפיפות", "ק/ 14"), ("החלפה", "ק/ 22", "שינוי", "ק/ 24"),
             ("כפיפות", "ק/ 32", "החלפה", "ק/ 34"), ("שינוי", "ק/ 42", "שינוי", "ק/ 44")]

    def test_one_word_box_that_reaches_too_far_does_not_hide_a_column(self):
        def widths(count):
            lines = self.pairs(*self.PAIRS)
            for line in lines[1:1 + count]:
                line.words[-2].bbox[2] = 638  # 17 pixels before its own kind, 6 before the longest
            return [len(table.rows[0]) for table in self.page(lines)]

        self.assertEqual(widths(1), [4])
        self.assertEqual(widths(2), [3])  # half the rows: no strip they share

    def test_a_long_kind_that_runs_into_the_next_column_is_not_cut(self):
        # Its second word begins where the numbers do, after a space of 12 pixels; its number stands 45 further on.
        found = self.page([*plans(second=100), row(520, (RIGHT, "התאמותיה"), (860, "תכנית"), (760, "ק/ 5"))])
        self.assertEqual(rows(found[0])[-1], ["התאמותיה תכנית", "ק/ 5"])

    def test_a_list_may_end_in_two_short_rows_and_a_long_kind(self):
        ends = [row(520, (RIGHT, "החלפה"), (850, "ק/ 88")),
                row(550, (RIGHT, "אישור לפי תכנית"), (782, "12"))]  # it covers the common place, 20 pixels before its number
        found = rows(self.page([*self.pairs(*self.PAIRS), *ends])[0])
        self.assertEqual(found[4:], [["החלפה", "ק/ 88", "", ""], ["אישור לפי תכנית", "12", "", ""]])
        for heading in (row(520, (RIGHT, "השטחים הכלולים כאן")), row(520, (RIGHT, "השטחים"), (876, "הכלולים"), (781, "פה"))):
            with self.subTest(heading=heading.words[1].bbox):  # evenly spaced words are no row, wide or not
                self.assertEqual(len(self.page([*self.pairs(*self.PAIRS), heading])[0].rows), 4)

    def test_a_heading_without_the_gap_does_not_hide_a_column(self):
        body = [("חלקה א", "14", "305"), ("חלקה ב", "27", "118"), ("חלקה ג", "35", "240"), ("חלקה ד", "48", "912")]
        lines = [row(400, (RIGHT, "שם החלקה בגינה"), (700, "שטח")), *(row(430 + 30 * k, (960, a), (830, b), (700, c)) for k, (a, b, c) in enumerate(body))]
        table, = self.page(lines)
        self.assertEqual(rows(table)[1:], [list(r) for r in body])

    def test_a_space_inside_some_cells_is_no_column(self):
        lines = [row(400 + 30 * k, (RIGHT, "חלקה"), *more, (700, "דרך")) for k, more in enumerate([[(890, "מקודם")], [], [(890, "אחרת")], []])]
        self.assertEqual([len(table.rows[0]) for table in self.page(lines)], [2])

    def test_one_row_without_the_last_cell_does_not_hide_a_column(self):
        lines = [row(400 + 30 * k, (RIGHT, "חלקה"), (800, "דרך"), *([(710, "רחוב")] if k != 3 else [])) for k in range(5)]
        self.assertEqual([[len([c for c in r if c]) for r in table.rows] for table in self.page(lines)], [[3, 3, 3, 2, 3]])

    def test_a_word_over_the_place_of_a_column_leaves_the_cells_together(self):
        lines = [row(400 + 30 * k, (RIGHT, "חלקה"), *([(800, "דרך"), (710, "רחוב")] if k != 3 else [(800, "דרכיםורחובות")])) for k in range(5)]
        self.assertEqual([len(table.rows[0]) for table in self.page(lines)], [2])

    def test_the_white_after_a_short_cell_is_not_its_place_to_cut(self):
        lines = self.pairs(*self.PAIRS)
        lines.append(row(520, (RIGHT, "בהתאמות"), (850, "ק/ 5"), (710, "שינוי"), (600, "ק/ 54")))
        lines[-1].words[0].bbox[0] = 865
        self.assertEqual(rows(self.page(lines)[0])[-1], ["בהתאמות", "ק/ 5", "שינוי", "ק/ 54"])

    def test_a_line_below_the_list_with_a_narrow_gap_is_not_its_last_row(self):
        near = row(520, (RIGHT, "השטחים"), (882, "הכלולים כאן"))  # as near as a row, but its second word begins elsewhere
        far = row(530, (RIGHT, "ללא שינויי"), (835, "ק/ 9"))  # its words begin where the cells do, but it stands further off
        for below in (near, far):
            with self.subTest(below=below.text):
                self.assertEqual(len(self.page(plans(second=125), [below])[0].rows), 4)

    def test_two_rows_are_no_list(self):
        self.assertEqual(len(self.page(plans(pairs=PLANS[:2]))), 0)

    def test_numbered_and_lettered_lines_are_no_table(self):
        for marks in (["1.", "2.", "3.", "4."], ["א.", "ב.", "ג.", "ד."], ["(1)", "(2)", "(3)", "(4)"], ["7", "8", "9", "10"]):
            with self.subTest(marks=marks):
                self.assertEqual(len(self.page(plans(pairs=[(mark, "סעיף ארוך של טקסט") for mark in marks], second=70))), 0)

    def test_a_first_column_of_figures_is_a_table(self):
        found = self.page(plans(pairs=[("גוש", "שטח"), ("2033", "24"), ("2036", "1,750"), ("4893", "6")]))
        self.assertEqual(len(found), 1)

    def test_justified_text_is_no_table(self):
        lines = []
        for k, cells in enumerate((["מילה", "ארוכות", "עוד", "שורה"], ["מילה", "של", "טקסטים", "אחר"], ["מילה", "רגיל", "בה", "כתובים"])):
            x, placed = RIGHT, []
            for cell in cells:
                placed.append((x, cell))
                x -= 11 * len(cell) + (26 if placed[1:] else 28)  # wide spaces, much alike; those after the first word are under each other
            lines.append(row(400 + 30 * k, *placed))
        self.assertEqual(len(self.page(lines)), 0)

    def test_running_text_with_spaces_under_each_other_is_no_table(self):
        """Three short justified lines of a narrow column, with a wide space at one place; a list there ends where its cells do."""
        def lines(ends):
            return [OcrLine("", [end, y, RIGHT, y + 20], words=[OcrWord("מילה", [a, y, b, y + 20], 95.0) for a, b in ((end, 700), (732, RIGHT))])
                    for y, end in zip((400, 430, 460), ends)]

        page = text(RIGHT, 100, 9) + text(RIGHT, 500, 9)
        edge = min(line.bbox[0] for line in page)
        for name, ends, count in (("text", [edge] * 3, 0), ("a list", [edge, edge + 40, edge + 25], 1)):
            with self.subTest(name):
                self.assertEqual(len(lists_in_columns(page + lines(ends), WIDTH, True)), count)
                self.assertEqual(len(lists_in_columns(page + lines(ends), WIDTH)), 1)

    def test_lines_with_dot_leaders_are_no_table(self):
        lines = [row(400 + 30 * k, (RIGHT, "פרק ............"), (640, str(20 + 7 * k))) for k in range(4)]
        self.assertEqual(len(self.page(lines)), 0)

    def test_a_wide_list_above_a_column_is_not_cut_in_the_middle_of_the_page(self):
        people = [("דנה", "מנהלת הגינה", "קומה א", "12"), ("יואב", "גנן", "קומה ב", "305"), ("נועה", "רכזת", "קומה ג", "7"), ("אורי", "שומר", "קומה א", "48")]
        wide = [row(100 + 30 * k, *zip((960, 760, 420, 150), person)) for k, person in enumerate(people)]
        table, = lists_in_columns([*wide, *text(RIGHT, 300, 12)], WIDTH, True)
        self.assertEqual(rows(table), [list(person) for person in people])

    def test_a_list_goes_on_past_a_cell_of_two_lines_and_a_value_not_read(self):
        body = [("גינה", "חלק מן", "14"), (None, "השטח", None), ("חצר", "כל השטח", "27"), ("שביל", None, None), ("גדר", "חלק מן", "35"), ("שער", "כל השטח", "42"), (None, "השטח", None)]
        lines = [row(100 + 30 * k, *((x, cell) for x, cell in zip((960, 840, 640), r) if cell)) for k, r in enumerate(body)]
        after = text(RIGHT, 340, 6)
        table, = lists_in_columns([*lines, *after], WIDTH, True)
        self.assertEqual(rows(table), [[cell or "" for cell in r] for r in body])
        self.assertEqual(lists_in_columns([*lines, *after, *text(LEFT, 100, 20)], WIDTH), [])  # a page that was not taken apart: as before

    def test_words_beside_some_lines_of_text_make_no_list(self):
        lines = [row(100 + 30 * k, (860, "שורה של טקסט בחוק"), *([(980, "הערה")] if k in (0, 3, 7) else [])) for k in range(12)]
        self.assertEqual(lists_in_columns(lines, WIDTH, True), [])

    def test_rows_of_many_cells_evenly_apart_are_no_loose_text(self):
        body = [("גוש", str(20 + k), "עד", str(30 + k), "כן") for k in range(8)]
        lines = [row(100 + 30 * k, *zip((960, 895, 840, 785, 730), r)) for k, r in enumerate(body)]
        table, = lists_in_columns([*lines, *text(RIGHT, 370, 6)], WIDTH, True)
        self.assertEqual(len(table.rows), 8)

    def test_a_first_column_with_one_value_for_the_last_rows(self):
        body = [("סוג", "הדבר", "מספר"), ("הגן", "שנמצא", "כולל"), ("כאן", "ונספר", "הכול"), ("גינה", "עצים", "14"), ("חצר", "שיחים", "27"), ("", "פרחים", "31"), ("", "דשא", "35"), ("", "אבנים", "42")]
        lines = [row(100 + 30 * k, *((x, cell) for x, cell in zip((960, 840, 640), r) if cell)) for k, r in enumerate(body)]
        table, = lists_in_columns([*lines, *text(RIGHT, 370, 6)], WIDTH, True)
        self.assertEqual(rows(table), [list(r) for r in body])

    def test_loose_lines_of_text_below_a_list_are_none_of_its_rows(self):
        body = [("גינה", "14"), ("חצר", "27"), ("שביל", "31"), ("גדר", "35")]
        lines = [row(100 + 30 * k, (960, a), (700, b)) for k, (a, b) in enumerate(body)]
        loose = [row(220 + 30 * k, (960, "מילה"), (890, "ועוד"), (820, "מילה"), (750, "כאן"), (690, "ועוד"), (620, "אחת")) for k in range(3)]
        table, = lists_in_columns([*lines, *loose, *text(RIGHT, 310, 6)], WIDTH, True)
        self.assertEqual(rows(table), [list(r) for r in body])

    def test_a_column_that_most_rows_leave_empty(self):
        body = [("גינה", "חלק", "", "14"), ("חצר", "חלק", "5", "27"), ("שביל", "חלק", "", "31"), ("גדר", "חלק", "8", "35"), ("שער", "חלק", "", "42"), ("בור", "חלק", "", "46")]
        lines = [row(100 + 30 * k, *((x, cell) for x, cell in zip((960, 860, 740, 640), r) if cell)) for k, r in enumerate(body)]
        table, = lists_in_columns([*lines, *text(RIGHT, 310, 6)], WIDTH, True)
        self.assertEqual(rows(table), [list(r) for r in body])

    def test_short_last_lines_of_paragraphs_do_not_make_text_a_list(self):
        lines = []
        for k in range(4):
            lines += [*text(RIGHT, 100 + 120 * k, 3), row(190 + 120 * k, (RIGHT, "סוף פסקה"))]
        self.assertEqual(lists_in_columns(lines, WIDTH, True), [])

    def test_a_page_with_one_column_of_text_is_left_alone(self):
        across = [row(100 + 30 * k, (RIGHT - 9 * (k % 5), "שורה אחת ארוכה של טקסט רגיל שעוברת לכל רוחב הדף בלי שום רווח באמצע שלה כלל")) for k in range(20)]
        self.assertEqual(len(self.found(across, plans(top=800))), 0)
        self.assertEqual(self.found(), [])


def block(lines, **more):
    held = [Line(line.text, [v / 2 for v in line.bbox]) for line in lines]
    return Block(kind="text", text="\n".join(line.text for line in held), page=0, source="ocr", lines=held, bbox=[0, 0, 500, 500], **more)


def cells(table_block):
    return [[cell.text for cell in r] for r in table_block.cells]


class PlaceTests(unittest.TestCase):
    def setUp(self):
        self.before, self.list, self.after = text(RIGHT, 300, 3), plans(), text(RIGHT, 600, 2)

    def put(self, blocks, lines=None, first=0):
        table, = lists_in_columns([*self.before, *text(LEFT, 100, 20), *(lines or self.list), *self.after], WIDTH)
        given = cells_from_text(blocks, first, table, 2)
        return given is not None and put_list(blocks, first, table, given)

    def test_the_table_takes_the_place_of_its_lines(self):
        blocks = [block([*self.before, *self.list, *self.after], flags=["ocr_unverified"])]
        self.assertTrue(self.put(blocks))
        self.assertEqual([b.kind for b in blocks], ["text", "table", "text"])
        self.assertEqual(blocks[0].text, "\n".join(line.text for line in self.before))
        self.assertEqual(cells(blocks[1]), [list(pair) for pair in PLANS])
        self.assertEqual((blocks[1].flags, blocks[1].lines, blocks[1].text), (["unruled_table", "ocr_unverified"], None, ""))
        self.assertEqual(blocks[1].bbox[1::2], [200, 255])
        self.assertEqual(blocks[2].text, "\n".join(line.text for line in self.after))

    def test_the_cells_have_the_words_of_the_page_not_those_the_list_was_found_by(self):
        blocks = [block(self.list)]
        blocks[0].lines[1].text, blocks[0].lines[2].text = "שינוי ק / 72", "כפיפות. ק/305"  # as a second model read them
        blocks[0].text = "\n".join(line.text for line in blocks[0].lines)
        self.assertTrue(self.put(blocks))
        self.assertEqual(cells(blocks[0])[1:3], [["שינוי", "ק / 72"], ["כפיפות.", "ק/305"]])

    def test_a_line_through_two_pairs_is_cut_where_the_numbers_end(self):
        # Tesseract writes a number's parts in another order than the page's text.
        found = ["כפיפות", "נת/ 7/400", "כפיפות", "תמא/ 35"]
        for line, want in (("כפיפות נת/ 400/ 7 כפיפות תמא/ 35", ["כפיפות", "נת/ 400/ 7", "כפיפות", "תמא/ 35"]),
                           ("כפיפות נת/ 400/ 1 כפיפות תמא/ 55", ["כפיפות", "נת/ 400/ 1", "כפיפות", "תמא/ 55"])):  # and misread
            with self.subTest(line=line):
                self.assertEqual(_shares(line, found), want)

    def test_a_list_read_one_column_after_the_other_stays_text(self):
        lines = [row(400 + 30 * k, (x, pair[c])) for c, x in enumerate((RIGHT, 850)) for k, pair in enumerate(PLANS)]
        self.assertFalse(self.put([block(lines)], lines))
        lines.sort(key=lambda line: (line.bbox[1], -line.bbox[2]))
        blocks = [block(lines)]
        self.assertTrue(self.put(blocks, lines))
        self.assertEqual(cells(blocks[0]), [list(pair) for pair in PLANS])

    def test_two_rows_that_the_reading_order_mixed_up_stay_a_list(self):
        lines = [row(400 + 30 * k, (x, pair[c])) for k, pair in enumerate(PLANS) for c, x in enumerate((RIGHT, 850))]
        lines[1], lines[2] = lines[2], lines[1]  # the second row begins before the first one ends
        blocks = [block(lines)]
        self.assertTrue(self.put(blocks, lines))
        self.assertEqual(cells(blocks[0]), [list(pair) for pair in PLANS])

    def test_a_heading_read_one_cell_after_the_other(self):
        heads = [("סוג", "מספר"), ("הדבר", "הדברים"), ("שנמצא", "שנספרו")]
        body = [("גינה", "14"), ("חצר", "27"), ("שביל", "31"), ("גדר", "35")]
        lines = [row(400 + 30 * k, (x, pair[c])) for k, pair in enumerate(heads + body) for c, x in enumerate((RIGHT, 780))]
        table, = lists_in_columns(lines, WIDTH, True)
        read = [*lines[0:6:2], *lines[1:6:2], *lines[6:]]  # the first heading, the second one, then row by row
        for one_column in (True, False):  # a page that was not taken apart: as before
            with self.subTest(one_column=one_column):
                blocks = [block(read)]
                given = cells_from_text(blocks, 0, table, 2)
                self.assertEqual(put_list(blocks, 0, table, given, one_column), one_column)
        by_column = [block([*lines[::2], *lines[1::2]])]
        self.assertFalse(put_list(by_column, 0, table, cells_from_text(by_column, 0, table, 2), True))

    def test_a_cell_whose_line_was_cut_in_two_is_still_found(self):
        def cut(line, *texts):
            x0, y0, x1, y1 = line.bbox
            third = (x1 - x0) / 3
            return [Line(texts[0], [x1 - third, y0, x1, y1]), Line(texts[1], [x0, y0, x0 + third, y1])]

        pairs = [("גינה קטנה", "12"), *PLANS]
        lines = [row(400 + 30 * k, (x, pair[c])) for k, pair in enumerate(pairs) for c, x in enumerate((RIGHT, 780))]
        for parts, placed in ((("גינה", "קטנה"), True), (("ג", "ק"), False)):  # the second has lost most of the cell
            with self.subTest(parts=parts):
                made = block(lines)
                made.lines[:1] = cut(made.lines[0], *parts)
                made.text = "\n".join(line.text for line in made.lines)
                blocks = [made]
                self.assertEqual(self.put(blocks, lines), placed)
                if placed:
                    self.assertEqual(cells(blocks[0]), [list(pair) for pair in pairs])

    def test_a_list_on_a_page_whose_foot_is_read_last(self):
        def part(lines):
            made = block(lines)
            made.bbox = [edge(line.bbox[i] for line in made.lines) for i, edge in enumerate((min, min, max, max))]
            return made

        for after in (self.after, []):  # the list inside its column, or at its end, where the foot's title follows it
            with self.subTest(after=bool(after)):
                left = part(text(LEFT, 100, 20))
                title, number = part([row(760, (RIGHT, "עלון הגינה 42"))]), part([row(760, (150, "17"))])
                blocks = [part([*self.before, *self.list, *after]), title, left, number]
                self.assertTrue(page_foot.order_blocks(blocks, 0))  # the reader does this first
                self.assertTrue(self.put(blocks))
                self.assertEqual([b.kind for b in blocks], ["text", "table", *(["text"] if after else []), "text", "text", "text"])
                self.assertEqual(cells(blocks[1]), [list(pair) for pair in PLANS])
                self.assertTrue(blocks[-3] is left and blocks[-2] is title and blocks[-1] is number)

    def test_a_list_in_blocks_of_its_own_leaves_the_others_as_they_are(self):
        first, last = block(self.before), block(self.after)
        blocks = [first, block(self.list[:2]), block(self.list[2:]), last]
        self.assertTrue(self.put(blocks))
        self.assertEqual([b.kind for b in blocks], ["text", "table", "text"])
        self.assertTrue(blocks[0] is first and blocks[2] is last)

    def test_a_list_with_other_text_between_its_lines_stays_text(self):
        for blocks in ([block([*self.list[:2], *self.before, *self.list[2:]])],
                       [block(self.list[:2]), Block(kind="table", cells=[]), block(self.list[2:])]):
            kinds = [b.kind for b in blocks]
            self.assertFalse(self.put(blocks))
            self.assertEqual([b.kind for b in blocks], kinds)

    def test_a_list_that_lost_a_line_or_has_a_line_over_two_rows_stays_text(self):
        self.assertFalse(self.put([block([*self.before, *self.list[:3]])]))
        tall = block(self.list)
        tall.lines[1].bbox[3] = tall.lines[2].bbox[3]
        self.assertFalse(self.put([tall]))

    def test_blocks_of_earlier_pages_are_not_looked_at(self):
        self.assertFalse(self.put([block(self.list)], first=1))

    def test_second_readings_stay_with_their_lines(self):
        near, own = ({"first": "1", "second": "7", "bbox": [400, y, 410, y + 7]} for y in (302, 217))
        blocks = [block([*self.before, *self.list, *self.after], checks={"number_readings": [near, own]})]
        self.assertTrue(self.put(blocks))
        self.assertEqual([b.checks for b in blocks], [None, {"number_readings": [own]}, {"number_readings": [near]}])


if __name__ == "__main__":
    unittest.main()
