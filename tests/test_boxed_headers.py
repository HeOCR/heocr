"""Column names printed in boxes over a dense number table, on invented sheets. No OCR executable or weights."""
import unittest
from unittest.mock import patch

from PIL import Image, ImageDraw

from heocr.ocr.tesseract import OcrLine, OcrWord
from heocr.pdf import numeric_headers
from heocr.pdf.boxed_headers import recover
from heocr.pdf.ocrrows import Piece, TableRows, lines_left

EDGES = [0, 120, 220, 320, 420, 520]  # a column of row names, then four of figures
TOP, MIDDLE, FOOT = 70, 100, 150


def line(items, y):
    words = [OcrWord(text, [x - 4 * len(text), y, x + 4 * len(text), y + 14], 94) for x, text in items]
    return OcrLine(" ".join(w.text for w in words), [min(w.bbox[0] for w in words), y, max(w.bbox[2] for w in words), y + 14],
                   [94] * len(words), ("1", str(y)), words)


def sheet(header, *, inside=True, rtl=False, boxes=True, extra=None, group=True):
    """The table as the number columns give it: every word in the column its middle stands in. ``header``: (words, y) lines."""
    lines = [line(items, y) for items, y in header]
    body = [line([(60, "Name"), *((170 + 100 * k, f"{1000 + 10 * r + k:,}") for k in range(4))], 170 + 30 * r) for r in range(6)]
    page = Image.new("L", (560, 380), 255)
    draw = ImageDraw.Draw(page)
    if boxes:
        draw.line((4 if group else 330, TOP, 516, TOP), fill=0, width=2)
        draw.line((4, FOOT, 516, FOOT), fill=0, width=2)
        draw.line((130, MIDDLE, 330, MIDDLE), fill=0, width=2)
        for x, top in ((130, TOP if group else MIDDLE), (230, MIDDLE), (330, TOP), (430, TOP), (516, TOP)):
            draw.line((x, top, x, FOOT), fill=0, width=2)
    if extra:
        draw.rectangle(extra, outline=0, width=2)
    rows, places = [], []
    for source in [*(lines if inside else []), *body]:
        row = [[] for _ in range(5)]
        for word in source.words:
            k = sum((word.bbox[0] + word.bbox[2]) / 2 > x for x in EDGES[1:-1])
            if not row[k]:
                row[k].append(Piece(source, []))
            row[k][0].words.append(word)
        y = source.bbox[1]
        place = [[a, y - 8, b, y + 22] for a, b in zip(EDGES, EDGES[1:])]
        rows.append(row[::-1] if rtl else row)
        places.append(place[::-1] if rtl else place)
    table = TableRows(rows, [*(lines if inside else []), *body], cell_boxes=places)
    return table, page, [] if inside else lines


HEADER = [([(180, "Homes"), (240, "sold")], 78), ([(60, "Place"), (180, "New"), (280, "Old"), (380, "Rent"), (470, "Price")], 106),
          ([(100, "names"), (380, "paid"), (470, "asked")], 128)]


def text(cell):
    return "/".join(" ".join(w.text for w in piece.words) for piece in cell)


class BoxedHeadersTest(unittest.TestCase):
    def check(self, out, rtl=False):
        order = -1 if rtl else 1
        self.assertEqual([text(c) for c in out.rows[0]][::order], ["Place/names", "Homes sold", "Rent/paid", "Price/asked"])
        self.assertEqual([text(c) for c in out.rows[1]][::order], ["New", "Old"])
        at = {text(c): k for k, c in enumerate(out.rows[0])}
        self.assertEqual(out.spans, {(0, at["Homes sold"]): 2})
        self.assertEqual(out.rowspans, {(0, at[name]): 2 for name in ("Place/names", "Rent/paid", "Price/asked")})
        self.assertEqual(len(out.rows), 8)

    def test_a_box_gives_a_name_its_words_and_its_columns(self):
        for rtl in (False, True):
            with self.subTest(rtl=rtl):
                table, page, _ = sheet(HEADER, rtl=rtl)
                out = recover(table, page, rtl)
                self.check(out, rtl)
                self.assertIs(out.rows[2], table.rows[3])
                self.assertFalse(table.spans)

    def test_a_group_name_with_no_box_stays_whole(self):
        header = [([(195, "Homes"), (240, "sold")], 78), *HEADER[1:]]
        for rtl in (False, True):
            with self.subTest(rtl=rtl):
                table, page, _ = sheet(header, rtl=rtl, group=False)
                out = recover(table, page, rtl)
                k = [text(c) for c in out.rows[0]].index("Homes sold")
                self.assertEqual(out.spans[0, k], 2)
                table, page, _ = sheet([([(170, "Homes"), (270, "sold")], 78), *HEADER[1:]], rtl=rtl, group=False)
                self.assertNotIn("Homes sold", [text(c) for c in recover(table, page, rtl).rows[0]])  # two names, a gap apart

    def test_a_ruling_that_stops_short_parts_two_group_names(self):
        header = [([(180, "Homes"), (240, "sold"), (400, "Shops"), (460, "let")], 28), ([(230, "yearly"), (430, "monthly")], 50),
                  ([(60, "Place"), (180, "New"), (280, "Old"), (380, "Rent"), (470, "Price")], 116)]
        for reach, groups in ((78, ["Homes sold/yearly", "Shops let/monthly"]), (100, ["Homes sold/yearly", "Shops let/monthly"]),
                              (40, ["Homes sold Shops let/yearly monthly"])):  # the last is a mark in one box, no ruling
            for rtl in (False, True):
                with self.subTest(reach=reach, rtl=rtl):
                    table, page, _ = sheet(header, rtl=rtl, boxes=False)
                    draw = ImageDraw.Draw(page)
                    for ruling in ((4, 20, 516, 20), (4, FOOT, 516, FOOT), (130, MIDDLE, 516, MIDDLE), (130, 20, 130, FOOT), (516, 20, 516, FOOT),
                                   (230, MIDDLE, 230, FOOT), (330, MIDDLE, 330, FOOT), (430, MIDDLE, 430, FOOT), (330, 20, 330, reach)):
                        draw.line(ruling, fill=0, width=2)
                    row = [text(c) for c in recover(table, page, rtl).rows[0]]
                    self.assertEqual(row[::-1 if rtl else 1][1:], groups)

    def test_header_lines_left_outside_the_table_come_in(self):
        table, page, others = sheet(HEADER, inside=False)
        title = line([(250, "Title")], 20)
        out = recover(table, page, False, [title, *others])
        self.check(out)
        self.assertEqual([id(x) for x in out.lines], [id(x) for x in [*table.lines, *others]])

    def test_a_word_past_the_middle_of_two_columns_stays_on_its_side_of_the_line(self):
        header = [HEADER[0], HEADER[1], ([(105, "of"), (124, "it")], 128)]
        table, page, _ = sheet(header)
        self.assertEqual(text(table.rows[2][1]), "it")
        self.assertEqual(text(recover(table, page, False).rows[0][0]), "Place/of it")

    def test_small_numbers_are_column_names(self):
        header = [HEADER[0], ([(180, "1"), (280, "2"), (380, "3"), (470, "4")], 118)]
        table, page, _ = sheet(header)
        out = recover(table, page, False)
        self.assertEqual([text(c) for c in out.rows[0]], ["", "Homes sold", "3", "4"])
        self.assertEqual([text(c) for c in out.rows[1]], ["1", "2"])

    def test_a_title_stays_whole_and_a_page_number_box_is_no_header(self):
        header = [([(130, "Homes"), (180, "by"), (230, "place"), (470, "2024")], 20), *HEADER]
        table, page, _ = sheet(header, extra=(440, 14, 500, 40))
        out = recover(table, page, False)
        self.assertEqual([text(c) for c in out.rows[0]], ["Homes by place", "", "", "", "2024"])
        self.assertEqual([text(c) for c in out.rows[1]], ["Place/names", "Homes sold", "Rent/paid", "Price/asked"])
        self.assertEqual(len(out.rows), 9)

    def test_a_title_in_two_languages_keeps_each_to_its_own_edge(self):
        two = [(130, "Homes"), (180, "sold"), (430, "בתים"), (480, "שנמכרו")]
        for words, expected, spans in ((two, ["Homes sold", "", "", "", "בתים שנמכרו"], {}),
                                       ([*two, (300, "2024")], ["Homes sold", "", "2024", "", "בתים שנמכרו"], {}),
                                       ([(230, "Homes"), (280, "sold")], ["Homes sold"], {(0, 0): 5})):
            table, page, _ = sheet([(words, 20), *HEADER])
            out = recover(table, page, False)
            self.assertEqual([sorted(text(c).split()) for c in out.rows[0]], [sorted(t.split()) for t in expected])
            self.assertEqual({k: v for k, v in out.spans.items() if k[0] == 0}, spans)
            self.assertEqual([text(c) for c in out.rows[1]], ["Place/names", "Homes sold", "Rent/paid", "Price/asked"])

    def test_a_title_in_one_language_among_titles_in_two_keeps_to_its_cell(self):
        both, one = ([(60, "Homes"), (440, "בתים"), (490, "שנמכרו")], 20), ([(40, "thousands"), (100, "each")], 44)
        for rtl in (False, True):
            for header, expected, spans in (([both, one], ["thousands each", "", "", "", ""], 0), ([one], ["thousands each"], 1)):
                table, page, _ = sheet([*header, *HEADER], rtl=rtl)
                out, row = recover(table, page, rtl), len(header) - 1
                self.assertEqual([text(c) for c in out.rows[row]][:: -1 if rtl else 1], expected)
                self.assertEqual(sum(k[0] <= row for k in out.spans), spans)

    def test_two_languages_that_share_a_line_leave_the_sheet_as_it_is(self):
        # "Rent" and its Hebrew name stand half a line lower than the names beside them.
        header = [([(170, "בתים"), (270, "דירות"), (470, "מחיר")], 78), ([(380, "שכירות")], 84), ([(170, "Homes"), (270, "Flats"), (470, "Price")], 90),
                  ([(380, "Rent")], 96)]
        for rtl in (False, True):
            table, page, others = sheet(header, inside=False, rtl=rtl, group=False)
            self.assertIsNone(recover(table, page, rtl, others))

    def test_a_header_in_two_languages_has_a_row_for_each_language(self):
        names = [([(170, "בתים"), (270, "דירות"), (370, "שכירות"), (470, "מחיר")], 72),
                 ([(170, "חדשים"), (370, "ששולמה")], 93),
                 ([(170, "Homes"), (270, "Flats"), (370, "Rent"), (470, "Price")], 107),
                 ([(170, "new"), (370, "paid")], 128), ([(370, ":")], 138)]
        rows = [["", "בתים/חדשים", "דירות", "שכירות/ששולמה", "מחיר"], ["", "Homes/new", "Flats", "Rent/paid", "Price"]]
        for inside in (True, False):
            for rtl in (False, True):
                table, page, others = sheet(names, inside=inside, rtl=rtl, group=False)
                out = recover(table, page, rtl, others)
                self.assertEqual([[text(c).removesuffix("/:") for c in row][:: -1 if rtl else 1] for row in out.rows[:2]], rows)
                self.assertEqual((len(out.rows), out.rowspans), (2 + 6, {}))
                self.assertTrue(all(a < c and b < d for row in out.cell_boxes for a, b, c, d in row))
                self.assertEqual(lines_left([*others, *table.lines], out), [])

    def test_the_lines_of_a_wrapped_name_come_out_in_one_cell(self):
        names = [([(170, "בתים"), (270, "דירות"), (370, "שכירות"), (470, "מחיר")], 72), ([(170, "חדשים"), (370, "ששולמה")], 88),
                 ([(170, "Homes"), (270, "Flats"), (370, "Rent"), (470, "Price")], 108), ([(170, "new"), (370, "paid")], 124)]
        rows = [["", "בתים/חדשים", "דירות", "שכירות/ששולמה", "מחיר"], ["", "Homes/new", "Flats", "Rent/paid", "Price"]]
        for inside in (True, False):
            for rtl in (False, True):
                with self.subTest(inside=inside, rtl=rtl):
                    table, page, others = sheet(names, inside=inside, rtl=rtl, group=False)
                    out = recover(table, page, rtl, others)
                    self.assertEqual([[text(c) for c in row][:: -1 if rtl else 1] for row in out.rows[:2]], rows)
                    self.assertEqual((len(out.rows), out.rowspans), (2 + 6, {}))
                    self.assertTrue(all(a < c and b < d for row in out.cell_boxes for a, b, c, d in row))
                    self.assertEqual(lines_left([*others, *table.lines], out), [])

    def test_a_wrapped_name_goes_on_beside_a_name_in_the_other_language(self):
        # "Flats" stands on the line where the Hebrew names beside it are not at their end yet.
        names = [([(170, "בתים"), (270, "דירות"), (370, "שכירות"), (470, "מחיר")], 72),
                 ([(170, "חדשים"), (270, "Flats"), (370, "ששולמה"), (470, "Price")], 88),
                 ([(170, "Homes"), (370, "Rent")], 104), ([(170, "new"), (370, "paid")], 120)]
        rows = [["", "בתים/חדשים", "דירות", "שכירות/ששולמה", "מחיר"], ["", "Homes/new", "Flats", "Rent/paid", "Price"]]
        for rtl in (False, True):
            with self.subTest(rtl=rtl):
                table, page, others = sheet(names, rtl=rtl, group=False)
                out = recover(table, page, rtl, others)
                self.assertEqual([[text(c) for c in row][:: -1 if rtl else 1] for row in out.rows[:2]], rows)
                self.assertEqual(len(out.rows), 2 + 6)
                self.assertEqual(lines_left([*others, *table.lines], out), [])

    def test_a_unit_under_the_ruling_is_no_part_of_the_name_above_it(self):
        names = [([(170, "בתים"), (270, "דירות"), (370, "שכירות"), (470, "מחיר")], 72), ([(170, "Homes"), (270, "Flats"), (370, "Rent"), (470, "Price")], 110),
                 ([(170, "new"), (370, "paid")], 126), ([(170, "each")], 142)]
        for rtl in (False, True):
            with self.subTest(rtl=rtl):
                table, page, others = sheet(names, rtl=rtl, group=False)
                out = recover(table, page, rtl, others)
                self.assertEqual([[text(c) for c in row][:: -1 if rtl else 1] for row in out.rows[1:3]],
                                 [["", "Homes/new", "Flats", "Rent/paid", "Price"], ["", "each", "", "", ""]])

    def test_a_line_in_both_languages_goes_on_with_a_name_only_where_it_is_as_close(self):
        # "קבוצות" and "groups" share a line: below the Hebrew name, at the usual step or well apart from it.
        def names(y):
            return [([(170, "בתים"), (270, "דירות"), (370, "שכירות"), (470, "מחיר")], 72), ([(170, "חדשים"), (370, "ששולמה")], 86),
                    ([(355, "קבוצות"), (400, "groups")], y), ([(170, "Homes"), (270, "Flats"), (370, "Rent"), (470, "Price")], 134)]
        for y, expected in ((101, ["שכירות/ששולמה/קבוצות groups", "Rent"]), (112, ["שכירות/ששולמה", "קבוצות groups", "Rent"])):
            for rtl in (False, True):
                with self.subTest(y=y, rtl=rtl):
                    table, page, others = sheet(names(y), rtl=rtl, group=False)
                    out = recover(table, page, rtl, others)
                    column = [text(row[:: -1 if rtl else 1][3]) for row in out.rows[:-6]]
                    self.assertEqual([" ".join(sorted(t.split(), key=lambda w: w == "groups")) for t in column if t], expected)

    def test_a_name_goes_on_beside_a_sign_on_its_line(self):
        names = [([(170, "בתים"), (270, "דירות"), (370, "שכירות"), (470, "מחיר")], 72), ([(170, "Homes"), (270, "Flats"), (370, "Rent"), (470, "Price")], 100),
                 ([(170, "sold"), (270, "(2)"), (370, "(3)"), (470, "(4)")], 118)]
        for rtl in (False, True):
            with self.subTest(rtl=rtl):
                table, page, others = sheet(names, rtl=rtl, group=False)
                out = recover(table, page, rtl, others)
                self.assertEqual([[text(c) for c in row][:: -1 if rtl else 1] for row in out.rows[1:-6]],
                                 [["", "Homes/sold", "Flats", "Rent", "Price"], ["", "", "(2)", "(3)", "(4)"]])

    def test_column_numbers_keep_to_one_row_below_names_of_one_row_and_of_two(self):
        names = [([(170, "בתים"), (270, "דירות"), (370, "שכירות"), (450, "מחיר"), (492, "Price")], 72), ([(170, "Homes"), (270, "Flats"), (370, "Rent")], 100),
                 ([(170, "(1)"), (270, "(2)"), (370, "(3)"), (470, "(4)")], 126)]
        for rtl in (False, True):
            with self.subTest(rtl=rtl):
                table, page, others = sheet(names, rtl=rtl, boxes=False)
                draw = ImageDraw.Draw(page)
                for ruling in ((130, TOP, 516, TOP), (4, FOOT, 516, FOOT), *((x, TOP, x, FOOT) for x in (130, 230, 330, 430, 516))):
                    draw.line(ruling, fill=0, width=2)
                out = recover(table, page, rtl, others)
                self.assertEqual([[text(c) for c in row][:: -1 if rtl else 1] for row in out.rows[1:-6]],
                                 [["", "Homes", "Flats", "Rent", ""], ["", "(1)", "(2)", "(3)", "(4)"]])

    def test_a_line_that_runs_on_into_the_next_box_is_no_part_of_the_names_above_it(self):
        # One line over two columns: through the ruling between them, or under the end of a ruling that stops short.
        for reach, unit, joined in ((FOOT, [(292, "(each"), (352, "thousand)")], False), (120, [(270, "each"), (370, "year")], False),
                                    (FOOT, [(270, "each"), (370, "year")], True)):
            names = [([(170, "בתים"), (270, "דירות"), (370, "שכירות"), (470, "מחיר")], 72),
                     ([(170, "Homes"), (270, "Flats"), (370, "Rent"), (470, "Price")], 102), (unit, 126)]
            left, right = unit[0][1], unit[1][1]
            for rtl in (False, True):
                with self.subTest(reach=reach, unit=unit, rtl=rtl):
                    table, page, others = sheet(names, rtl=rtl, boxes=False)
                    draw = ImageDraw.Draw(page)
                    for ruling in ((130, TOP, 516, TOP), (4, FOOT, 516, FOOT), (330, TOP, 330, reach), *((x, TOP, x, FOOT) for x in (130, 230, 430, 516))):
                        draw.line(ruling, fill=0, width=2)
                    out = recover(table, page, rtl, others)
                    self.assertEqual([[text(c) for c in row][:: -1 if rtl else 1] for row in out.rows[1:-6]],
                                     [["", "Homes", f"Flats/{left}", f"Rent/{right}", "Price"]] if joined
                                     else [["", "Homes", "Flats", "Rent", "Price"], ["", "", left, right, ""]])

    def test_a_group_over_a_column_without_a_box_of_its_own_is_no_part_of_the_columns_name(self):
        # No ruling closes the last column. The first one, with names of rows, has one name past the ruling beside it.
        names = [([(230, "שנים"), (370, "שכירות"), (470, "2025")], 72), ([(60, "Place"), (230, "Years")], 86),
                 ([(60, "names"), (170, "חדש"), (270, "ישן"), (470, "מחיר")], 104), ([(170, "New"), (270, "Old"), (370, "Rent"), (470, "Price")], 126)]
        for numbered in (False, True):
            for rtl in (False, True):
                with self.subTest(numbered=numbered, rtl=rtl):
                    table, page, others = sheet(names, rtl=rtl, boxes=False)
                    draw = ImageDraw.Draw(page)
                    for ruling in ((130, TOP, 430, TOP), (4, FOOT, 516, FOOT), (130, MIDDLE, 330, MIDDLE), (130, TOP, 130, FOOT), (230, MIDDLE, 230, FOOT),
                                   (330, TOP, 330, FOOT), (430, TOP, 430, FOOT)):
                        draw.line(ruling, fill=0, width=2)
                    for r, row in enumerate(table.rows[-6:]):  # the names of the rows can have figures in them
                        if numbered:
                            row[-1 if rtl else 0][0].words.append(OcrWord(f"{20 + r}-{24 + r}", [80, 170 + 30 * r, 118, 184 + 30 * r], 94))
                    out = recover(table, page, rtl, others)
                    header = [text(c) for row in out.rows[:-6] for c in row]
                    self.assertIn("Place/names", header)
                    self.assertIn("2025", header)
                    self.assertIn("מחיר", header)

    def test_a_line_of_column_numbers_is_no_part_of_the_names_above_it(self):
        names = [([(170, "בתים"), (270, "דירות"), (370, "שכירות"), (470, "מחיר")], 72), ([(170, "Homes"), (270, "Flats"), (370, "Rent"), (470, "Price")], 102),
                 ([(170, "new"), (270, "sold"), (370, "paid"), (470, "asked")], 118), ([(170, "(1)"), (270, "(2)"), (370, "(3)"), (470, "(4)")], 134)]
        for rtl in (False, True):
            with self.subTest(rtl=rtl):
                table, page, others = sheet(names, rtl=rtl, group=False)
                out = recover(table, page, rtl, others)
                self.assertEqual([[text(c) for c in row][:: -1 if rtl else 1] for row in out.rows[1:3]],
                                 [["", "Homes/new", "Flats/sold", "Rent/paid", "Price/asked"], ["", "(1)", "(2)", "(3)", "(4)"]])

    def test_a_printed_line_beside_a_ruling_has_one_cell_for_each_column(self):
        # The ruling under the group's title is at 100: "New" and "Old" stand just under it, the names beside them just above.
        header = [([(60, "יישוב"), (180, "בתים"), (380, "שכירות"), (470, "מחיר")], 76), ([(180, "חדש"), (280, "ישן")], 96),
                  ([(60, "Place"), (380, "Rent"), (470, "Price")], 91), ([(180, "New"), (280, "Old")], 122)]
        for rtl in (False, True):
            table, page, _ = sheet(header, rtl=rtl)
            out = recover(table, page, rtl)
            self.assertEqual([text(c) for c in out.rows[1]][:: -1 if rtl else 1], ["Place", "חדש", "ישן", "Rent", "Price"])
            self.assertEqual({sum(out.spans.get((r, k), 1) for k in range(len(row))) for r, row in enumerate(out.rows)}, {5})

    def test_a_name_beside_a_box_is_not_put_into_it(self):
        for right, left, inside, kept in ((532, None, True, False), (520, None, True, True), (None, 14, True, True), (None, 14, False, False),
                                          (None, None, True, True)):
            with self.subTest(right=right, left=left, inside=inside):
                names = [(85, "Place"), (180, "New"), (280, "Old"), (380, "Rent"), (490 if right != 520 else 485, "Price")]
                names += [(right, "Tax")] if right else []
                names += [(left, "No.")] if left else []
                table, page, others = sheet([HEADER[0], (names, 106)], inside=inside)
                ImageDraw.Draw(page).line((36, TOP, 36, FOOT), fill=0, width=2)
                out = recover(table, page, False, others)
                self.assertEqual(out is not None, kept)
                if kept:  # numbers and names of the rows that stand in one column of the table are parted later
                    self.assertEqual(sorted(text(out.rows[0][0]).split()), ["No.", "Place"] if left else ["Place"])

    def test_a_second_box_over_one_column_leaves_the_header_as_it_is(self):
        for units in (False, True):
            for name, kept in ((None, True), ("Tax", False)):
                with self.subTest(units=units, name=name):
                    names = [(60, "Place"), (180, "New"), (280, "Old"), (360, "Rent"), (470, "Price"), *([(408, name)] if name else [])]
                    table, page, _ = sheet([HEADER[0], (names, 106)])
                    ImageDraw.Draw(page).line((388, TOP, 388, FOOT), fill=0, width=2)
                    for row in table.rows[2:] if units else ():
                        y = row[3][0].words[0].bbox[1]
                        row[3][0].words.append(OcrWord("km", [398, y, 414, y + 14], 94))
                    self.assertEqual(recover(table, page, False) is not None, kept)

    def test_two_names_do_not_meet_where_a_box_or_a_ruling_is_missing(self):
        box = (486, TOP, 550, FOOT)
        for words, extra, kept in (([(456, "Price")], None, True), ([(456, "Price"), (510, "Tax")], box, False),
                                   ([(456, "Price")], box, True), ([(456, "Price"), (526, "Rooms")], None, False),
                                   ([(456, "Price"), (501, "asked")], None, True), ([(456, "Price"), (526, "מחיר")], None, True)):
            for rtl in (False, True):
                with self.subTest(words=words, box=extra, rtl=rtl):
                    header = [HEADER[0], ([(60, "Place"), (180, "New"), (280, "Old"), (380, "Rent"), *words], 106)]
                    table, page, _ = sheet(header, rtl=rtl, boxes=False)
                    draw = ImageDraw.Draw(page)
                    for ruling in ((4, TOP, 516, TOP), (4, FOOT, 516, FOOT), (130, MIDDLE, 330, MIDDLE), (130, TOP, 130, FOOT),
                                   (230, MIDDLE, 230, FOOT), (330, TOP, 330, FOOT), (430, TOP, 430, FOOT)):
                        draw.line(ruling, fill=0, width=2)
                    if extra:
                        draw.rectangle(extra, outline=0, width=2)
                    out = recover(table, page, rtl)
                    self.assertEqual(out is not None, kept)
                    if kept:
                        self.assertEqual(sorted(text(out.rows[0][0 if rtl else -1]).split()), sorted(t for _, t in words))

    def test_two_names_over_two_columns_without_a_ruling_between_them_are_not_one(self):
        for words, kept in (([(380, "Rent"), (470, "Price")], False), ([(405, "Rent"), (445, "paid")], True)):
            with self.subTest(words=words):
                table, page, _ = sheet([HEADER[0], ([(60, "Place"), (180, "New"), (280, "Old"), *words], 106)], boxes=False)
                for row in table.rows[2:]:
                    row[0][0].words[0].text = "2,500"
                draw = ImageDraw.Draw(page)
                for ruling in ((4, TOP, 516, TOP), (4, FOOT, 516, FOOT), (130, MIDDLE, 330, MIDDLE), (4, TOP, 4, FOOT), (130, TOP, 130, FOOT),
                               (230, MIDDLE, 230, FOOT), (330, TOP, 330, FOOT), (516, TOP, 516, FOOT)):
                    draw.line(ruling, fill=0, width=2)
                out = recover(table, page, False)
                self.assertEqual([text(c) for c in out.rows[0]] if out else None, ["Place", "Homes sold", "Rent paid"] if kept else None)

    def test_boxes_decide_before_the_gaps_between_words(self):
        now = lambda: False
        for inside, rows in ((True, 9), (False, 6)):  # the names in the table, or left outside it
            table, page, others = sheet(HEADER, inside=inside)
            found = numeric_headers.recover(table, page, False, now, others)
            self.assertEqual((len(table.rows), len(found.rows), found.spans), (rows, 8, {(0, 1): 2}))
            self.assertEqual([text(c) for c in found.rows[1]], ["New", "Old"])
        # Without them, the gaps take the group's name over the names beside it as well.
        table, page, others = sheet(HEADER)
        with patch("heocr.pdf.boxed_headers.recover", return_value=None):
            self.assertEqual(numeric_headers.recover(table, page, False, now, others).spans, {(0, 0): 2, (0, 1): 3})

    def test_an_empty_box_over_two_names_stays_empty(self):
        names = [(60, "Place"), (180, "New"), (280, "Old"), (380, "Rent"), (470, "Price")]
        for rtl in (False, True):
            table, page, others = sheet([(names, 106)], rtl=rtl)
            out = numeric_headers.recover(table, page, rtl, lambda: False, others)
            self.assertEqual([[text(c) for c in row][:: -1 if rtl else 1] for row in out.rows[:2]], [["Place", "", "", "Rent", "Price"], ["New", "Old"]])
            self.assertEqual([[text(c) for c in row] for row in out.rows[2:]], [[text(c) for c in row] for row in table.rows[1:]])

    def test_the_title_in_bands_above_the_names_stays_outside(self):
        title = [([(200, "Rents"), (260, "by"), (310, "place")], 14), ([(260, "Printed"), (330, "today")], 46)]
        for rtl in (False, True):
            for bands in (((4, 5, 516, 38), (4, 38, 516, TOP)), ((4, 38, 516, TOP),)):
                with self.subTest(rtl=rtl, bands=len(bands)):
                    table, page, others = sheet([*title[-len(bands):], *HEADER], inside=False, rtl=rtl)
                    draw = ImageDraw.Draw(page)
                    for band in bands:
                        draw.rectangle(band, outline=0, width=2)
                    draw.line((4, TOP, 4, FOOT), fill=0, width=2)
                    out = recover(table, page, rtl, others)
                    self.check(out, rtl)
                    self.assertEqual([l.text for l in others if not any(l is x for x in out.lines)], [x.text for x in others[: len(bands)]])

    def test_without_boxes_nothing_changes(self):
        table, page, _ = sheet(HEADER, boxes=False)
        self.assertIsNone(recover(table, page, False))


if __name__ == "__main__":
    unittest.main()
