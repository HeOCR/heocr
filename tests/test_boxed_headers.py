"""Column names printed in boxes over a dense number table, on invented sheets. No OCR executable or weights."""
import unittest

from PIL import Image, ImageDraw

from heocr.ocr.tesseract import OcrLine, OcrWord
from heocr.pdf.boxed_headers import recover, with_lines_above
from heocr.pdf.numeric_headers import _in_order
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

    def test_a_line_in_two_languages_keeps_the_order_of_each(self):
        def read(*items):  # from left to right on the page
            return " ".join(w.text for w in _in_order(line([(60 * k, text) for k, text in enumerate(items, 1)], 0).words))

        self.assertEqual(read("Start", "of", "month(1)", "חודש(1)", "תחילת"), "Start of month(1) תחילת חודש(1)")
        self.assertEqual(read("List", "of", "חנויות", "קטנות", "בעיר"), "בעיר קטנות חנויות List of")
        self.assertEqual(read("Over", "5", "km", 'ק"מ', "5", "מעל"), 'Over 5 km מעל 5 ק"מ')
        self.assertEqual(read("1990", "2000"), "1990 2000")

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
                                       ([*two, (300, "2024")], ["Homes sold", "2024", "בתים שנמכרו"], {(0, 1): 3}),
                                       ([(230, "Homes"), (280, "sold")], ["Homes sold"], {(0, 0): 5})):
            table, page, _ = sheet([(words, 20), *HEADER])
            out = recover(table, page, False)
            self.assertEqual([sorted(text(c).split()) for c in out.rows[0]], [sorted(t.split()) for t in expected])
            self.assertEqual({k: v for k, v in out.spans.items() if k[0] == 0}, spans)
            self.assertEqual([text(c) for c in out.rows[1]], ["Place/names", "Homes sold", "Rent/paid", "Price/asked"])

    def test_a_header_in_two_languages_has_a_row_for_each_printed_line(self):
        names = [([(170, "בתים"), (270, "דירות"), (370, "שכירות"), (470, "מחיר")], 72),
                 ([(170, "חדשים"), (370, "ששולמה")], 90),
                 ([(170, "Homes"), (270, "Flats"), (370, "Rent"), (470, "Price")], 108),
                 ([(170, "new"), (370, "paid")], 122), ([(370, ":")], 134)]
        rows = [["", "בתים", "דירות", "שכירות", "מחיר"], ["", "חדשים", "", "ששולמה", ""],
                ["", "Homes", "Flats", "Rent", "Price"], ["", "new", "", "paid", ""]]
        for inside in (True, False):
            for rtl in (False, True):
                table, page, others = sheet(names, inside=inside, rtl=rtl, group=False)
                out = recover(table, page, rtl, others)
                self.assertEqual([[text(c).removesuffix("/:") for c in row][:: -1 if rtl else 1] for row in out.rows[:4]], rows)
                self.assertEqual((len(out.rows), out.rowspans), (4 + 6, {}))
                self.assertTrue(all(a < c and b < d for row in out.cell_boxes for a, b, c, d in row))
                self.assertEqual(lines_left([*others, *table.lines], out), [])

    def test_a_printed_line_beside_a_ruling_has_one_cell_for_each_column(self):
        # The ruling under the group's title is at 100: "New" and "Old" stand just under it, the names beside them just above.
        header = [([(60, "יישוב"), (180, "בתים"), (380, "שכירות"), (470, "מחיר")], 76), ([(180, "חדש"), (280, "ישן")], 96),
                  ([(60, "Place"), (380, "Rent"), (470, "Price")], 91), ([(180, "New"), (280, "Old")], 122)]
        for rtl in (False, True):
            table, page, _ = sheet(header, rtl=rtl)
            out = recover(table, page, rtl)
            self.assertEqual([text(c) for c in out.rows[1]][:: -1 if rtl else 1], ["Place", "חדש", "ישן", "Rent", "Price"])
            self.assertEqual({sum(out.spans.get((r, k), 1) for k in range(len(row))) for r, row in enumerate(out.rows)}, {5})

    def test_names_in_two_languages_above_a_table_without_boxes_keep_their_lines(self):
        header = [([(170, "בתים"), (270, "דירות"), (370, "שכירות"), (470, "מחיר")], 116),
                  ([(170, "Homes"), (270, "Flats"), (370, "Rent"), (470, "Price")], 134)]
        for rtl in (False, True):
            table, _, others = sheet(header, inside=False, rtl=rtl, boxes=False)
            out = with_lines_above(table, others, rtl)
            self.assertEqual([[text(c) for c in row][:: -1 if rtl else 1] for row in out.rows[:2]],
                             [["", "בתים", "דירות", "שכירות", "מחיר"], ["", "Homes", "Flats", "Rent", "Price"]])
            self.assertEqual(out.rows[2:], table.rows)
            self.assertTrue(all(b < d for row in out.cell_boxes for _, b, _, d in row))

    def test_without_boxes_nothing_changes(self):
        table, page, _ = sheet(HEADER, boxes=False)
        self.assertIsNone(recover(table, page, False))

    def test_wrapped_names_above_a_table_without_boxes_come_in(self):
        # Each name is centred at its own height, so lines of neighbours stand half a line apart.
        header = [([(170, "Homes"), (370, "Rent")], 100), ([(60, "Place"), (270, "Old")], 108), ([(170, "sold"), (370, "paid")], 118),
                  ([(270, "homes")], 126), ([(170, "new")], 136)]
        for rtl in (False, True):
            table, page, others = sheet(header, inside=False, rtl=rtl, boxes=False)
            out = with_lines_above(table, [line([(180, "Homes"), (212, "by"), (244, "place"), (290, "today")], 78), *others], rtl)
            self.assertEqual([text(c) for c in out.rows[0]][:: -1 if rtl else 1], ["Place", "Homes/sold/new", "Old/homes", "Rent/paid", ""])
            self.assertIs(out.rows[1], table.rows[0])
            self.assertEqual(len(out.lines), len(table.lines) + len(others))

    def test_a_note_beside_the_column_names_stays_in_the_text(self):
        for rtl in (False, True):
            header = [([(170, "Homes"), (270, "Flats"), (370, "Rent"), (470, "Price"), (600, "Sheet"), (650, "12")], 116),
                      ([(170, "new"), (270, "new"), (370, "paid"), (470, "asked")], 134)]
            table, _, others = sheet(header, inside=False, rtl=rtl, boxes=False)
            out = with_lines_above(table, others, rtl)
            self.assertEqual([text(c) for c in out.rows[0]][:: -1 if rtl else 1], ["", "Homes/new", "Flats/new", "Rent/paid", "Price/asked"])
            note, = lines_left([*others, *table.lines], out)
            self.assertEqual((note.text, len(note.confidences), note.words), ("Sheet 12", 2, others[0].words[-2:]))
            self.assertEqual(note.bbox, [note.words[0].bbox[0], note.words[0].bbox[1], note.words[1].bbox[2], note.words[1].bbox[3]])
            self.assertEqual(len(others[0].words), 6)
            self.assertEqual(lines_left(others, table), others)

    def test_a_title_or_text_above_a_table_is_no_header(self):
        table, page, _ = sheet(HEADER, inside=False, boxes=False)
        title = line([(180, "Homes"), (222, "sold"), (252, "by"), (286, "place")], 140)
        self.assertIsNone(with_lines_above(table, [title], False))
        self.assertIsNone(with_lines_above(table, [line([(270, "2024")], 140)], False))
        far = line([(60, "Place"), (170, "New"), (270, "Old"), (370, "Rent")], 60)
        self.assertIsNone(with_lines_above(table, [far], False))


if __name__ == "__main__":
    unittest.main()
