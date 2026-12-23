"""Column names printed in boxes over a dense number table, on invented sheets. No OCR executable or weights."""
import unittest

from PIL import Image, ImageDraw

from heocr.ocr.tesseract import OcrLine, OcrWord
from heocr.pdf.boxed_headers import recover, with_lines_above
from heocr.pdf.ocrrows import Piece, TableRows

EDGES = [0, 120, 220, 320, 420, 520]  # a column of row names, then four of figures
TOP, MIDDLE, FOOT = 70, 100, 150


def line(items, y):
    words = [OcrWord(text, [x - 4 * len(text), y, x + 4 * len(text), y + 14], 94) for x, text in items]
    return OcrLine(" ".join(w.text for w in words), [min(w.bbox[0] for w in words), y, max(w.bbox[2] for w in words), y + 14],
                   [94] * len(words), ("1", str(y)), words)


def sheet(header, *, inside=True, rtl=False, boxes=True, extra=None):
    """The table as the number columns give it: every word in the column its middle stands in. ``header``: (words, y) lines."""
    lines = [line(items, y) for items, y in header]
    body = [line([(60, "Name"), *((170 + 100 * k, f"{1000 + 10 * r + k:,}") for k in range(4))], 170 + 30 * r) for r in range(6)]
    page = Image.new("L", (560, 380), 255)
    draw = ImageDraw.Draw(page)
    if boxes:
        for y in (TOP, FOOT):
            draw.line((4, y, 516, y), fill=0, width=2)
        draw.line((130, MIDDLE, 330, MIDDLE), fill=0, width=2)
        for x, top in ((130, TOP), (230, MIDDLE), (330, TOP), (430, TOP), (516, TOP)):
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
        self.assertEqual([text(c) for c in out.rows[0]], ["Homes by place", "2024"])
        self.assertEqual([text(c) for c in out.rows[1]], ["Place/names", "Homes sold", "Rent/paid", "Price/asked"])
        self.assertEqual(len(out.rows), 9)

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

    def test_a_title_or_text_above_a_table_is_no_header(self):
        table, page, _ = sheet(HEADER, inside=False, boxes=False)
        title = line([(180, "Homes"), (222, "sold"), (252, "by"), (286, "place")], 140)
        self.assertIsNone(with_lines_above(table, [title], False))
        self.assertIsNone(with_lines_above(table, [line([(270, "2024")], 140)], False))
        far = line([(60, "Place"), (170, "New"), (270, "Old"), (370, "Rent")], 60)
        self.assertIsNone(with_lines_above(table, [far], False))


if __name__ == "__main__":
    unittest.main()
