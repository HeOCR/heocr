"""Column names left above a dense scanned number table, on invented sheets. No OCR executable or weights."""
from types import SimpleNamespace
import unittest

from heocr.contract import Block, Document, Page
from heocr.ocr.tesseract import OcrLine, OcrWord
from heocr.pdf.headers_above import with_lines_above
from heocr.pdf.numeric_headers import _in_order
from heocr.pdf.ocrrows import Piece, TableRows, lines_left
from heocr.pdf.reader import _ocr_row_tables

EDGES = [0, 120, 220, 320, 420, 520]  # a column of row names, then four of figures


def line(items, y):
    words = [OcrWord(text, [x - 4 * len(text), y, x + 4 * len(text), y + 14], 94) for x, text in items]
    return OcrLine(" ".join(w.text for w in words), [min(w.bbox[0] for w in words), y, max(w.bbox[2] for w in words), y + 14],
                   [94] * len(words), ("1", str(y)), words)


def sheet(header, *, rtl=False):
    """The table as the number columns give it, and the lines above it. ``header``: (words, y) lines."""
    body = [line([(60, "Name"), *((170 + 100 * k, f"{1000 + 10 * r + k:,}") for k in range(4))], 170 + 30 * r) for r in range(6)]
    rows, places = [], []
    for source in body:
        row = [[Piece(source, [word])] for word in source.words]
        place = [[a, source.bbox[1] - 8, b, source.bbox[1] + 22] for a, b in zip(EDGES, EDGES[1:])]
        rows.append(row[::-1] if rtl else row)
        places.append(place[::-1] if rtl else place)
    return TableRows(rows, body, cell_boxes=places), [line(items, y) for items, y in header]


def text(cell):
    return "/".join(" ".join(w.text for w in piece.words) for piece in cell)


class HeadersAboveTest(unittest.TestCase):
    def test_a_line_in_two_languages_keeps_the_order_of_each(self):
        def read(*items):  # from left to right on the page
            return " ".join(w.text for w in _in_order(line([(60 * k, text) for k, text in enumerate(items, 1)], 0).words))

        self.assertEqual(read("Start", "of", "month(1)", "חודש(1)", "תחילת"), "Start of month(1) תחילת חודש(1)")
        self.assertEqual(read("List", "of", "חנויות", "קטנות", "בעיר"), "בעיר קטנות חנויות List of")
        self.assertEqual(read("Over", "5", "km", 'ק"מ', "5", "מעל"), 'Over 5 km מעל 5 ק"מ')
        self.assertEqual(read("1990", "2000"), "1990 2000")

    def test_names_in_two_languages_above_a_table_keep_their_lines(self):
        header = [([(170, "בתים"), (270, "דירות"), (370, "שכירות"), (470, "מחיר")], 116),
                  ([(170, "Homes"), (270, "Flats"), (370, "Rent"), (470, "Price")], 134)]
        for rtl in (False, True):
            table, others = sheet(header, rtl=rtl)
            out = with_lines_above(table, others, rtl)
            self.assertEqual([[text(c) for c in row][:: -1 if rtl else 1] for row in out.rows[:2]],
                             [["", "בתים", "דירות", "שכירות", "מחיר"], ["", "Homes", "Flats", "Rent", "Price"]])
            self.assertEqual(out.rows[2:], table.rows)
            self.assertTrue(all(b < d for row in out.cell_boxes for _, b, _, d in row))

    def test_overlapping_names_keep_the_document_serializable(self):
        english = ([(170, "Homes"), (270, "Flats"), (370, "Rent"), (470, "Price")], 160)
        hebrew = ([(170, "בתים"), (270, "דירות"), (370, "שכירות"), (470, "מחיר")], 140)
        for header in ([english], [hebrew, english]):
            for rtl in (False, True):
                with self.subTest(languages=len(header), rtl=rtl):
                    table, others = sheet(header, rtl=rtl)
                    # The first figures start at 170. Their grid starts just above the last names,
                    # whose ink extends four pixels into the figures.
                    for box in table.cell_boxes[0]:
                        box[1] = 158
                    body_boxes = [[box.copy() for box in row] for row in table.cell_boxes]
                    out = with_lines_above(table, others, rtl)
                    doc = Document("0" * 64, 0, "pdf", "invented scan", pages=[Page(0, 520, 400, "T5", "ocr")])
                    doc._rtl = rtl
                    engine = SimpleNamespace(lang="heb", psm=3, version="scripted")
                    blocks, _ = _ocr_row_tables(doc, 0, engine, [out], 1)
                    doc.blocks = [Block("text", text="Inventory", source="text_layer", page=0), *blocks]
                    block = doc.to_dict()["blocks"][1]
                    self.assertEqual(block["bbox"], [0, min(158, header[0][1]), 520, 342])
                    cells = block["cells"]
                    self.assertEqual(len(cells), len(header) + len(table.rows))
                    for row, (items, _) in zip(cells, header):
                        self.assertEqual([c["text"] for c in row][::-1 if rtl else 1], ["", *(name for _, name in items)])
                    self.assertEqual(out.rows[len(header):], table.rows)
                    self.assertEqual(out.cell_boxes[len(header):], body_boxes)
                    for row, (_, top) in zip(out.cell_boxes, header):
                        expected = [[a, top, b, 160] for a, b in zip(EDGES, EDGES[1:])]
                        self.assertEqual(row, expected[::-1] if rtl else expected)

    def test_wrapped_names_above_a_table_come_in(self):
        # Each name is centred at its own height, so lines of neighbours stand half a line apart.
        header = [([(170, "Homes"), (370, "Rent")], 100), ([(60, "Place"), (270, "Old")], 108), ([(170, "sold"), (370, "paid")], 118),
                  ([(270, "homes")], 126), ([(170, "new")], 136)]
        for rtl in (False, True):
            table, others = sheet(header, rtl=rtl)
            out = with_lines_above(table, [line([(180, "Homes"), (212, "by"), (244, "place"), (290, "today")], 78), *others], rtl)
            self.assertEqual([text(c) for c in out.rows[0]][:: -1 if rtl else 1], ["Place", "Homes/sold/new", "Old/homes", "Rent/paid", ""])
            self.assertIs(out.rows[1], table.rows[0])
            self.assertEqual(len(out.lines), len(table.lines) + len(others))

    def test_a_note_beside_the_column_names_stays_in_the_text(self):
        for rtl in (False, True):
            header = [([(170, "Homes"), (270, "Flats"), (370, "Rent"), (470, "Price"), (600, "Sheet"), (650, "12")], 116),
                      ([(170, "new"), (270, "new"), (370, "paid"), (470, "asked")], 134)]
            table, others = sheet(header, rtl=rtl)
            out = with_lines_above(table, others, rtl)
            self.assertEqual([text(c) for c in out.rows[0]][:: -1 if rtl else 1], ["", "Homes/new", "Flats/new", "Rent/paid", "Price/asked"])
            note, = lines_left([*others, *table.lines], out)
            self.assertEqual((note.text, len(note.confidences), note.words), ("Sheet 12", 2, others[0].words[-2:]))
            self.assertEqual(note.bbox, [note.words[0].bbox[0], note.words[0].bbox[1], note.words[1].bbox[2], note.words[1].bbox[3]])
            self.assertEqual(len(others[0].words), 6)
            self.assertEqual(lines_left(others, table), others)

    def test_a_title_or_text_above_a_table_is_no_header(self):
        table, _ = sheet([])
        title = line([(180, "Homes"), (222, "sold"), (252, "by"), (286, "place")], 140)
        self.assertIsNone(with_lines_above(table, [title], False))
        self.assertIsNone(with_lines_above(table, [line([(270, "2024")], 140)], False))
        far = line([(60, "Place"), (170, "New"), (270, "Old"), (370, "Rent")], 60)
        self.assertIsNone(with_lines_above(table, [far], False))

    def test_names_found_in_one_language_of_two_are_left_as_they_are(self):
        english = [([(170, "Homes"), (270, "Flats"), (370, "Rent"), (470, "Price")], 116), ([(170, "new"), (370, "paid")], 134)]
        hebrew = ([(170, "בתים"), (270, "דירות"), (370, "שכירות"), (470, "מחיר")], 60)
        table, others = sheet(english)
        self.assertIsNotNone(with_lines_above(table, others, False))
        table, others = sheet([hebrew, *english])
        self.assertIsNone(with_lines_above(table, others, False))

    def test_headings_of_several_columns_are_not_the_names_first_lines(self):
        names = [(60, "Place"), (170, "New"), (270, "Old"), (370, "New"), (470, "Old")]
        for rtl in (False, True):
            for step, joined in ((0, True), (40, False)):
                table, others = sheet([([(170 + step, "Homes"), (370 + step, "Flats"), (60 + step, "Area")], 126)], rtl=rtl)
                first = line(names, 146)
                row = [[Piece(first, [w])] for w in first.words]
                place = [[a, 142, b, 162] for a, b in zip(EDGES, EDGES[1:])]
                table = TableRows([row[::-1] if rtl else row, *table.rows], [first, *table.lines],
                                  cell_boxes=[place[::-1] if rtl else place, *table.cell_boxes])
                out = with_lines_above(table, others, rtl)
                self.assertEqual(out is not None, joined)
                if joined:
                    self.assertEqual([text(c) for c in out.rows[0]][:: -1 if rtl else 1], ["Area/Place", "Homes/New", "Old", "Flats/New", "Old"])

    def test_headings_over_names_that_both_stand_above_a_table_stay_in_the_text(self):
        names = [(60, "Place"), (170, "New"), (270, "Old"), (370, "New"), (470, "Old")]
        for rtl in (False, True):
            for headings in ([(220, "Homes"), (420, "Flats")], [(60, "Area"), (220, "Homes"), (420, "Flats")],
                             [(60, "Area"), (170, "Homes"), (270, "Flats"), (420, "Income")]):
                with self.subTest(rtl=rtl, headings=headings):
                    table, others = sheet([(headings, 116), (names, 136)], rtl=rtl)
                    out = with_lines_above(table, others, rtl)
                    self.assertEqual([text(c) for c in out.rows[0]][:: -1 if rtl else 1], ["Place", "New", "Old", "New", "Old"])
                    self.assertEqual(lines_left(others, out), others[:1])

    def test_a_heading_over_names_in_two_languages_has_its_own_row(self):
        header = [([(60, "Area"), (220, "Homes"), (420, "Flats")], 96), ([(170, "New"), (270, "Old"), (370, "New"), (470, "Old")], 116),
                  ([(170, "חדש"), (270, "ישן"), (370, "חדש"), (470, "ישן")], 134)]
        for rtl in (False, True):
            table, others = sheet(header, rtl=rtl)
            out = with_lines_above(table, others, rtl)
            rows = [[text(c) for c in row][:: -1 if rtl else 1] for row in out.rows[:3]]
            self.assertEqual(rows[1:], [["", "New", "Old", "New", "Old"], ["", "חדש", "ישן", "חדש", "ישן"]])
            self.assertEqual([t for t in rows[0] if t], ["Area", "Homes", "Flats"])
            self.assertEqual(out.rows[3:], table.rows)

    def test_a_title_in_another_language_does_not_make_the_names_two(self):
        header = [([(420, "דירות")], 96), ([(220, "בתים"), (420, "Flats")], 116),
                  ([(60, "Place"), (170, "Newest"), (270, "Oldest"), (370, "Newest"), (470, "Oldest")], 136)]
        for rtl in (False, True):
            table, others = sheet(header, rtl=rtl)
            out = with_lines_above(table, others, rtl)
            self.assertEqual([text(c) for c in out.rows[0]][:: -1 if rtl else 1], ["Place", "Newest", "Oldest", "Newest", "Oldest"])
            self.assertEqual(lines_left(others, out), others[:2])

    def test_a_row_of_figures_above_the_names_is_not_theirs(self):
        names = [(170, "Homes"), (270, "Flats"), (370, "Rent"), (470, "Price")]
        total = [(60, "Total"), *((170 + 100 * k, f"9,00{k}") for k in range(4))]
        table, others = sheet([(total, 116), (names, 136)])
        out = with_lines_above(table, others, False)
        self.assertEqual([text(c) for c in out.rows[0]], ["", "Homes", "Flats", "Rent", "Price"])
        self.assertEqual(lines_left(others, out), others[:1])
        table, others = sheet([(names, 116), (total, 136)])  # the table's own first row, left out: its figures are no names
        self.assertIsNone(with_lines_above(table, others, False))
        table, others = sheet([([(170 + 100 * k, str(1931 + k)) for k in range(4)], 136)])
        self.assertIsNotNone(with_lines_above(table, others, False))  # years are names

    def test_a_page_number_just_outside_the_table_is_no_name(self):
        table, others = sheet([([(-20, "7"), (170, "Homes"), (270, "Flats"), (370, "Rent"), (470, "Price")], 136)])
        out = with_lines_above(table, others, False)
        self.assertEqual([text(c) for c in out.rows[0]], ["", "Homes", "Flats", "Rent", "Price"])
        self.assertEqual([line.text for line in lines_left(others, out)], ["7"])


if __name__ == "__main__":
    unittest.main()
