"""Row names of a scanned number table that go on in a second line, on invented sheets. No OCR executable or weights."""
import unittest

from heocr.ocr.tesseract import OcrLine, OcrWord
from heocr.pdf.numeric_wraps import join
from heocr.pdf.ocrrows import Piece, TableRows

NAMES = [["Bakeries"], ["Repair of", "bicycles"], ["Toys and", "games"], ["Shops"], ["Paper", "and wooden", "boxes"], ["Glass"], ["Boats"]]


def cell(text, x, y):
    if not text:
        return []
    words = [OcrWord(t, [x + 60 * k, y, x + 60 * k + 7 * len(t), y + 14], 94) for k, t in enumerate(text.split())]
    return [Piece(OcrLine(text, [words[0].bbox[0], y, words[-1].bbox[2], y + 14], [94] * len(words), ("1", str(y)), words), words)]


def sheet(names=NAMES, *, step=18, gap=34, rtl=False, middle=False, header=True):
    """A row for each printed line, as the fitted grid gives it. Figures stand beside a name's last line, or ``middle``: at the
    height of its middle, in a row of their own when that lies between two lines."""
    rows, tops = [], []
    if header:
        rows.append([cell("Branch", 10, 20), cell("Homes", 300, 20), cell("Rent", 400, 20)])
        tops.append(20)
    y = 70
    for i, lines in enumerate(names):
        at = y + step * (len(lines) - 1) / (2 if middle else 1)
        for top in sorted({at, *(y + step * k for k in range(len(lines)))}):
            k = (top - y) / step
            rows.append([cell(lines[int(k)] if k == int(k) else "", 10, top),
                         *(cell(f"{1200 + 10 * i + c}" if top == at else "", 300 + 100 * c, top) for c in range(2))])
            tops.append(top)
        y += step * (len(lines) - 1) + gap
    edges = [0, 280, 380, 480]
    places = [[[a, t - 2, b, t + 16] for a, b in zip(edges, edges[1:])] for t in tops]
    if rtl:
        rows, places = [r[::-1] for r in rows], [r[::-1] for r in places]
    return TableRows(rows, [p.line for r in rows for c in r for p in c], cell_boxes=places)


def text(cell):
    return " ".join(piece.text for piece in cell)


class WrappedNamesTest(unittest.TestCase):
    def test_the_lines_of_a_name_and_its_figures_are_one_row(self):
        for rtl in (False, True):
            for middle in (False, True):
                with self.subTest(rtl=rtl, middle=middle):
                    table = sheet(rtl=rtl, middle=middle)
                    before = [[text(c) for c in r] for r in table.rows]
                    out = join(table)
                    self.assertEqual([[text(c) for c in r][:: -1 if rtl else 1] for r in out.rows],
                                     [["Branch", "Homes", "Rent"]]
                                     + [[" ".join(n), f"{1200 + 10 * i}", f"{1201 + 10 * i}"] for i, n in enumerate(NAMES)])
                    self.assertTrue(all(b < d for row in out.cell_boxes for _, b, _, d in row))
                    self.assertTrue(all(a[0][3] <= b[0][1] + 4 for a, b in zip(out.cell_boxes, out.cell_boxes[1:])))
                    self.assertEqual([[text(c) for c in r] for r in table.rows], before)  # the table given is left as it was

    def test_a_column_of_years_is_not_names(self):
        years = [["1998"], ["1999"], ["2000"], ["2001"], ["2002", "old series"], ["2003"], ["2004", "new series"]]
        self.assertIsNone(join(sheet(years)))
        self.assertIsNotNone(join(sheet([[f"Shop {n[0]}", *n[1:]] for n in years])))  # the same lines, with names

    def test_one_wrapped_name_is_too_little_to_go_by(self):
        one = [[f"Shop {c}"] for c in "ABCDEF"] + [["Shop G", "see the note"]]
        self.assertIsNone(join(sheet(one)))
        self.assertIsNotNone(join(sheet([["Shop X"], ["Shop Y", "and stall"], *one])))

    def test_names_in_two_languages_keep_a_row_for_each_line(self):
        table = sheet()
        for row, box in zip(table.rows, table.cell_boxes):
            name = " ".join("חנות" for _ in text(row[0]).split())
            row.append(cell(name, 500, box[0][1] + 2))
            box.append([480, box[0][1], 700, box[0][3]])
        self.assertIsNone(join(table))

    def test_evenly_spaced_lines_stay_rows(self):
        self.assertIsNone(join(sheet([["Bakeries"], ["Toys"], ["Shops"], ["Glass"], ["Boats"]])))
        self.assertIsNone(join(sheet(step=30, gap=34)))

    def test_two_records_close_together_stay_two_rows(self):
        table = sheet([["Bakeries"], ["Toys"], ["Shops"], ["Glass"], ["Boats"], ["Paper"]])
        for row, places in zip(table.rows[2:3], table.cell_boxes[2:3]):  # its own figures, just below the row above
            for c in row:
                for piece in c:
                    for word in piece.words:
                        word.bbox = [word.bbox[0], word.bbox[1] - 16, word.bbox[2], word.bbox[3] - 16]
        out = join(table)
        self.assertEqual(len((out or table).rows), len(table.rows))

    @staticmethod
    def parts(*parts):
        """A sheet of parts: rows 18 pixels apart within one, 34 between two. Each row is a name and its two other cells."""
        rows, places, y = [], [], 70
        for part in parts:
            for name, *rest in part:
                rows.append([cell(name, 10, y), *(cell(t, 300 + 100 * c, y) for c, t in enumerate(rest))])
                places.append([[a, y - 2, b, y + 16] for a, b in ((0, 280), (280, 380), (380, 480))])
                y += 18
            y += 16
        return TableRows(rows, [p.line for r in rows for c in r for p in c], cell_boxes=places)

    def test_the_heading_of_a_part_with_one_record_does_not_join_its_name(self):
        north = [("North", "", ""), ("Haifa", "1201", "1301"), ("Acre", "1202", "1302"), ("Safed", "1203", "1303")]
        out = join(self.parts(north, [("Centre", "", ""), ("Jaffa", "1204", "1304")], [("South", "", ""), ("Eilat", "1205", "1305")]))
        self.assertEqual([[text(c) for c in row] for row in out.rows] if out else None, None)

    def test_a_cell_does_not_take_the_figures_of_two_rows(self):
        wrapped = [[("Toys", "1201", "1301")], [("Repair of", "", ""), ("bicycles", "1202", "1302")], [("Glass", "1203", "1303")],
                   [("Paper and", "", ""), ("boxes", "1204", "1304")]]
        self.assertEqual(len(join(self.parts(*wrapped, [("Boats", "1205", "1305")])).rows), 5)
        for below in (("rented", "", "55"), ("rented", "-", "-"), ("Source: the", "invented", "yearbook")):
            with self.subTest(below=below):
                table = self.parts(*wrapped, [("Boats", "1205", "1305"), below])
                out = join(table) or table  # a row with half the usual figures is a record too: the sheet is left alone
                self.assertEqual([[text(c) for c in row] for row in out.rows[-2:]], [["Boats", "1205", "1305"], list(below)])

    def test_a_heading_without_figures_stays_a_row(self):
        table = sheet()
        heading = [cell("Factories", 10, 384), [], []]
        table.rows.append(heading)
        table.cell_boxes.append([[a, 382, b, 400] for a, b in ((0, 280), (280, 380), (380, 480))])
        self.assertEqual([text(c) for c in join(table).rows[-1]], ["Factories", "", ""])

    def test_a_table_with_merged_cells_or_without_names_is_left_alone(self):
        table = sheet()
        table.spans[0, 0] = 2
        self.assertIsNone(join(table))
        self.assertIsNone(join(TableRows([[cell("12", 10, 20 * i), cell("34", 90, 20 * i)] for i in range(9)], [],
                                         cell_boxes=[[[0, 20 * i, 80, 20 * i + 18], [80, 20 * i, 160, 20 * i + 18]] for i in range(9)])))


if __name__ == "__main__":
    unittest.main()
