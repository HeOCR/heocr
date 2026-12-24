"""The second look at a table's rows and columns (heocr.pdf.tablegrid). The network is played by a stand-in: no model file is needed."""
import unittest
from types import SimpleNamespace
from unittest import mock

from PIL import Image

from heocr import models
from heocr.ocr.tesseract import OcrLine, OcrWord
from heocr.pdf import reader, tablegrid
from heocr.pdf.ocrrows import Piece, TableRows

PAGE = Image.new("L", (600, 400), 255)


def word(text, x, y, width=40, height=20):
    return OcrWord(text, [x, y, x + width, y + height], 90.0)


def piece(*words):
    line = OcrLine(" ".join(w.text for w in words), [min(w.bbox[0] for w in words), words[0].bbox[1], max(w.bbox[2] for w in words), words[0].bbox[3]],
                   [w.confidence for w in words], ("1", "1"), list(words))
    return Piece(line, list(words))


def run_together(**more):
    """Three rows by two columns, right to left, of which heocr has run the last two rows together."""
    return TableRows([[[piece(word("שם", 400, 100))], [piece(word("סכום", 200, 100))]],
                      [[piece(word("דנה", 400, 140)), piece(word("יוסי", 400, 180))], [piece(word("12", 200, 140)), piece(word("34", 200, 180))]]],
                     **{"closed": True, **more})


def network(rows, columns, spans=(), width=200, height=40, left=200, top=100):
    """Sees rows by columns even cells over the table's frame; columns count from the left, boxes are in the cut-out picture."""
    def cells(picture):
        found, taken = [], set()
        for r in range(rows):
            for c in range(columns):
                if (r, c) in taken:
                    continue
                down, across = dict(spans).get((r, c), (1, 1))
                taken |= {(r + i, c + j) for i in range(down) for j in range(across)}
                found.append((r, c, down, across, [c * width, r * height, (c + across) * width, (r + down) * height]))
        return found, rows, columns
    return SimpleNamespace(cells=cells)


def texts(table):
    return [[" ".join(p.text for p in cell) for cell in row] for row in table.rows]


def words(table):
    return sorted(id(w) for row in table.rows for cell in row for p in cell for w in p.words)


class RegridTest(unittest.TestCase):
    def test_rows_run_together_come_apart_right_to_left(self):
        table = run_together()
        before = words(table)
        self.assertTrue(tablegrid.regrid(network(3, 2), table, PAGE, True))
        self.assertEqual(texts(table), [["שם", "סכום"], ["דנה", "12"], ["יוסי", "34"]])
        self.assertEqual(words(table), before)
        self.assertTrue(table.second_look)

    def test_left_to_right_keeps_the_order_of_the_picture(self):
        table = run_together()
        self.assertTrue(tablegrid.regrid(network(3, 2), table, PAGE, False))
        self.assertEqual(texts(table)[1], ["12", "דנה"])

    def test_fewer_rows_or_columns_are_not_taken(self):
        for rows, columns in ((1, 2), (2, 1), (1, 9), (9, 1)):
            table = run_together()
            before = texts(table)
            self.assertFalse(tablegrid.regrid(network(rows, columns), table, PAGE, True), (rows, columns))
            self.assertEqual(texts(table), before)
            self.assertFalse(table.second_look)

    def test_a_grid_of_the_same_size_is_not_taken(self):
        self.assertFalse(tablegrid.regrid(network(2, 2), run_together(), PAGE, True))

    def test_a_grid_with_an_empty_row_or_column_is_not_taken(self):
        for rows, columns in ((9, 2), (3, 5)):
            table = run_together()
            before = texts(table)
            self.assertFalse(tablegrid.regrid(network(rows, columns), table, PAGE, True), (rows, columns))
            self.assertEqual(texts(table), before)

    def test_a_printed_line_is_not_split_by_one_misplaced_cell(self):
        net, table = network(3, 2), run_together()
        def shifted(picture, cells=net.cells):
            found, rows, columns = cells(picture)
            return [(r, c, d, a, [b[0], b[1] - 30 * (r == 2 and c == 0), b[2], b[3] - 30 * (r == 2 and c == 0)]) for r, c, d, a, b in found], rows, columns
        self.assertTrue(tablegrid.regrid(SimpleNamespace(cells=shifted), table, PAGE, True))
        self.assertEqual(texts(table), [["שם", "סכום"], ["דנה", "12"], ["יוסי", "34"]])

    def test_merged_columns_of_the_old_grid_count(self):
        table = run_together(spans={(0, 1): 2})  # its first row covers three columns
        self.assertFalse(tablegrid.regrid(network(3, 2), table, PAGE, True))
        table.rows[0][1].append(piece(word("יחידה", 300, 100)))
        self.assertTrue(tablegrid.regrid(network(3, 3, width=100), table, PAGE, True))

    def test_merged_cells(self):
        table = run_together()
        self.assertTrue(tablegrid.regrid(network(3, 2, {(0, 0): (1, 2), (1, 1): (2, 1)}), table, PAGE, True))
        self.assertEqual(texts(table), [["שם סכום"], ["דנה יוסי", "12"], ["34"]])
        self.assertEqual((table.spans, table.rowspans), ({(0, 0): 2}, {(1, 0): 2}))

    def test_words_a_space_apart_stay_in_one_cell(self):
        number = piece(word("1", 380, 140, 15), word("234", 400, 140, 40))  # the columns' border runs between them
        table = TableRows([[[piece(word("שם", 500, 100)), piece(word("סכום", 200, 100))]], [[number]]], closed=True)
        self.assertTrue(tablegrid.regrid(network(2, 2, width=190), table, PAGE, True))
        self.assertIn("1 234", [text for row in texts(table) for text in row])

    def test_words_far_apart_are_told_apart(self):
        fused = piece(word("דנה", 400, 140), word("12", 200, 140))
        table = TableRows([[[piece(word("שם", 400, 100)), piece(word("סכום", 200, 100))]], [[fused]]], closed=True)
        self.assertTrue(tablegrid.regrid(network(2, 2), table, PAGE, True))
        self.assertEqual(texts(table)[1], ["דנה", "12"])

    def test_a_word_outside_every_cell_goes_to_the_nearest(self):
        table = run_together()
        table.rows[1][0].append(piece(word("סוף", 400, 260)))
        before = words(table)
        self.assertTrue(tablegrid.regrid(network(3, 2), table, PAGE, True))
        self.assertEqual(words(table), before)
        self.assertEqual(texts(table)[2][0], "יוסי סוף")

    def test_cell_places_are_kept_only_where_there_were_some(self):
        table = run_together(cell_boxes=[[[0, 0, 1, 1]] * 2] * 2)
        self.assertTrue(tablegrid.regrid(network(3, 2), table, PAGE, True))
        self.assertEqual([len(row) for row in table.cell_boxes], [2, 2, 2])
        for row, places in zip(table.rows, table.cell_boxes):
            for cell, place in zip(row, places):
                for p in cell:
                    self.assertTrue(place[0] <= p.bbox[0] and place[1] <= p.bbox[1] and place[2] >= p.bbox[2] and place[3] >= p.bbox[3])
        table = run_together()
        tablegrid.regrid(network(3, 2), table, PAGE, True)
        self.assertIsNone(table.cell_boxes)


class WhichTableTest(unittest.TestCase):
    def test_only_the_largest_and_only_from_rules_or_the_detector(self):
        small = TableRows([[[], []]], closed=True)
        self.assertIsNone(tablegrid.worth_a_look([]))
        for kind in ({"closed": True}, {"closed": False, "detector_score": 0.9}):
            table = run_together(**kind)
            self.assertIs(tablegrid.worth_a_look([small, table]), table)
        self.assertIsNone(tablegrid.worth_a_look([small, run_together(closed=False)]))
        self.assertIsNone(tablegrid.worth_a_look([run_together(closed=False, horizontal_rules=True)]))


class ReaderTest(unittest.TestCase):
    def document(self, **settings):
        return SimpleNamespace(_ocr_settings=settings, _rtl=True, _ocr_engines={}, _deadline=None, components={}, flags=[])

    def look(self, doc, tables, net):
        with mock.patch.object(tablegrid, "network_for", return_value=net) as loaded, mock.patch.object(reader, "time_up", return_value=False):
            return reader._second_look(doc, tables, PAGE), loaded.called

    def test_the_network_is_asked_for_only_when_a_table_needs_it(self):
        on = self.document(table_grid=True)
        self.assertEqual(self.look(on, [run_together()], network(3, 2)), (True, True))
        self.assertEqual(self.look(on, [run_together(closed=False)], network(3, 2)), (False, False))
        self.assertEqual(self.look(on, [], network(3, 2)), (False, False))
        self.assertEqual(self.look(self.document(), [run_together()], network(3, 2)), (False, False))
        self.assertEqual(self.look(on, [run_together()], None), (False, True))

    def test_the_option_leaves_the_page_an_ordinary_reading(self):
        """Any setting that ``_ordinary_reading`` does not know switches off the photo and number-sheet routes, the other turns
        and the line reader."""
        doc = SimpleNamespace(_ocr_settings={"lang": "heb"}, _hybrid=None, _handwriting=None, _table_proposer=None)
        self.assertTrue(reader._ordinary_reading(doc))
        doc._ocr_settings["table_grid"] = True
        self.assertTrue(reader._ordinary_reading(doc))

    def test_a_missing_network_is_said_once_and_the_command_given(self):
        doc = self.document(table_grid=True)
        with mock.patch.object(models, "locate", side_effect=models.ModelError("not here")):  # the tests run offline: nothing is fetched
            for _ in range(2):
                self.assertIsNone(tablegrid.network_for(doc))
        self.assertEqual(doc.flags, ["table_grid_unavailable"])
        self.assertFalse(doc.components)
        self.assertEqual(models.missing_readers(doc.flags), [{"name": "slanet_plus", "install": "heocr --download-model slanet_plus"}])

    def test_the_pin(self):
        model = models.TABLE_GRID
        self.assertIn(f"/resolve/{model.hf_revision}/", model.url)
        self.assertFalse(model.bundled)
        self.assertIs(models.other_files()["slanet_plus"], model)
        self.assertEqual(len(tablegrid.TOKENS), 50)


if __name__ == "__main__":
    unittest.main()
