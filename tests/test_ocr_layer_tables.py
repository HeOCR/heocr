"""Ruled tables on a page whose text layer is someone's OCR over a scan (an outside retest's inspection forms).

The rulings are in the image, so before only the PDF's vector paths were searched and the form came out as loose
lines. The page is the light-ruled form of ``test_faint_rulings`` with an invisible layer of its cells' text."""

import unittest
from unittest import mock

import heocr
from tests.synth.pdf import PdfPage, TextLine, make_pdf
from tests.test_faint_rulings import ROW, ROWS, TEXTS, TOP, XS, form
from tests.test_ocr_tables import px


def layered(image, *, rows=ROWS):
    lines = [TextLine(TEXTS[grey], XS[3 - c] - 12, 842 - (TOP + r * ROW + 30), size=10)
             for r, row in enumerate(rows) for c, grey in enumerate(row) if grey is not None]
    return make_pdf([PdfPage(lines=lines, invisible=True, rasters=[(0, 0, 595, 842, image)])])


class OcrLayerTablesTest(unittest.TestCase):
    @staticmethod
    def _header(dividers, *, inset=False):
        from tests.synth.faded_dividers import fade_header

        image = form()
        fade_header(image, XS, TOP, ROW, px, dividers, inset=inset)
        doc = heocr.extract(layered(image), ocr=False)
        (table,) = [b for b in doc.blocks if b.kind == "table"]
        return table.cells

    def test_pale_header_dividers_keep_answers_in_their_own_cells(self):
        cells = self._header((250, 250))
        expected = [[TEXTS[g] if g is not None else "" for g in row] for row in ROWS]
        self.assertEqual([[c.text for c in row] for row in cells], expected)

    def test_inset_row_rule_inside_a_span_is_recovered(self):
        cells = self._header((250, 250), inset=True)
        self.assertEqual(len(cells), len(ROWS))
        self.assertEqual([row[1].text for row in cells[:2]], [TEXTS[50], TEXTS[70]])

    def test_missing_header_divider_keeps_the_span(self):
        for dividers in ((255, 255), (250, 255)):
            with self.subTest(dividers=dividers):
                cells = self._header(dividers)
                self.assertEqual([len(row) for row in cells], [1] + [3] * (len(ROWS) - 1))
                self.assertEqual(cells[0][0].colspan, 3)

    def test_a_light_ruled_form_under_an_ocr_layer_is_a_table(self) -> None:
        doc = heocr.extract(layered(form()), ocr=False)
        page = doc.pages[0]
        self.assertIn("text_layer_is_ocr", page.flags)
        self.assertIn("ocr_layer_image_tables", page.flags)
        (table,) = [b for b in doc.blocks if b.kind == "table"]
        self.assertEqual(table.source, "text_layer")
        expected = [[TEXTS[g] if g is not None else "" for g in row] for row in ROWS]
        self.assertEqual([[c.text for c in row] for row in table.cells], expected)
        self.assertEqual(table.cells[4][1].text, "0")
        self.assertEqual(table.cells[3][1].text, "")
        self.assertIn("ruled_table", table.flags)
        for actual, wanted in zip(table.cells[0][0].bbox, [XS[2], TOP, XS[3], TOP + ROW], strict=True):
            self.assertAlmostEqual(actual, wanted, delta=1.5)  # the question cell's grid box, for joins and exports
        self.assertEqual(heocr.validate(doc.to_dict()), [])

    def test_a_blank_cell_a_cell_of_unread_ink_and_a_zero_are_three_things(self) -> None:
        # The layer has no text for row 3's answer (12), though the image has ink there: a mark its OCR missed.
        missed = [list(row) for row in ROWS]
        missed[2][1] = None
        doc = heocr.extract(layered(form(), rows=missed), ocr=False)
        (table,) = [b for b in doc.blocks if b.kind == "table"]
        self.assertEqual((table.cells[2][1].text, table.cells[2][1].flags), ("", ["layer_empty_with_ink"]))
        self.assertEqual((table.cells[3][1].text, table.cells[3][1].flags), ("", ["empty_no_ink"]))  # a blank answer
        self.assertEqual((table.cells[4][1].text, table.cells[4][1].flags), ("0", []))  # a printed 0 is a value
        self.assertEqual(table.cells[0][2].flags, ["empty_no_ink"])  # a blank comment
        self.assertIn("table_cell_ink_unread", table.flags)
        self.assertEqual(heocr.validate(doc.to_dict()), [])
        (entry,) = [u for u in doc.unread if u.reason == "table_cell_ink_unread"]  # the blank cells have none
        self.assertEqual((entry.scope, entry.page, entry.bbox), ("block", 0, table.cells[2][1].bbox))
        self.assertTrue(entry.detail.startswith("row 3, cell 2:"))

    def test_a_blank_answer_struck_out_with_a_pen_is_unread_ink(self) -> None:
        from PIL import ImageDraw

        image = form()
        y = TOP + 3.5 * ROW
        ImageDraw.Draw(image).line((px(XS[1] + 5), px(y + 1), px(XS[2] - 5), px(y - 1)), fill=60, width=4)
        doc = heocr.extract(layered(image), ocr=False)
        (table,) = [b for b in doc.blocks if b.kind == "table"]
        self.assertEqual((table.cells[3][1].text, table.cells[3][1].flags), ("", ["layer_empty_with_ink"]))
        self.assertEqual(len([u for u in doc.unread if u.reason == "table_cell_ink_unread"]), 1)

    def test_an_omitted_zero_is_unread_ink_with_its_cell_box(self) -> None:
        missed = [list(row) for row in ROWS]
        missed[4][1] = None
        doc = heocr.extract(layered(form(), rows=missed), ocr=False)
        (table,) = [b for b in doc.blocks if b.kind == "table"]
        answer = table.cells[4][1]
        self.assertEqual((answer.text, answer.flags), ("", ["layer_empty_with_ink"]))
        for actual, wanted in zip(answer.bbox, [XS[1], TOP + 4 * ROW, XS[2], TOP + 5 * ROW], strict=True):
            self.assertAlmostEqual(actual, wanted, delta=1.5)

    def _covered(self, box, *, layer_text=False, grey=0):
        """The form with a dark box over row 3's answer (12), ``box`` = insets of the cell in points: left, top, right, bottom."""
        from PIL import ImageDraw

        image, rows = form(), [list(row) for row in ROWS]
        if not layer_text:
            rows[2][1] = None
        y = TOP + 2 * ROW
        ImageDraw.Draw(image).rectangle([px(XS[1] + box[0]), px(y + box[1]), px(XS[2] - box[2]), px(y + ROW - box[3])], fill=grey)
        doc = heocr.extract(layered(image, rows=rows), ocr=False)
        self.assertEqual(heocr.validate(doc.to_dict()), [])
        (table,) = [b for b in doc.blocks if b.kind == "table"]
        return doc, table, table.cells[2][1]

    def test_a_blacked_out_answer_is_neither_blank_nor_unread(self) -> None:
        doc, table, cell = self._covered((8, 8, 8, 8))
        self.assertEqual((cell.text, cell.flags), ("", ["redaction_box"]))
        self.assertIn("table_cell_redacted", table.flags)
        self.assertNotIn("table_cell_ink_unread", table.flags)
        self.assertEqual([u for u in doc.unread if u.reason == "table_cell_ink_unread"], [])
        self.assertEqual(table.cells[3][1].flags, ["empty_no_ink"])
        self.assertEqual(doc.markdown.count("[redacted]"), 1)
        word = [b for b in heocr.extract(doc.to_docx()).blocks if b.kind == "table"][0]
        self.assertEqual(word.cells[2][1].text, "[redacted]")
        for view in (doc.text, doc.tables_csv()[0]):  # they hold only what is printed
            self.assertNotIn("redacted", view)

    def test_a_box_over_part_of_a_cell_leaves_the_rest_unread(self) -> None:
        # The print is at the cell's right side; the box covers the left half only.
        _, table, cell = self._covered((8, 8, 52, 8))
        self.assertEqual((cell.text, cell.flags), ("", ["layer_empty_with_ink", "redaction_box"]))
        self.assertIn("table_cell_ink_unread", table.flags)

    def test_text_beside_a_box_is_kept(self) -> None:
        doc, _, cell = self._covered((8, 8, 52, 8), layer_text=True)
        self.assertEqual((cell.text, cell.flags), ("12", ["redaction_box"]))
        self.assertNotIn("[redacted]", doc.markdown)

    def test_a_cell_dark_from_edge_to_edge_and_a_grey_box_are_not_redactions(self) -> None:
        for box, grey in (((1, 1, 1, 1), 0), ((8, 8, 8, 8), 150)):
            _, table, cell = self._covered(box, grey=grey)
            self.assertNotIn("redaction_box", cell.flags)
            self.assertNotIn("table_cell_redacted", table.flags)

    def test_vector_tables_do_not_carry_the_ink_flags(self) -> None:
        from tests.test_table_continuations import fragment

        doc = heocr.extract(make_pdf([fragment(400, [("2", "", "סגול"), ("", "צל", "ירוק")])]), ocr=False)
        (table,) = [b for b in doc.blocks if b.kind == "table"]
        self.assertEqual(table.cells[1][1].text, "")
        self.assertTrue(all(not c.flags for row in table.cells for c in row))

    def test_a_dark_ruled_form_under_an_ocr_layer_is_a_table_too(self) -> None:
        doc = heocr.extract(layered(form(ruling=0)), ocr=False)
        self.assertEqual(len([b for b in doc.blocks if b.kind == "table"]), 1)

    def test_an_ocr_layer_over_a_scan_without_rulings_has_no_table(self) -> None:
        from PIL import Image

        doc = heocr.extract(layered(Image.new("L", form().size, 255)), ocr=False)
        self.assertEqual([b for b in doc.blocks if "ruled_table" in b.flags], [])  # aligned text may still be an unruled table
        self.assertNotIn("ocr_layer_image_tables", doc.pages[0].flags)


# A question / answer / comment form scanned under someone's OCR layer that put part of a line some points off its print:
# the question and the answer's first word sit 25 pt right of their ink, the answer's other words where they are printed.
SHIFT = 25
SIZE = 10  # the synthetic font: every letter half an em wide, a space a quarter
FORM_XS = [40, 220, 320, 555]  # comment | answer | question
FORM_TOP, FORM_ROW = 300, 30
FORM = [("קיים לוח תורנויות", "כן", "תקין"),
        ("מספר הפריטים שנבדקו", "לא נבדק השנה", ""),
        ("נמצאה רשימה חתומה", "לא", "חסרה חתימה")]


def _words(text, right):
    """Each word of a right-to-left line set from ``right``, with its left and right edges."""
    words, x = [], right
    for word in text.split(" "):
        words.append((word, x - SIZE / 2 * len(word), x))
        x -= SIZE / 2 * len(word) + SIZE / 4
    return words


def misplaced_layer_form(*, shifted: bool = True) -> bytes:
    from PIL import Image, ImageDraw

    image = Image.new("L", (px(595), px(842)), 255)
    draw = ImageDraw.Draw(image)
    bottom = FORM_TOP + FORM_ROW * len(FORM)
    for j in range(len(FORM) + 1):
        draw.line([px(FORM_XS[0]), px(FORM_TOP + j * FORM_ROW), px(FORM_XS[-1]), px(FORM_TOP + j * FORM_ROW)], fill=0, width=2)
    for x in FORM_XS:
        draw.line([px(x), px(FORM_TOP), px(x), px(bottom)], fill=0, width=2)
    lines = []
    for r, row in enumerate(FORM):
        baseline = FORM_TOP + r * FORM_ROW + 20
        for c, text in enumerate(row):  # c = 0 is the rightmost column
            if not text:
                continue
            right = FORM_XS[3 - c] - 12
            for word, x0, x1 in _words(text, right):
                draw.rectangle([px(x0 + 0.5), px(baseline - 7), px(x1 - 0.5), px(baseline)], fill=30)  # the word's print
            off = SHIFT if shifted and r == 1 else 0
            if r == 1 and c == 1:
                first, rest = text.split(" ", 1)
                lines.append(TextLine(first, right + off, 842 - baseline, size=SIZE))
                lines.append(TextLine(rest, right - SIZE / 2 * len(first) - SIZE / 4, 842 - baseline, size=SIZE))
            else:
                lines.append(TextLine(text, right + (off if c == 0 else 0), 842 - baseline, size=SIZE))
    return make_pdf([PdfPage(lines=lines, invisible=True, rasters=[(0, 0, 595, 842, image)])])


class MisplacedLayerWordsTest(unittest.TestCase):
    """The layer's words go to the cells whose print they stand for: a short answer stays whole, a comment in its column."""

    def test_an_answers_first_word_misplaced_into_the_question_stays_in_the_answer(self) -> None:
        doc = heocr.extract(misplaced_layer_form(), ocr=False)
        (table,) = [b for b in doc.blocks if b.kind == "table"]
        cells = [[c.text for c in row] for row in table.cells]
        self.assertEqual(cells[1], ["מספר הפריטים שנבדקו", "לא נבדק השנה", ""])
        self.assertNotIn("לא", cells[1][0])
        self.assertEqual(cells[0], ["קיים לוח תורנויות", "כן", "תקין"])  # the comment keeps its own column
        self.assertEqual(cells[2], ["נמצאה רשימה חתומה", "לא", "חסרה חתימה"])
        self.assertIn("table_layer_words_placed_by_image", table.flags)
        self.assertEqual([b.text for b in doc.blocks if b.kind != "table"], [])  # no word left beside the grid
        self.assertNotIn("coverage_mismatch", doc.pages[0].flags)
        self.assertEqual(heocr.validate(doc.to_dict()), [])

    def test_a_layer_over_its_own_print_is_read_as_before(self) -> None:
        doc = heocr.extract(misplaced_layer_form(shifted=False), ocr=False)
        (table,) = [b for b in doc.blocks if b.kind == "table"]
        self.assertEqual([[c.text for c in row] for row in table.cells], [list(row) for row in FORM])
        self.assertNotIn("table_layer_words_placed_by_image", table.flags)

    def test_the_light_ruled_form_moves_no_word(self) -> None:
        # Its ink patches are narrower than the layer's long questions: words over paper beside their own cell's text stay.
        doc = heocr.extract(layered(form()), ocr=False)
        (table,) = [b for b in doc.blocks if b.kind == "table"]
        self.assertNotIn("table_layer_words_placed_by_image", table.flags)


# A form whose layer runs two words of an answer together (no space in its text, the boxes touching) where the print has
# a space. The print is drawn letter by letter, a thin blank between letters and a wider one between words.
SPACE = 3.0  # the print's word space: a little wider than the layer font's (a quarter em)
GLUED = [("נמסר טופס חתום", "לא הוצג במקום", "תקין"),  # the layer: "לא הוצגבמקום"
         ("נמצא אישור בתוקף", "כן", ""),
         ("הוכנה רשימת ציוד", "טרם הושלמה בדיקה", "")]  # the layer: "טרםהושלמה בדיקה"


def glued_layer_form(*, glue: bool = True) -> bytes:
    from PIL import Image, ImageDraw

    image = Image.new("L", (px(595), px(842)), 255)
    draw = ImageDraw.Draw(image)
    bottom = FORM_TOP + FORM_ROW * len(GLUED)
    for j in range(len(GLUED) + 1):
        draw.line([px(FORM_XS[0]), px(FORM_TOP + j * FORM_ROW), px(FORM_XS[-1]), px(FORM_TOP + j * FORM_ROW)], fill=0, width=2)
    for x in FORM_XS:
        draw.line([px(x), px(FORM_TOP), px(x), px(bottom)], fill=0, width=2)
    lines = []
    for r, row in enumerate(GLUED):
        baseline = FORM_TOP + r * FORM_ROW + 20
        for c, text in enumerate(row):
            if not text:
                continue
            x = FORM_XS[3 - c] - 12
            for word in text.split(" "):
                for _ in word:  # each letter half an em wide, as the layer's
                    draw.rectangle([px(x - SIZE / 2 + 0.3), px(baseline - 7), px(x - 0.3), px(baseline)], fill=30)
                    x -= SIZE / 2
                x -= SPACE
            layer = text
            if glue and c == 1 and r == 0:
                layer = "לא הוצגבמקום"
            elif glue and c == 1 and r == 2:
                layer = "טרםהושלמה בדיקה"
            lines.append(TextLine(layer, FORM_XS[3 - c] - 12, 842 - baseline, size=SIZE))
    return make_pdf([PdfPage(lines=lines, invisible=True, rasters=[(0, 0, 595, 842, image)])])


class GluedLayerWordsTest(unittest.TestCase):
    """A space the print shows between two words the layer ran together is put back; the layer's other text stays."""

    def test_a_space_the_print_has_and_the_layer_lacks_is_put_back(self) -> None:
        doc = heocr.extract(glued_layer_form(), ocr=False)
        (table,) = [b for b in doc.blocks if b.kind == "table"]
        self.assertEqual([[c.text for c in row] for row in table.cells], [list(row) for row in GLUED])
        self.assertIn("table_layer_words_placed_by_image", table.flags)
        self.assertEqual(heocr.validate(doc.to_dict()), [])

    def test_a_layer_with_its_spaces_is_read_as_before(self) -> None:
        doc = heocr.extract(glued_layer_form(glue=False), ocr=False)
        (table,) = [b for b in doc.blocks if b.kind == "table"]
        self.assertEqual([[c.text for c in row] for row in table.cells], [list(row) for row in GLUED])
        self.assertNotIn("table_layer_words_placed_by_image", table.flags)

    def test_a_word_printed_whole_is_not_parted(self) -> None:
        # The misplaced-layer form's print has one block per word: no blank inside a word, nothing to part.
        doc = heocr.extract(misplaced_layer_form(shifted=False), ocr=False)
        (table,) = [b for b in doc.blocks if b.kind == "table"]
        self.assertEqual([[c.text for c in row] for row in table.cells], [list(row) for row in FORM])

    def test_a_layer_too_far_off_its_print_is_left_as_it_is(self) -> None:
        from heocr.pdf import ocrlayertables

        with mock.patch.object(ocrlayertables, "SPLIT_REACH", 0.0):  # no blank of the print near enough to the layer's
            doc = heocr.extract(glued_layer_form(), ocr=False)
        (table,) = [b for b in doc.blocks if b.kind == "table"]
        self.assertEqual(table.cells[0][1].text, "לא הוצגבמקום")
        self.assertEqual(table.cells[2][1].text, "טרםהושלמה בדיקה")


# A page of two forms with the same columns: the first in dark rulings, the second in light ones whose column lines stop a
# few points under its top ruling, and whose row lines stop as far short of its sides (a light form's rounded frame).
SECOND_TOP = 420
SECOND = [("קיים נוהל עדכני", "כן", "תקין"),
          ("נמסר דיווח חודשי", "לא הוצג", ""),
          ("תאר את הליקויים", "אין", "")]


def two_forms(*, short: float = 4.0) -> bytes:
    from PIL import Image, ImageDraw

    image = Image.new("L", (px(595), px(842)), 255)
    draw = ImageDraw.Draw(image)
    lines = []

    def text(rows, top):
        for r, row in enumerate(rows):
            baseline = top + r * FORM_ROW + 20
            for c, words in enumerate(row):
                if words:
                    for _, x0, x1 in _words(words, FORM_XS[3 - c] - 12):
                        draw.rectangle([px(x0 + 0.5), px(baseline - 7), px(x1 - 0.5), px(baseline)], fill=30)
                    lines.append(TextLine(words, FORM_XS[3 - c] - 12, 842 - baseline, size=SIZE))

    bottom = FORM_TOP + FORM_ROW * len(FORM)
    for j in range(len(FORM) + 1):
        draw.line([px(FORM_XS[0]), px(FORM_TOP + j * FORM_ROW), px(FORM_XS[-1]), px(FORM_TOP + j * FORM_ROW)], fill=0, width=2)
    for x in FORM_XS:
        draw.line([px(x), px(FORM_TOP), px(x), px(bottom)], fill=0, width=2)
    text(FORM, FORM_TOP)
    bottom = SECOND_TOP + FORM_ROW * len(SECOND)
    draw.line([px(FORM_XS[0]), px(SECOND_TOP), px(FORM_XS[-1]), px(SECOND_TOP)], fill=215, width=2)
    for j in range(1, len(SECOND) + 1):
        y = px(SECOND_TOP + j * FORM_ROW)
        draw.line([px(FORM_XS[0] + 5), y, px(FORM_XS[-1] - 5), y], fill=240, width=2)
    for x in FORM_XS:
        draw.line([px(x), px(SECOND_TOP + (short if x not in (FORM_XS[0], FORM_XS[-1]) else 0)), px(x), px(bottom)],
                  fill=215 if x in (FORM_XS[0], FORM_XS[-1]) else 240, width=2)
    text(SECOND, SECOND_TOP)
    return make_pdf([PdfPage(lines=lines, invisible=True, rasters=[(0, 0, 595, 842, image)])])


class LightSiblingFormTest(unittest.TestCase):
    """A light form under a dark one, with the dark one's columns, is a table though its column lines stop short."""

    def test_column_lines_a_few_points_short_of_the_top_ruling_still_close_the_grid(self) -> None:
        doc = heocr.extract(two_forms(), ocr=False)
        first, second = [b for b in doc.blocks if b.kind == "table"]
        self.assertEqual([[c.text for c in row] for row in first.cells], [list(row) for row in FORM])
        self.assertEqual([[c.text for c in row] for row in second.cells], [list(row) for row in SECOND])
        self.assertIn("table_faint_sibling", second.flags)
        self.assertEqual([b.text for b in doc.blocks if b.kind != "table"], [])
        self.assertEqual(heocr.validate(doc.to_dict()), [])

    def test_without_the_reach_the_light_form_has_no_grid(self) -> None:
        from heocr.pdf import ocrlayertables

        with mock.patch.object(ocrlayertables, "_reach_rules", lambda vertical, horizontal, columns: vertical):
            doc = heocr.extract(two_forms(), ocr=False)
        self.assertEqual([b.flags for b in doc.blocks if "ruled_table" in b.flags], [["ruled_table"]])

    def test_column_lines_that_stop_far_short_are_not_run_on(self) -> None:
        doc = heocr.extract(two_forms(short=10.0), ocr=False)  # more than two rulings' least gap: no line of that grid
        self.assertEqual([b.flags for b in doc.blocks if "ruled_table" in b.flags], [["ruled_table"]])


if __name__ == "__main__":
    unittest.main()
