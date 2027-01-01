"""A settled number grid from an invented scan. No outside reader or weights."""

from io import BytesIO
import unittest
from xml.etree import ElementTree as ET
from zipfile import ZipFile

from PIL import Image, ImageDraw

from heocr.contract import Block, Cell, Document, Page
from heocr.handwriting_page import print_weak
from heocr.pdf.numeric_margins import release
from tests.test_numeric_stacks import grid, years


TITLE = "לוח 4 - הוצאות הגן"
LABELS = ["שנה", "פרחים", "זרעים", "שתילים"]
PAGE = "עמוד 2 מתוך 8"


def sheet(title=TITLE, foot=PAGE):
    rows = [title, LABELS, *years(2030), ["10", "20", "30", "סך הכל"], foot]
    table = grid(*rows, rtl=True)
    # Place the folio below the body, with a clear margin.
    piece = table.rows[-1][2][0]
    for box in [piece.line.bbox, *(w.bbox for w in piece.words)]:
        box[0] += 65
        box[2] += 65
        box[1] += 55
        box[3] += 55
    table.cell_boxes[-1] = [[x, y + 55, r, b + 55] for x, y, r, b in table.cell_boxes[-1]]
    cells = [[Cell(cell[0].text if cell else "", bbox=box) for cell, box in zip(row, places)]
             for row, places in zip(table.rows, table.cell_boxes)]
    block = Block(kind="table", cells=cells, source="ocr", direction="rtl", page=0, flags=["ocr_numeric_grid"],
                  ocr={"status": "unverified"}, checks={"number_readings": [{"row": 3, "column": 2}]})
    return block, table, Image.new("L", (640, 360), 255)


class NumericMarginsTest(unittest.TestCase):
    def test_caption_and_folio_leave_every_body_cell_in_place(self):
        block, table, ink = sheet()
        original = block.cells[1:-1]
        before, result, after = release(block, table, ink, 1)
        self.assertEqual([before.text, after.text], [TITLE, PAGE])
        self.assertIs(block, result)
        page = Page(0, 640, 360, "T4", "ocr")
        self.assertEqual(print_weak(page, [block]), print_weak(page, [before, result, after]))
        self.assertEqual(result.cells, original)
        self.assertEqual(result.checks["number_readings"], [{"row": 2, "column": 2}])
        self.assertLess(before.bbox[3], result.bbox[1])
        self.assertLess(result.bbox[3], after.bbox[1])
        doc = Document("0" * 64, 0, "pdf", "invented", blocks=[before, result, after])
        for text in (doc.text, doc.markdown):
            self.assertLess(text.index(TITLE), text.index("שתילים"))
            self.assertLess(text.index("סך הכל"), text.index(PAGE))
            self.assertEqual(text.count(PAGE), 1)
        with ZipFile(BytesIO(doc.to_docx())) as z:
            body = ET.fromstring(z.read("word/document.xml")).find("{*}body")
            paragraphs = ["".join(t.text or "" for t in node.findall(".//{*}t")) for node in body]
            self.assertEqual(paragraphs[0], TITLE)
            self.assertIn(PAGE, paragraphs)
            self.assertEqual(len(body.findall("{*}tbl/{*}tr")), len(original))

    def test_inside_or_doubtful_rows_stay_cells(self):
        for title in ("אלפי שקלים", "2030", "לוח 4 - עלות 125", "(1) מחיר למשתתף", "סך הכל"):
            block, table, ink = sheet(title, "עמוד 5 מתוך 3")
            self.assertEqual(release(block, table, ink, 1), [block])
        for variant in ("rule", "span", "warning", "mixed", "number"):
            block, table, ink = sheet(foot="סה״כ 80")
            if variant == "rule":
                ImageDraw.Draw(ink).line((10, 48, 620, 48), fill=0)
            elif variant == "span":
                block.cells[0][2].colspan = 2
            elif variant == "warning":
                block.cells[0][2].flags.append("ocr_figure_unconfirmed")
            elif variant == "mixed":
                table.rows[0][0] = table.rows[1][0]
            else:
                block.checks["number_readings"][0]["row"] = 0
            self.assertEqual(release(block, table, ink, 1), [block], variant)

    def test_issue_and_counter_each_keep_their_neighbour(self):
        issue = "אגודת גנני העיר וגני הקהילה - רבעון 2, שנת 2030"
        form = "טופס 8 - חלוקת זרעים"
        audit = "מספר ביקורת:"
        table = grid(issue, form, LABELS, *years(2030), PAGE, audit, rtl=True)
        for i, dy in ((0, -10), (7, 300), (8, 300)):
            piece = table.rows[i][2][0]
            dx = 65 if i else 0
            for box in [piece.line.bbox, *(w.bbox for w in piece.words)]:
                box[0] += dx
                box[2] += dx
                box[1] += dy
                box[3] += dy
            table.cell_boxes[i] = [[x, y + dy, r, b + dy] for x, y, r, b in table.cell_boxes[i]]
        cells = [[Cell(cell[0].text if cell else "", bbox=box) for cell, box in zip(row, places)]
                 for row, places in zip(table.rows, table.cell_boxes)]
        block = Block(kind="table", cells=cells, direction="rtl", ocr={"status": "unverified"})
        ink = Image.new("L", (640, 650), 255)
        parts = release(block, table, ink, 1)
        self.assertEqual(parts[2], block)
        self.assertEqual(block.cells, cells[2:7])
        self.assertEqual([p.text for p in parts if p is not block], [issue, form, PAGE, audit])

    def test_no_column_labels_or_counter_in_the_body(self):
        block, table, ink = sheet()
        for cell in block.cells[1]:
            cell.text = "2030"
        self.assertEqual(release(block, table, Image.new("L", (640, 700), 255), 1), [block])
