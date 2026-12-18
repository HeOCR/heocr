"""Invented raster form with a native text layer and a table crossing the page edge."""

from contextlib import closing
import csv
import io
import unittest

from PIL import Image, ImageChops, ImageDraw
import pypdfium2

import heocr
from tests.synth.pdf import PdfPage, TextLine, make_pdf

W, H = 595, 842
XS = (46, 220, 330, 548)
LABEL = "בדיקת תאורה"
FIRST = "הפנס מחובר"
NEXT = "המנורה דולקת"
HEADING = "הערות על החלון"
FREE = "הווילון ייבדק מחר בבוקר"


def form_page(second=False, edge_rule=True, *, split_question=False):
    image = Image.new("L", (2 * W, 2 * H), 255)
    draw = ImageDraw.Draw(image)

    def line(y, shade):
        draw.line((2*XS[0], 2*y, 2*XS[-1], 2*y), fill=shade, width=3)

    def text(value, x, y, size=11):
        return TextLine(value, x, H-y, size=size)

    grid = [289, 320, 351] if second else [600, 631, 662]
    for y in grid:
        line(y, 28)
    for x in XS:
        draw.line((2*x, 2*grid[0], 2*x, 2*grid[-1]), fill=28, width=3)
    lines = [part for i, y in enumerate(grid[:-1], 1) for part in (
        text(f"בדיקה מספר {i}", 538, y + 20), text("בוצע", 310, y + 20),
    )]
    if split_question:
        if second:
            for y in (124, 155, 186):
                line(y, 28)
            for x in XS:
                draw.line((2*x, 2*93, 2*x, 2*186), fill=28, width=3)
            lines += [text("בכניסה לאולם", 538, 115), text("האם החלון סגור", 538, 145),
                      text("כן", 310, 145), text("כמה מדפים נותרו", 538, 176), text("חמישה", 310, 176)]
        else:
            line(725, 239)
            for x in XS:
                draw.line((2*x, 2*725, 2*x, 2*753), fill=239, width=3)
            lines += [text("האם הוחלפה המנורה", 538, 743), text("כן", 310, 743)]
    elif second:
        if edge_rule:
            line(124, 239)
        lines += [text(NEXT, 538, 115), text("בוצע", 310, 115),
                  text(HEADING, 548, 169, 14), text(FREE, 538, 203, 14),
                  text("הערה נוספת", 548, 258, 14),
                  text("סעיף אחר", 538, 405), text("בוצע", 310, 405)]
    else:
        line(725, 239)
        if edge_rule:
            line(750, 239)
        lines += [text(LABEL, 548, 712, 14), text(FIRST, 538, 743), text("אושר", 310, 743)]
    page = PdfPage(lines=lines)
    with pypdfium2.PdfDocument(make_pdf([page])) as source, closing(source[0]) as visible:
        with closing(visible.render(scale=2, grayscale=True)) as bitmap:
            page.rasters = [(0, 0, W, H, ImageChops.darker(image, bitmap.to_pil()))]
    page.invisible = True
    return page


class TablePageEdgeTest(unittest.TestCase):
    def test_short_open_row_and_question_ending_form_one_logical_record(self):
        data = make_pdf([form_page(second=second, split_question=True) for second in (False, True)])
        doc = heocr.extract(data, ocr=False, join_tables=True)
        rows = [row for table in doc.tables_csv() for row in csv.reader(io.StringIO(table))]
        self.assertIn(["האם הוחלפה המנורה\nבכניסה לאולם", "כן", ""], rows)
        self.assertIn(["האם החלון סגור", "כן", ""], rows)
        self.assertEqual(heocr.validate(doc.to_dict()), [])

    def test_page_edge_rows_are_joinable_and_new_section_is_free_text(self):
        data = make_pdf([form_page(), form_page(second=True)])
        doc = heocr.extract(data, ocr=False, join_tables=True)
        fragments = [b for b in doc.blocks if "table_page_edge_fragment" in b.flags]
        self.assertEqual([b.page for b in fragments], [0, 1])
        self.assertEqual([[(r[0].text, r[1].text) for r in b.cells] for b in fragments],
                         [[(FIRST, "אושר")], [(NEXT, "בוצע")]])
        self.assertEqual([b.checks["table_continuation"]["part"] for b in fragments], [0, 1])
        self.assertEqual(fragments[0].checks["table_continuation"]["group"], fragments[1].checks["table_continuation"]["group"])
        body = "\n".join(b.text for b in doc.blocks if b.kind != "table")
        self.assertIn(HEADING, body)
        self.assertIn(FREE, body)
        self.assertEqual(heocr.validate(doc.to_dict()), [])
        ordinary = heocr.extract(data, ocr=False)
        self.assertEqual(sum("table_page_edge_fragment" in b.flags for b in ordinary.blocks), 2)
        self.assertFalse(any((b.checks or {}).get("table_continuation") for b in ordinary.blocks))

    def test_a_single_unmatched_border_cannot_create_the_bottom_fragment(self):
        data = make_pdf([form_page(edge_rule=False), form_page(second=True)])
        doc = heocr.extract(data, ocr=False, join_tables=True)
        self.assertFalse(any("table_page_edge_fragment" in b.flags for b in doc.blocks))
