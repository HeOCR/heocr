"""Invented PDF form rows with independently drawn questions and answers."""

from contextlib import closing
import unittest

from PIL import Image, ImageDraw
import pypdfium2

import heocr
from tests.synth.pdf import PdfPage, TextLine, make_pdf
from tests.test_pdf_proposed import Stub, read

HEIGHT = 842
XS = [56, 220, 330, 550]
TOP = [198, 229, 315]
LOWER = [402, 432, 462]
SHORT = "האם הפנס תקין"
QUESTION = ["האם המשקפת הוחזרה לארון", "לאחר סיום התצפית בחצר",
            "כשהעדשות מכוסות היטב", "והרצועה מונחת לצידה"]
EXPECTED = [[SHORT, "בוצע"], ["\n".join(QUESTION), "אושר"]]


def line(text, right, y):
    return TextLine(text, right, HEIGHT - y)


def questions():
    lines = [line(SHORT, 538, 218), line("בוצע", 304, 218), line("אושר", 304, 268)]
    lines += [line(text, 538, 250 + i * 17) for i, text in enumerate(QUESTION)]
    return lines


def scanned_form():
    image = Image.new("L", (1190, 2 * HEIGHT), 255)
    draw = ImageDraw.Draw(image)
    for ys, level in ((TOP, 242), (LOWER, 30)):
        for x in XS:
            draw.line((2*x, 2*ys[0], 2*x, 2*ys[-1]), fill=level, width=3)
        for y in ys:
            draw.line((2*XS[0], 2*y, 2*XS[-1], 2*y), fill=level, width=3)
    lines = questions()
    for i, y in enumerate(LOWER[:-1]):
        lines += [line(f"מדידה נוספת {i}", 538, y + 19), line("בוצע", 304, y + 19)]
    page = PdfPage(lines=lines, rasters=[(0, 0, 595, HEIGHT, image)])
    with pypdfium2.PdfDocument(make_pdf([page])) as source, closing(source[0]) as visible:
        with closing(visible.render(scale=2, grayscale=True)) as bitmap:
            page.rasters = [(0, 0, 595, HEIGHT, bitmap.to_pil().copy())]
    page.invisible = True
    return page


class WrappedQuestionPdfTest(unittest.TestCase):
    def test_text_layer_recovers_faint_table_next_to_dark_grid(self):
        doc = heocr.extract(make_pdf([scanned_form()]), ocr=False)
        tables = [b for b in doc.blocks if b.kind == "table"]
        self.assertEqual(len(tables), 2)
        self.assertEqual([[c.text for c in row[:2]] for row in tables[0].cells], EXPECTED)

    def test_proposal_keeps_lines_above_answer_in_the_question(self):
        proposal = {"bbox": [XS[0], TOP[0], XS[-1], TOP[-1]], "rows": 2, "cols": 2,
                    "cells": [{"row": r, "col": c, "box": [x0, TOP[r], x1, TOP[r+1]]}
                              for r in range(2) for c, (x0, x1) in enumerate(zip((56, 330), (330, 550)))]}
        doc = read(PdfPage(lines=questions()), Stub([proposal]))
        (table,) = [b for b in doc.blocks if b.kind == "table"]
        self.assertEqual([[c.text for c in row] for row in table.cells], EXPECTED)
