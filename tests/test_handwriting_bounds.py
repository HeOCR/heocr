"""Line boundaries on drawn pages. All strokes and guides are invented."""

import unittest

from PIL import ImageDraw

from heocr.handwriting_notebook import notebook_lines
from heocr.handwriting_page import HandwritingPageConfig, load_segmenter
from tests.synth.notebook import notebook
from tests.test_handwriting_ruled import worksheet


def faint_row(image, y, left, right, shade=210):
    draw = ImageDraw.Draw(image)
    for x in range(left, right, 20):
        draw.line([(x, y - 7), (x + 5, y - 31), (x + 13, y - 10)], fill=shade, width=3)


class NotebookBoundsTest(unittest.TestCase):
    def test_faint_row_between_dark_rows(self):
        image = notebook(skip=(7, 12)).convert("L")
        y = 80 + 7 * 66
        faint_row(image, y, 125, 700)
        # A few dark pixels survive, too few to support a row by themselves.
        ImageDraw.Draw(image).rectangle((380, y - 23, 383, y - 18), fill=50)
        stats = {}
        lines = notebook_lines(image, stats)
        self.assertEqual(stats["recovered"], 1)
        self.assertEqual(len(lines), 19)
        left, top, right, end = lines[6].bbox
        self.assertLess(left, 130)
        self.assertGreater(right, 690)
        self.assertLess(top, y - 26)
        self.assertLess(end, y + 10)

    def test_faint_end_of_a_dark_word(self):
        image = notebook(skip=(7,)).convert("L")
        y = 80 + 7 * 66
        faint_row(image, y, 200, 780)
        faint_row(image, y, 780, 900, 35)
        self.assertLess(notebook_lines(image)[6].bbox[0], 215)

    def test_do_not_extend_a_run_with_unconfirmed_ink(self):
        page = notebook(skip=(1, 7, 8, 20)).convert("L")
        for i in (1, 7, 8, 20):
            y = 80 + i * 66
            faint_row(page, y, 125, 700)
            ImageDraw.Draw(page).rectangle((380, y - 23, 383, y - 18), fill=50)
        self.assertEqual(len(notebook_lines(page)), 16)

    def test_faint_echo_alone_does_not_qualify_paper(self):
        page = notebook(blank=True).convert("L")
        for i in range(1, 21):
            faint_row(page, 80 + 66 * i, 160, 880)
        self.assertEqual(notebook_lines(page), [])
        page = notebook(skip=(7,)).convert("L")
        faint_row(page, 80 + 7 * 66, 125, 700)
        self.assertEqual(len(notebook_lines(page)), 19)

    def test_thin_faint_line_and_specks_stay_out(self):
        page = notebook(skip=(6, 12)).convert("L")
        draw = ImageDraw.Draw(page)
        draw.line((200, 455, 600, 455), fill=207, width=2)
        for i in range(15):
            draw.point((220 + i * 35, 845 + i), fill=205)
        self.assertEqual(len(notebook_lines(page)), 18)

    def test_bottom_of_dark_paper_is_not_an_extra_row(self):
        paper = notebook().convert("L").point(lambda v: round(v * .7))
        self.assertEqual(len(notebook_lines(paper.crop((0, 0, 1100, 1418)))), 20)


class ResponseBoundsTest(unittest.TestCase):
    @staticmethod
    def edge(sheet, mode="force"):
        reader = load_segmenter(HandwritingPageConfig("ruled", mode=mode))
        lines = reader.segment(sheet)
        assert len(lines) == 11
        return lines[0].bbox[2]

    def test_follow_response_ink_to_the_gutter_only_in_declared_mode(self):
        image = worksheet(compact=True, rows=11, slope=0)
        old = self.edge(image)
        draw = ImageDraw.Draw(image)
        for i in range(11):
            y = 120 + i * 37 + round(i * .002 * 585)
            draw.line([(608, y - 11), (617, y - 19), (638, y - 10)], fill=43, width=3)
            draw.rectangle((694, y - 20, 780, y - 8), fill=10)
        self.assertEqual(self.edge(image, "competing"), old)
        self.assertGreater(self.edge(image), 638)
        self.assertLess(self.edge(image), 694)

    def test_no_extension_into_a_neighbour_or_for_one_mark(self):
        image = worksheet(compact=True, rows=11, slope=0)
        old = self.edge(image)
        draw = ImageDraw.Draw(image)
        draw.rectangle((611, 103, 628, 110), fill=32)
        self.assertEqual(self.edge(image), old)
        for i in range(11):
            y = 120 + i * 37 + round(i * .002 * 585)
            draw.rectangle((608, y - 22, 775, y - 9), fill=32)
        self.assertEqual(self.edge(image), old)
