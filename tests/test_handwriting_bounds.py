"""Line boundaries on drawn pages. All strokes and guides are invented."""

import unittest


from heocr.handwriting_notebook import notebook_lines
from tests.synth.notebook import notebook


class NotebookBoundsTest(unittest.TestCase):
    def test_bottom_of_dark_paper_is_not_an_extra_row(self):
        paper = notebook().convert("L").point(lambda v: round(v * .7))
        self.assertEqual(len(notebook_lines(paper.crop((0, 0, 1100, 1418)))), 20)
