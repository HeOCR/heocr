"""PDF text layers: a paragraph that starts with a first-line indent and no wider gap is a block of its own.

Lines are built from invented five-letter words. Every letter is half an em wide and a space a quarter, so lines with
the same counts are as wide as each other: a full line reaches both edges of its column, and an indented first line
is shorter by its indent and still reaches the far edge."""

import unittest

import heocr
from tests.synth.pdf import PdfPage, TextLine, make_pdf

WORDS = ["גלבנר", "שמדות", "פרקים", "חוטבן", "עליזת", "מנורק", "דבשים", "כתלון", "סופגר", "ירוקן", "בצלות", "תמרון"]
SIZE, PITCH = 12.0, 18.0
RIGHT = 545.0
LETTER, SPACE = SIZE / 2, SIZE / 4
FULL = 7 * 5 * LETTER + 6 * SPACE  # seven words
INDENT = FULL - (6 * 5 * LETTER + 5 * SPACE)  # a first line of six words reaches the same far edge


def words(n: int, start: int) -> str:
    return " ".join(WORDS[(start + k) % len(WORDS)] for k in range(n))


def para(top: float, start: int, *, right: float = RIGHT, indent: bool = True, end: str = "."):
    """A paragraph of four lines: an indented first line, two full lines and a short last one."""
    lines = [TextLine(words(6, start), right - INDENT, top) if indent else TextLine(words(7, start), right, top)]
    lines += [TextLine(words(7, start + 3 + k), right, top - PITCH * (k + 1)) for k in range(2)]
    lines.append(TextLine(words(3, start + 5) + end, right, top - 3 * PITCH))
    return lines


def blocks(*lines):
    doc = heocr.extract(make_pdf([PdfPage(lines=list(lines))]), ocr=False)
    return [b for b in doc.blocks if b.kind == "text"]


class IndentParagraphsTest(unittest.TestCase):
    def test_an_indent_with_no_gap_starts_a_block(self):
        found = blocks(*para(780, 0), *para(780 - 4 * PITCH, 4), *para(780 - 8 * PITCH, 8))
        self.assertEqual([len(b.lines) for b in found], [4, 4, 4])
        self.assertTrue(found[1].text.startswith(words(6, 4)))

    def test_no_split_after_an_unfinished_sentence(self):
        found = blocks(*para(780, 0, end=","), *para(780 - 4 * PITCH, 4))
        self.assertEqual([len(b.lines) for b in found], [8])

    def test_a_list_items_run_over_lines_stay_together(self):
        # Each item starts at the edge; its run-over lines are set in and reach the far edge.
        item = lambda top, start: [TextLine(words(7, start), RIGHT, top), TextLine(words(6, start + 2), RIGHT - INDENT, top - PITCH)]
        found = blocks(*item(780, 0), *item(780 - 2 * PITCH, 3), *item(780 - 4 * PITCH, 6))
        self.assertEqual([len(b.lines) for b in found], [6])

    def test_a_short_set_in_line_is_not_a_first_line(self):
        lines = para(780, 0)
        lines.append(TextLine(words(2, 9) + ".", RIGHT - INDENT, 780 - 4 * PITCH))
        lines += para(780 - 4 * PITCH, 4, indent=False)[1:]
        found = blocks(*lines)
        self.assertEqual(sum(len(b.lines) for b in found), 8)
        self.assertEqual(len(found), 1)

    def test_two_columns_split_in_each(self):
        # Paragraphs start at different heights in the two columns, as running text does (a table's rows keep step).
        left = RIGHT - FULL - 18
        right_column = para(780, 0) + para(780 - 4 * PITCH, 4) + para(780 - 8 * PITCH, 8)
        left_column = para(780 + 2 * PITCH, 2, right=left)[2:] + para(780 - 2 * PITCH, 6, right=left) + para(780 - 6 * PITCH, 10, right=left)
        found = blocks(*right_column, *left_column)
        self.assertEqual([len(b.lines) for b in found], [4, 4, 4, 2, 4, 4])
        self.assertEqual([line.text for b in found for line in b.lines], [line.text for line in right_column + left_column])

if __name__ == "__main__":
    unittest.main()
