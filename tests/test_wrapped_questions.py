"""A form's question printed on several lines, cut into rows by a learned table detector (an outside retest of
inspection forms: the answer sat beside only one fragment of its question). ``tabletidy.join_wrapped_questions``."""

import unittest

from heocr.contract import Block, Cell
from heocr.pdf.tabletidy import join_wrapped_questions, split_section_rows, tidy
from tests.synth.inspection import EXPECTED

LINE = 12.0  # line height, points


def q(text, top, lines=1, leading=3.0):
    """A question cell of ``lines`` lines from ``top``, ``leading`` points between lines."""
    parts = text.split("/")
    boxes = [[f"{parts[i] if i < len(parts) else text}", [300, top + i * (LINE + leading), 500, top + i * (LINE + leading) + LINE]]
             for i in range(lines)]
    return Cell(text.replace("/", "\n"), _lines=boxes)


def row(question, answer="", comment=""):
    return [question, Cell(answer), Cell(comment)]


def table(*rows):
    return Block(kind="table", cells=[list(r) for r in rows], page=0, bbox=[0, 0, 1, 1], flags=["tableformer_proposed"])


class WrappedQuestionsTest(unittest.TestCase):
    def test_retest_question_keeps_its_answer_and_comment(self):
        expected = EXPECTED["rtl-blank-continuation.pdf"]["rows"]
        first, second = expected[1][0].splitlines()
        block = table(row(q(expected[0][0], 100), *expected[0][1:]),
                      row(q(first, 140)), row(q(second, 155), *expected[1][1:]),
                      *(row(q(cells[0], 200 + r * 40), *cells[1:]) for r, cells in enumerate(expected[2:])))
        self.assertEqual(join_wrapped_questions(block), (1, 0))
        self.assertEqual([[cell.text for cell in cells] for cells in block.cells], expected)

    def test_section_label_is_still_protected_after_an_earlier_join(self):
        section = q("ציוד בחדר הפעילות", 190)
        block = table(row(q("האם בוצעה", 100)), row(q("בדיקה מקיפה", 115), "כן"),
                      row(section), row(q("פריטים שנבדקו", 205), "12"))
        self.assertEqual(join_wrapped_questions(block, {id(section)}), (1, 0))
        self.assertIs(block.cells[1][0], section)
        self.assertEqual(block.cells[2][0].text, "פריטים שנבדקו")

    def test_a_question_cut_above_its_answer_is_one_row_again(self):
        # Lines 1-2 of a four-line question in one row, lines 3-4 and the answer in the next: a line break apart.
        block = table(row(q("קיים ציוד", 100)), row(q("האם בוצעה/בדיקה מקיפה", 140, 2)),
                      row(q("לכל פריטי/הציוד בחדר", 170, 2), "כן"), row(q("מספר פריטים", 230), "12"))
        self.assertEqual(join_wrapped_questions(block), (1, 0))
        self.assertEqual([[c.text for c in r] for r in block.cells], [
            ["קיים ציוד", "", ""],
            ["האם בוצעה\nבדיקה מקיפה\nלכל פריטי\nהציוד בחדר", "כן", ""],
            ["מספר פריטים", "12", ""],
        ])

    def test_a_question_cut_below_its_answer_joins_the_row_above(self):
        block = table(row(q("האם בוצעה/בדיקה מקיפה", 100, 2), "לא", "נדרש מעקב"), row(q("לכל הציוד", 130)),
                      row(q("מספר פריטים", 180), "0"))
        self.assertEqual(join_wrapped_questions(block), (1, 0))
        self.assertEqual([c.text for c in block.cells[0]], ["האם בוצעה\nבדיקה מקיפה\nלכל הציוד", "לא", "נדרש מעקב"])
        self.assertEqual(len(block.cells), 2)

    def test_a_row_with_no_answer_a_row_apart_stays(self):
        # "פירוט הבדיקה" is a question of its own with an empty answer: it is a full row gap from its neighbours.
        block = table(row(q("מספר פריטים", 100), "12"), row(q("פירוט הבדיקה", 140)), row(q("מספר חסרים", 180), "0"))
        self.assertEqual(join_wrapped_questions(block), (0, 0))
        self.assertEqual(len(block.cells), 3)
        self.assertEqual(block.cells[1][1].text, "")

    def test_a_gap_between_a_line_break_and_a_row_is_flagged_not_joined(self):
        block = table(row(q("האם בוצעה", 100)), row(q("בדיקה מקיפה", 100 + LINE + 1.0 * LINE), "כן"))
        self.assertEqual(join_wrapped_questions(block), (0, 1))
        self.assertEqual(len(block.cells), 2)
        self.assertEqual([r[0].flags for r in block.cells], [["row_split_unsure"], ["row_split_unsure"]])

    def test_tidy_flags_the_table_and_leaves_ruled_grids_alone(self):
        block = table(row(q("האם בוצעה", 100)), row(q("בדיקה מקיפה", 100 + LINE + 3), "כן"))
        tidy(block)
        self.assertIn("table_questions_rejoined", block.flags)
        ruled = Block(kind="table", cells=[row(q("האם בוצעה", 100)), row(q("בדיקה מקיפה", 115), "כן")], flags=["ruled_table"])
        tidy(ruled)
        self.assertEqual(len(ruled.cells), 2)

    def test_spans_and_cells_without_lines_abstain(self):
        spanned = table([Cell("כותרת", colspan=2), Cell("")], row(q("בדיקה", 115), "כן"))
        self.assertEqual(join_wrapped_questions(spanned), (0, 0))
        bare = table([Cell("האם בוצעה"), Cell(""), Cell("")], row(q("בדיקה", 115), "כן"))
        self.assertEqual(join_wrapped_questions(bare), (0, 0))
        empty_lines = table(row(q("האם בוצעה", 100)), row(Cell("בדיקה", _lines=[]), "כן"))
        self.assertEqual(join_wrapped_questions(empty_lines), (0, 0))



class SectionRowTest(unittest.TestCase):
    def test_a_section_label_split_off_a_spanned_first_cell_keeps_its_span(self) -> None:
        first = Cell("פרק א\nפריט ראשון", colspan=2, _lines=[["פרק א", [200, 10, 300, 20]], ["פריט ראשון", [200, 30, 300, 40]]])
        values = [Cell("12", _lines=[["12", [100, 30, 120, 40]]]), Cell("34", _lines=[["34", [10, 30, 30, 40]]])]
        block = Block(kind="table", cells=[[Cell("א", colspan=2), Cell("ב"), Cell("ג")], [first, *values]], flags=["tableformer_proposed"])
        self.assertEqual(split_section_rows(block), 1)
        self.assertEqual([[c.text for c in row] for row in block.cells], [["א", "ב", "ג"], ["פרק א", "", ""], ["פריט ראשון", "12", "34"]])
        self.assertEqual([sum(c.colspan for c in row) for row in block.cells], [4, 4, 4])

if __name__ == "__main__":
    unittest.main()
