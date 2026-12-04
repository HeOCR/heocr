"""Running text in columns whose lines don't share their baselines, or whose gutter is narrow."""

import re
import unittest
from unittest import mock

import heocr
from tests.synth.pdf import PdfPage, TextLine, _advance, lines_block, make_pdf
from tests.test_pdf_columns import FULL, WORDS, sentence, tables_of

ENGLISH = ["garden", "the", "river", "a", "morning", "opened", "with", "small", "bread", "of", "market", "near"]


def width(text: str, size: float) -> float:
    return sum(_advance(ch) for ch in text) * size / 1000


def story(tag: str, words: int, pool=WORDS) -> str:
    """Words a reader can place: the tag is in front, and the rest differ from column to column."""
    return " ".join([tag] + [pool[(k * 7 + len(tag) + k // 5) % len(pool)] for k in range(words)]) + "."


def wrap(text: str, room: float, size: float) -> list[str]:
    out: list[str] = []
    for word in text.split():
        if out and width(out[-1] + " " + word, size) <= room:
            out[-1] += " " + word
        else:
            out.append(word)
    return out


def column(blocks, edge: float, room: float, top: float, *, size=10.0, leading=15.0, gap=7.0, rtl=True) -> tuple[list[TextLine], float]:
    """Paragraphs (str), headings (("h", str)) and list items (("li", str)) set one under another."""
    out, y = [], top
    for n, block in enumerate(blocks):
        kind, text = block if isinstance(block, tuple) else ("p", block)
        big = size + 3 if kind == "h" else size
        y -= (gap * 2 if kind == "h" else 0 if kind == "li" else gap) if n else 0
        for line in wrap(text, room, big):
            out.append(TextLine(line, edge, y, big, rtl))
            y -= leading + (3 if kind == "h" else 0)
    return out, y


def read(lines, **page):
    return heocr.extract(make_pdf([PdfPage(lines=list(lines), **page)]), ocr=False)


RIGHT = [("h", "הגן החדש"), story("ראשון", 34), story("שני", 20), ("h", "מתנדבים"), story("שלישי", 26)]
LEFT = [("h", "שוק האיכרים"), story("רביעי", 24), story("חמישי", 17), ("h", "לוח אירועים"),
        ("li", "• 3 במרץ: הצגה"), ("li", "• 10 במרץ: הרצאה"), ("li", "• 17 במרץ: שירה")]


def said(blocks) -> str:
    return " ".join(b[1] if isinstance(b, tuple) else b for b in blocks)


class TextColumnsTest(unittest.TestCase):
    def assert_order(self, doc, *blocks) -> None:
        self.assertEqual(doc.text.split(), " ".join(said(b) if isinstance(b, list) else b for b in blocks).split())
        page = doc.pages[0]
        self.assertIn("reading_order_column_major_unverified", page.flags)
        self.assertNotIn("reading_order_unresolved_columns", page.flags)
        self.assertNotIn("coverage_mismatch", page.flags)
        self.assertFalse(page.coverage["selection_safe"])
        self.assertEqual(page.coverage["chars_total"], page.coverage["chars_read"])
        self.assertEqual(heocr.validate(doc.to_dict()), [])

    def test_a_newsletter_is_read_column_by_column(self) -> None:
        # A title and a line under it across the page, then two columns with headings, short
        # paragraphs and a list. The spacing puts their lines at different heights, and the gutter is
        # narrower than the gap that splits a row into pieces.
        for gutter in (9.0, 12.0, 24.0, 40.0):
            with self.subTest(gutter=gutter):
                room = (490 - gutter) / 2
                lines = [TextLine("עלון השכונה", 365, 790, 24), TextLine("גיליון 42, אביב, חינם", 355, 760, 10)]
                lines += column(RIGHT, 543, room, 720)[0] + column(LEFT, 543 - room - gutter, room, 720)[0]
                self.assert_order(read(lines), "עלון השכונה גיליון 42, אביב, חינם", RIGHT, LEFT)

    def test_english_columns_are_read_from_the_left(self) -> None:
        one = [("h", "The garden"), story("First", 30, ENGLISH), story("Second", 18, ENGLISH)]
        two = [("h", "The market"), story("Third", 16, ENGLISH), story("Fourth", 33, ENGLISH)]
        lines = column(one, 53, 235, 760, rtl=False)[0] + column(two, 305, 235, 760, rtl=False)[0]
        self.assert_order(read(lines), one, two)

    def test_english_heavy_notes_follow_the_hebrew_document(self) -> None:
        intro = column([story("פרק", 130)], 545, 490, 778)[0]

        def notes(numbers, edge, top, gap):
            entries = [f"{n}. ראו גם {story(f'Citation{n:02}', 16 + n % 3 * 5, ENGLISH)}" for n in numbers]
            return column(entries, edge, 235, top, gap=gap)[0]

        mixed = notes(range(6, 10), 545, 765, 6) + notes(range(10, 14), 295, 770, 9)
        left = [story("AbstractLeft", 37, ENGLISH), story("AbstractContinuation", 18, ENGLISH)]
        right = [story("AbstractRight", 25, ENGLISH), story("Conclusions", 32, ENGLISH)]
        abstract = column(left, 53, 235, 770, rtl=False)[0] + column(right, 305, 235, 764, rtl=False)[0]
        pdf = make_pdf([PdfPage(lines=lines) for lines in (intro, mixed, abstract)])
        doc = heocr.extract(pdf, ocr=False)
        mixed_text = "\n".join(b.text for b in doc.blocks if b.page == 1)
        self.assertEqual(re.findall(r"Citation(\d+)", mixed_text), [f"{n:02}" for n in range(6, 14)])
        abstract_text = " ".join(b.text for b in doc.blocks if b.page == 2)
        self.assertEqual(abstract_text.split(), (said(left) + " " + said(right)).split())
        for page in doc.pages[1:]:
            self.assertIn("reading_order_column_major_unverified", page.flags)
            self.assertNotIn("coverage_mismatch", page.flags)

    def test_a_mark_far_below_the_last_column_is_not_part_of_it(self) -> None:
        # The page's number stands under the left column and reaches further left than its text.
        right, left = [story("ימין", 190)], [story("שמאל", 190)]
        text = column(right, 500, 190, 700)[0] + column(left, 290, 190, 700)[0]
        for mark, edge in (("דף 1234", 90), ("דף 1234", 285)):
            with self.subTest(edge=edge):
                self.assert_order(read([*text, TextLine(mark, edge, 60, 10)]), right, left, mark)

    def test_a_mark_far_above_the_first_column_is_not_part_of_it(self) -> None:
        right, left = [story("ימין", 190)], [story("שמאל", 190)]
        text = column(right, 500, 190, 660)[0] + column(left, 290, 190, 660)[0]
        self.assert_order(read([*text, TextLine("דף 1234", 570, 790, 10)]), "דף 1234", right, left)

    def test_three_columns(self) -> None:
        sets = [[story("אלף", 30), story("בית", 22)], [story("גימל", 17), story("דלת", 38)], [story("הא", 40), story("וו", 9)]]
        lines = []
        for n, blocks in enumerate(sets):
            lines += column(blocks, 545 - n * 168, 154, 760, size=9)[0]
        self.assert_order(read(lines), *sets)

    def test_the_text_below_unequal_columns_comes_after_both(self) -> None:
        # The section under the columns starts with a heading at the right, above text across the page.
        right, left = [story("ימין", 60), story("עוד", 32)], [story("שמאל", 28)]
        lines, y = column(right, 545, 235, 780)
        lines += column(left, 290, 235, 780)[0]
        below = [("h", "סיכום"), story("אחרון", 45)]
        lines += column(below, 545, 480, y - 24)[0]
        self.assert_order(read(lines), right, left, below)

    def test_a_ruled_table_stays_in_its_column(self) -> None:
        right, after, left = [story("ימין", 40)], [story("המשך", 30)], [story("שמאל", 45), story("סוף", 30)]
        lines, y = column(right, 545, 235, 780)
        top = y + 4
        rules = [(310, top - k * 20, 545, top - k * 20) for k in range(4)] + [(x, top, x, top - 60) for x in (310, 430, 545)]
        for r in range(3):
            lines += [TextLine(f"פריט {'אבג'[r]}", 540, top - 14 - r * 20, 10), TextLine(str(70 + r), 425, top - 14 - r * 20, 10)]
        lines += column(after, 545, 235, top - 80)[0] + column(left, 290, 235, 780)[0]
        doc = read(lines, rules=rules)
        self.assertEqual([b.kind for b in doc.blocks if b.kind == "table"], ["table"])
        kinds = [(b.kind, (b.text or "").split()[:1]) for b in doc.blocks]
        self.assertEqual(kinds, [("text", ["ימין"]), ("table", []), ("text", ["המשך"]), ("text", ["שמאל"]), ("text", ["סוף"])])

    def test_a_list_beside_the_text_is_read_on_its_own(self) -> None:
        main = [story("ראשי", 70), story("שני", 41), story("שלישי", 25)]
        side = [("h", "בקצרה")] + [("li", f"• {t}") for t in ("חוג נגרות למבוגרים", "ערב שירה", "הצגה לילדים ולהורים", "טיול בנחל", "סיפור")]
        lines = column(main, 545, 340, 780)[0] + column(side, 180, 130, 776, size=9, leading=13)[0]
        self.assert_order(read(lines), main, side)


class TablesAreNotColumnsTest(unittest.TestCase):
    def unchanged(self, lines, **page) -> heocr.Document:
        """Nothing is cut: the page is read exactly as without the search for columns."""
        doc = read(lines, **page)
        with mock.patch("heocr.pdf.reader.column_parts", return_value=None):
            self.assertEqual(doc.to_dict(), read(lines, **page).to_dict())
        return doc

    def rows(self, *, middle=False, gap=8.0, words=((24, 11), (9, 26), (19, 21), (12, 8), (28, 15), (7, 13))):
        lines, y, tops = [], 780.0, []
        for n, pair in enumerate(words):
            cells = [wrap(story(f"תא{'אבגדהו'[n]}{'אב'[c]}", w), 225, 10) for c, w in enumerate(pair)]
            tall = max(map(len, cells))
            tops.append(y)
            for c, cell in enumerate(cells):
                down = (tall - len(cell)) * 7.5 if middle else 0
                lines += [TextLine(text, 545 - c * 250, y - down - k * 15, 10) for k, text in enumerate(cell)]
            y -= tall * 15 + gap
        return lines, tops

    def test_a_borderless_table_of_two_wide_text_columns(self) -> None:
        for middle in (False, True):
            for gap in (8.0, 3.0):
                with self.subTest(middle=middle, gap=gap):
                    self.unchanged(self.rows(middle=middle, gap=gap)[0])

    def test_lines_between_the_rows_mark_a_table(self) -> None:
        lines, tops = self.rows(words=((30, 28), (26, 31), (29, 30)))
        self.unchanged(lines, rules=[(60, y + 13, 545, y + 13) for y in tops] + [(60, tops[-1] - 100, 545, tops[-1] - 100)])

    def test_labels_beside_their_paragraphs(self) -> None:
        lines, y = [], 780.0
        for n in range(6):
            text = wrap(story(f"הסבר{'אבגדהו'[n]}", 18 + 5 * n), 330, 10)
            lines.append(TextLine(f"מונח {'אבגדהו'[n]}", 545, y, 10))
            lines += [TextLine(t, 400, y - k * 15, 10) for k, t in enumerate(text)]
            y -= 15 * len(text) + 8
        self.unchanged(lines)

    def test_margin_headings_stay_with_their_clauses(self) -> None:
        lines, y = [], 780.0
        for n, label in enumerate(("הגדרות", "סמכויות הוועדה ותפקידיה לעניין רישיון", "תוקף הרישיון וחידושו בידי הוועדה המקצועית")):
            for k, text in enumerate(wrap(label, 85, 8)):
                lines.append(TextLine(text, 545, y - k * 11, 8))
            for clause in range(3):
                body = wrap(story(f"{n + 1}{'אבג'[clause]}", 26 + 9 * clause), 350, 10)
                lines += [TextLine(t, 430, y - k * 15, 10) for k, t in enumerate(body)]
                y -= 15 * len(body) + 7
        self.unchanged(lines)

    def test_a_borderless_table_of_amounts_between_paragraphs(self) -> None:
        lines = column([story("לפני", 60)], 545, 480, 780)[0]
        for r in range(5):
            row = (f"ציוד קבוע {r + 1}", f"נרשם בתאריך 24/01/20{r + 20}", f"יחידות {r + 51}", f"נטו {r + 30},005.50 ₪ כולל")
            lines += [TextLine(text, 545 - c * 125, 690 - r * 15, 10) for c, text in enumerate(row)]
        lines += column([story("אחרי", 60)], 545, 480, 610)[0]
        self.unchanged(lines)

    def test_numbered_names_in_three_columns_keep_their_numbers(self) -> None:
        lines = []
        for c in range(3):
            for r in range(12):
                lines += [TextLine(f"({c * 12 + r + 1})", 545 - c * 160, 760 - r * 16, 10), TextLine(f"כפר {WORDS[(r + c) % 10]}", 515 - c * 160, 760 - r * 16, 10)]
        self.unchanged(lines)

    def test_a_filled_form_in_two_columns(self) -> None:
        lines = lines_block([sentence("טופס", 1, FULL)], top=780)
        for n in range(10):
            lines += [TextLine(f"שם פרטי: ערך מספר {n} ועוד", 545, 740 - n * 20, 10), TextLine(f"כתובת: רחוב הגפן {n}, העיר", 290, 740 - n * 20, 10)]
        self.unchanged(lines)

    def test_an_unruled_table_under_the_columns_is_not_part_of_them(self) -> None:
        right, left = [story("ימין", 48), story("עוד", 20)], [story("שמאל", 30), story("סוף", 33)]
        lines, low = column(right, 545, 235, 780)
        more, other = column(left, 290, 235, 780)
        y = min(low, other) - 10
        rows = [[f"פריט {'אבגדה'[r]}", str(310 + r), f"{r + 4}.50"] for r in range(5)]
        for r, row in enumerate(rows):
            lines += [TextLine(text, 545 - c * 180, y - r * 22, 10) for c, text in enumerate(row)]
        doc = read(lines + more)
        (table,) = tables_of(doc)
        self.assertEqual([[c.text for c in row] for row in table.cells], rows)
        self.assertEqual(" ".join(b.text for b in doc.blocks if b.kind == "text").split(), (said(right) + " " + said(left)).split())


TALL = (-260, 1050)  # lowest and highest point of a font with room above and below its letters, such as Heebo


class TallFontTest(unittest.TestCase):
    """The same pages in a font whose boxes are 1.31 times its size: what is read and cut doesn't change."""

    def setUp(self) -> None:
        patch = mock.patch(f"{__name__}.read", lambda lines, **page: heocr.extract(make_pdf([PdfPage(lines=list(lines), font_box=TALL, **page)]), ocr=False))
        patch.start()
        self.addCleanup(patch.stop)


class TallFontColumnsTest(TallFontTest, TextColumnsTest):
    test_a_ruled_table_stays_in_its_column = None  # its order holds, but paragraphs are still told apart by box heights

    def test_a_gutter_of_less_than_a_box_height(self) -> None:
        room = 240.0  # 10 points between columns of 12-point type, LaTeX's own gap: 0.83 of the type size, 0.64 of the box
        right, left = [story("ראשון", 34), story("שני", 27)], [story("שלישי", 25), story("רביעי", 38)]
        lines = column(right, 543, room, 760, size=12, leading=14.5)[0] + column(left, 543 - room - 10, room, 760, size=12, leading=14.5)[0]
        self.assert_order(read(lines), right, left)


class TallFontTablesTest(TallFontTest, TablesAreNotColumnsTest):
    def test_a_table_of_text_whose_boxes_overlap_from_line_to_line(self) -> None:
        # Cells that wrap, 14.5 points from line to line and from row to row: only the white below a row's shorter cell shows
        # the rows, and the boxes (15.7 points) would hide it.
        room, lines, y = 240.0, [], 760.0
        for n in range(8):
            cells = [wrap(story(f"תא{'אב'[c]}{n}", 9 + (n * 5 + c * 7) % 14), room, 12.0) for c in (0, 1)]
            for c, cell in enumerate(cells):
                lines += [TextLine(t, 543 - c * (room + 10), y - 14.5 * i, 12.0) for i, t in enumerate(cell)]
            y -= 14.5 * max(map(len, cells))
        self.assertNotIn("reading_order_column_major_unverified", read(lines).pages[0].flags)

class TightBoxColumnsTest(unittest.TestCase):
    """A browser can report boxes close to the visible outlines of Type 3 glyphs."""

    def test_separately_painted_columns_with_tight_boxes(self):
        right = [story("ימין", 52), story("ראשון", 48), story("המשך", 36)]
        left = [story("שמאל", 38), story("שני", 49), story("סוף", 52)]
        for gutter in (4, 20):
            with self.subTest(gutter=gutter):
                title = "עלון השכונה"
                room = (470 - gutter) / 2
                lines = [TextLine(title, 400, 790, 17)]
                lines += column(right, 545, room, 752, size=11, leading=15, gap=2)[0]
                lines += column(left, 545 - room - gutter, room, 752, size=11, leading=15, gap=4)[0]
                TextColumnsTest.assert_order(self, read(lines, font_box=(-55, 535)), title, right, left)

    def test_painted_pairs_with_tight_boxes_stay_rows(self):
        labels = [f"פרטי הבקשה {name}" for name in ("אלף", "בית", "גימל", "דלת", "הא", "ואו", "זין", "חית")]
        values = [f"ממתינים לאישור {name}" for name in ("קרן", "דנה", "נועה", "רנה", "אלון", "אורן", "משה", "יוסף")]
        lines = [TextLine(value, x, 730 - i * 15, 11)
                 for i, pair in enumerate(zip(labels, values))
                 for x, value in zip((525, 255), pair)]
        doc = read(lines, font_box=(-55, 535))
        self.assertNotIn("reading_order_column_major_unverified", doc.pages[0].flags)
        (table,) = tables_of(doc)
        self.assertEqual([[cell.text for cell in row] for row in table.cells],
                         [list(pair) for pair in zip(labels, values)])


if __name__ == "__main__":
    unittest.main()
