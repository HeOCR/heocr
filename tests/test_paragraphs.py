"""Paragraphs from OCR lines: the text, Markdown and Word views join the lines of a paragraph.

Pages are laid out here from invented Hebrew sentences. Each line has a box, right to left, so the start
of a line is its right edge. Nothing is read from a document.
"""

import json
import re
import unittest

import heocr
from heocr.cli import _parser
from heocr.contract import Block, Cell, Document, Line, Page
from heocr.docx.writer import parts
from heocr.ocr.orientation import box_before_turn
from heocr.paragraphs import paragraphs

CHAR = 6.0  # the width of a letter, in points
HEIGHT = 10.0
PITCH = 14.0  # from one line to the next
RIGHT = 700.0  # a column's starting edge
WIDTH = 300.0  # a column's width
SECOND = RIGHT - WIDTH - 40.0  # the starting edge of a column to the left of the first

GARDEN = ["הגנן הזקן עלה אל הגג עם סולם קצר, ושקית ירוקה", "מלאה במסמרים קטנים, ובדק את הרעפים אחד אחד עד הערב", "בלי לדבר עם איש. לבסוף מצא את הסדק הדק שדרכו נכנסו", "הגשמים אל המרתף."]
EVENING = ["בערב ירד אל החצר. הוא ישב ליד העץ הזקן והסתכל על", "הענן שעבר לאט מעל הגבעה הרחוקה, ושוב לא אמר דבר עד", "שהחשיך לגמרי ואיש לא ראה עוד את הדרך המתפתלת אל", "הכפר הקטן."]
BAKERY = ["האופה פתח את התנור מוקדם בבוקר והניח על השולחן הרחב", "שלוש כיכרות חמות ושקית קטנה של עוגיות שקדים לילדים", "שעוברים שם בכל יום בדרך אל בית הספר, ולכל אחד מהם", "נתן עוגייה."]
RIVER = ["הנהר ירד מן ההר בין סלעים לבנים ואחר כך התרחב בעמק", "ונעלם בין שדות החיטה, הכרמים והמטעים של בני הכפרים", "לפני שהגיע אל הים."]


def text_of(lines: list[str]) -> str:
    return " ".join(lines)


def paragraph(lines: list[str], top: float, *, right: float = RIGHT, indent: float = 0.0, ending: bool = True):
    """The lines of one paragraph: ``(text, box)`` pairs. Every line but the last runs to the column's far
    edge; the last stops where its text does (``ending=False``: it runs to the edge too)."""
    out = []
    for i, line in enumerate(lines):
        start = right - (indent if i == 0 else 0.0)
        last = i == len(lines) - 1 and ending
        end = start - len(line) * CHAR if last else right - WIDTH
        y = top + i * PITCH
        out.append((line, [end, y, start, y + HEIGHT]))
    return out


def below(lines, extra: float = 0.0) -> float:
    """Where the next line goes."""
    return lines[-1][1][1] + PITCH + extra


def short_lines(texts: list[str], top: float, *, right: float = RIGHT, extra: dict[int, float] | None = None):
    """Lines that stop where their text does, as verse, a list or a form is set."""
    out, y = [], top
    for i, text in enumerate(texts):
        out.append((text, [right - len(text) * CHAR, y, right, y + HEIGHT]))
        y += PITCH + (extra or {}).get(i, 0.0)
    return out


def block(lines, page: int = 0, source: str = "ocr") -> Block:
    return Block(kind="text", text="\n".join(t for t, _ in lines), page=page, source=source, direction="rtl",
                 lines=[Line(t, box) for t, box in lines], flags=["ocr_unverified"],
                 ocr={"status": "unverified"} if source == "ocr" else None)


def each(lines, page: int = 0) -> list[Block]:
    """The way Tesseract reads some pages: every line is its own paragraph, so its own block."""
    return [block([line], page) for line in lines]


def make(blocks: list[Block], *, join: bool = True, pages: int = 1) -> Document:
    doc = Document(sha256="0" * 64, size=1, format="png", format_evidence="test", page_count=pages)
    doc.blocks = list(blocks)
    doc._join_paragraphs = join
    return doc


def words_of(text: str) -> list[str]:
    return text.split()


class ParagraphsTest(unittest.TestCase):
    def test_a_block_for_every_line_becomes_paragraphs(self) -> None:
        a = paragraph(GARDEN, 100)
        b = paragraph(EVENING, below(a), indent=3 * CHAR)
        c = paragraph(BAKERY, below(b), indent=3 * CHAR)
        doc = make(each(a + b + c))
        self.assertEqual(doc.text, f"{text_of(GARDEN)}\n\n{text_of(EVENING)}\n\n{text_of(BAKERY)}\n")

    def test_a_whole_column_in_one_block_too(self) -> None:
        a = paragraph(GARDEN, 100)
        b = paragraph(EVENING, below(a), indent=3 * CHAR)
        self.assertEqual(make([block(a + b)]).text, f"{text_of(GARDEN)}\n\n{text_of(EVENING)}\n")

    def test_a_short_last_line_ends_a_paragraph_with_no_indent(self) -> None:
        a = paragraph(GARDEN, 100)
        b = paragraph(EVENING, below(a))
        c = paragraph(BAKERY, below(b))
        self.assertEqual(make(each(a + b + c)).text, f"{text_of(GARDEN)}\n\n{text_of(EVENING)}\n\n{text_of(BAKERY)}\n")

    def test_an_indent_ends_a_paragraph_that_stops_on_a_full_line(self) -> None:
        a = paragraph(GARDEN[:3], 100, ending=False)
        b = paragraph(EVENING, below(a), indent=3 * CHAR)
        self.assertEqual(make(each(a + b)).text, f"{text_of(GARDEN[:3])}\n\n{text_of(EVENING)}\n")

    def test_a_larger_gap_ends_a_paragraph_that_stops_on_a_full_line(self) -> None:
        a = paragraph(GARDEN[:3], 100, ending=False)
        b = paragraph(EVENING, below(a, 1.5 * PITCH))
        self.assertEqual(make(each(a + b)).text, f"{text_of(GARDEN[:3])}\n\n{text_of(EVENING)}\n")

    def test_a_block_set_in_from_the_edge_is_one_paragraph(self) -> None:
        a = paragraph(GARDEN, 100)
        quote = paragraph(EVENING, below(a, 1.5 * PITCH), right=RIGHT - 3 * CHAR)
        after = paragraph(BAKERY, below(quote, 1.5 * PITCH))
        self.assertEqual(make(each(a + quote + after)).text,
                         f"{text_of(GARDEN)}\n\n{text_of(EVENING)}\n\n{text_of(BAKERY)}\n")

    def test_a_heading_is_taller_than_the_lines_around_it(self) -> None:
        a = paragraph(GARDEN[:3] + EVENING[:3], 100, ending=False)
        top = below(a)
        title = [("הגג והגשם", [RIGHT - 54, top, RIGHT, top + 1.8 * HEIGHT])]
        b = paragraph(BAKERY, top + 1.8 * HEIGHT + 6)
        text = make(each(a + title + b)).text
        self.assertEqual(text, f"{text_of(GARDEN[:3] + EVENING[:3])}\n\nהגג והגשם\n\n{text_of(BAKERY)}\n")

    def test_a_centred_heading_of_the_same_size_stands_alone(self):
        title = [("הגג והגשם", [RIGHT - 120 - 54, 100, RIGHT - 120, 110])]
        a = paragraph(GARDEN[:3] + EVENING[:3], below(title), ending=False)
        b = paragraph(BAKERY, below(a), indent=3 * CHAR)
        text = make(each(title + a + b)).text
        self.assertEqual(text, f"הגג והגשם\n\n{text_of(GARDEN[:3] + EVENING[:3])}\n\n{text_of(BAKERY)}\n")

    def test_an_indented_first_line_that_runs_to_the_edge_is_not_a_heading(self):
        a = paragraph(GARDEN[:3] + EVENING[:3], 100, ending=False, indent=4 * CHAR)
        self.assertEqual(make(each(a)).text, f"{text_of(GARDEN[:3] + EVENING[:3])}\n")

    def test_rows_of_cells_keep_their_lines(self):
        rows = paragraph(["שם ראשון עיר ראשונה סכום", "שם שני עיר שנייה סכום", "שם שלישי עיר שלישית סכום"], 100, ending=False)
        flagged = block(rows)
        flagged.flags.append("ocr_rows")
        a = paragraph(GARDEN, below(rows, 2 * PITCH))
        text = make([flagged, block(a)]).text
        self.assertEqual(text, "\n".join(t for t, _ in rows) + f"\n\n{text_of(GARDEN)}\n")
        self.assertEqual(make([block(rows)]).text, "\n".join(t for t, _ in rows) + "\n")  # and without the flag

    def test_two_columns_in_reading_order(self) -> None:
        right = paragraph(GARDEN, 100) + paragraph(EVENING, 100 + 4 * PITCH, indent=3 * CHAR)
        left = paragraph(BAKERY, 100, right=SECOND) + paragraph(RIVER, 100 + 4 * PITCH, right=SECOND, indent=3 * CHAR)
        doc = make([block(right), block(left)])
        self.assertEqual(doc.text, "\n\n".join(text_of(p) for p in (GARDEN, EVENING, BAKERY, RIVER)) + "\n")
        self.assertEqual(make(each(right + left)).text, doc.text)

    def test_a_sentence_goes_on_in_the_next_column(self) -> None:
        # The first column ends in the middle of a sentence: its last line runs to the edge and ends no sentence.
        first = paragraph(GARDEN[:2], 100, ending=False)
        second = paragraph(GARDEN[2:], 100, right=SECOND) + paragraph(BAKERY, 100 + 3 * PITCH, right=SECOND, indent=3 * CHAR)
        text = make([block(first), block(second)]).text
        self.assertEqual(text, f"{text_of(GARDEN)}\n\n{text_of(BAKERY)}\n")

    def test_a_sentence_goes_on_from_a_column_whose_last_line_stops_short(self) -> None:
        # Set ragged: the column's last line stops short of the edge only because the next column's first word did not fit.
        first = paragraph(GARDEN[:2], 100, ending=False)
        end, top, start, bottom = first[-1][1]
        first[-1] = (first[-1][0], [end + 3 * CHAR, top, start, bottom])
        second = paragraph(GARDEN[2:], 100, right=SECOND) + paragraph(BAKERY, 100 + 3 * PITCH, right=SECOND, indent=3 * CHAR)
        self.assertEqual(make([block(first), block(second)]).text, f"{text_of(GARDEN)}\n\n{text_of(BAKERY)}\n")

    def test_two_long_lines_that_start_with_one_word_are_running_text(self) -> None:
        lines = ["הילדים רצו אל השדה הגדול שמאחורי הבית הישן, ושם שיחקו", "עם הכדור האדום עד שהשמש החלה לשקוע מאחורי ההרים, ואז",
                 "עם הכלב הקטן חזרו כולם הביתה בשקט, עייפים ושמחים מאוד", "אחרי ארוחת הערב."]
        self.assertEqual(make(each(paragraph(lines, 100))).text, f"{text_of(lines)}\n")

    def test_no_empty_line_where_a_sentence_goes_on_in_a_narrower_column(self) -> None:
        # The next column is narrower, so its first line is not joined; its sentence still goes on there, unindented.
        first = paragraph(GARDEN[:2], 100, ending=False)
        second = paragraph(GARDEN[2:], 100, right=SECOND) + paragraph(BAKERY, 100 + 3 * PITCH, right=SECOND, indent=3 * CHAR)
        second = [(text, [end + 14 * CHAR if end < SECOND - WIDTH + 1 else end, top, start, bottom]) for text, (end, top, start, bottom) in second]
        self.assertEqual(make([block(first), block(second)]).text.count("\n\n"), 1)

    def test_pointed_letters_take_no_more_room(self) -> None:
        pointed = "".join(ch + "\u05b8" if "\u05d0" <= ch <= "\u05ea" else ch for ch in GARDEN[1])  # a point under every letter
        lines = [GARDEN[0], pointed] + GARDEN[2:]
        self.assertEqual(make(each(paragraph(lines, 100))).text, f"{text_of(lines)}\n")

    def test_a_pointed_page_is_joined_as_the_same_page_without_points(self) -> None:
        def page(change) -> str:
            lines, top = [], 100.0
            for text in (GARDEN, EVENING, BAKERY, RIVER, BAKERY[:3] + ["נתן."], GARDEN[2:]):
                laid = paragraph(text, top)
                lines += [(change(line), box) for line, box in laid]
                top = below(laid)
            return make(each(lines)).text
        for every in (1, 2, 5):  # a point under every letter, or only here and there
            pointed = page(lambda line: "".join(ch + "\u05b8" * ("\u05d0" <= ch <= "\u05ea" and i % every == 0) for i, ch in enumerate(line)))
            self.assertEqual(pointed.replace("\u05b8", ""), page(str))

    def test_points_do_not_make_a_short_last_line_long(self) -> None:
        # The size of a line is judged only where it has letters enough; here it has six, and its box is wide for them.
        for last in ("אל הגשר.", "אֶל הַגֶּשֶׁר."):
            with self.subTest(last=last):
                lines = paragraph(GARDEN[:3], 100, ending=False)
                lines.append((last, [RIGHT - 8 * 1.5 * CHAR, 100 + 3 * PITCH, RIGHT, 100 + 3 * PITCH + HEIGHT]))
                self.assertEqual(make(each(lines)).text, f"{text_of(GARDEN[:3] + [last])}\n")

    def test_a_dash_that_comes_to_the_start_of_a_line(self) -> None:
        lines = ["הדייג חזר אל החוף עם רשת כבדה ומלאה בדגים קטנים", "– וכולם ידעו שזה היה יום טוב במיוחד, בשבילו ובשביל",
                 "המשפחה כולה."]
        self.assertEqual(make(each(paragraph(lines, 100))).text, f"{text_of(lines)}\n")

    def test_two_full_lines_may_end_sentences_by_chance(self) -> None:
        lines = ["השמש זרחה מעל הכפר הקטן והאנשים יצאו לעבודה מוקדם.", "גם הילדים קמו מוקדם ורצו אל השדה הפתוח מעבר לגבעה.",
                 "שם שיחקו עד הצהריים, ואז חזרו הביתה לאכול ולנוח", "עד הערב."]
        self.assertEqual(make(each(paragraph(lines, 100))).text, f"{text_of(lines)}\n")

    def test_a_sentence_may_end_at_the_end_of_a_column_where_paragraphs_are_indented(self) -> None:
        # Paragraphs here start with an indent: the next column starts with none, so the paragraph goes on there.
        column = paragraph(RIVER, 100, indent=3 * CHAR) + paragraph(GARDEN[:2] + ["את הרעפים אחד אחד עד שמצא לבסוף את הסדק הדק בגג."],
                                                                     100 + 3 * PITCH, indent=3 * CHAR, ending=False)
        other = paragraph(BAKERY, 100, right=SECOND)
        self.assertEqual(make([block(column), block(other)]).text.count("\n\n"), 1)

    def test_a_finished_sentence_ends_the_paragraph_at_the_end_of_a_column(self) -> None:
        column = paragraph(GARDEN[:2] + ["את הרעפים אחד אחד עד שמצא לבסוף את הסדק הדק בגג."], 100, ending=False)
        other = paragraph(BAKERY[:3], 100, right=SECOND, ending=False)
        self.assertEqual(make([block(column), block(other)]).text.count("\n\n"), 1)

    def test_poetry_keeps_its_lines(self) -> None:
        verse = ["הלילה יורד על הגג", "הירח שותק בחלון", "ציפור אחת עוד ערה", "והרוח מזמזמת לה"]
        second = ["בבוקר יבוא האור", "והשמש תפתח את הדלת", "אל הגינה הרטובה"]
        a = paragraph(GARDEN, 100)
        poem = short_lines(verse, below(a, PITCH)) + short_lines(second, below(short_lines(verse, below(a, PITCH)), 1.5 * PITCH))
        text = make(each(a + poem)).text
        self.assertEqual(text, f"{text_of(GARDEN)}\n\n" + "\n".join(verse) + "\n\n" + "\n".join(second) + "\n")

    def test_a_list_keeps_its_items_on_their_own_lines(self) -> None:
        items = ["1. ללכת אל השוק", "2. לקנות לחם וחלב", "3. לחזור הביתה לפני הגשם"]
        a = paragraph(GARDEN, 100)
        text = make(each(a + short_lines(items, below(a, 0.6 * PITCH)))).text
        self.assertEqual(text, f"{text_of(GARDEN)}\n\n" + "\n".join(items) + "\n")

    def test_the_lines_of_a_wrapped_list_item_are_joined(self) -> None:
        one = paragraph(["• " + GARDEN[0], GARDEN[1], "בלי לדבר."], 100)
        two = paragraph(["• " + EVENING[0], EVENING[1], "שהחשיך."], below(one))
        more = short_lines(["• לחזור הביתה"], below(two))
        text = make(each(one + two + more)).text
        self.assertEqual(text, f"• {GARDEN[0]} {GARDEN[1]} בלי לדבר.\n• {EVENING[0]} {EVENING[1]} שהחשיך.\n• לחזור הביתה\n")

    def test_entries_as_long_as_a_column_keep_their_lines(self) -> None:
        # A list, an agenda or verse whose lines all reach one edge lies like a paragraph, but doesn't read like one.
        entries = ["סיור בשוק הישן עם המדריכה של העירייה בבוקר", "ארוחה משותפת במסעדה הקטנה שליד תחנת הרכבת", "ביקור במוזיאון לתולדות העיר ובגן הפסלים שלו",
                   "הליכה לאורך הנחל עד הגשר הישן ובחזרה לאוטובוס", "שיחה עם תושבי השכונה הוותיקים על ימי הבנייה"]
        hours = [f"{8 + i}:30 {text}, כולל הפסקה קצרה." for i, text in enumerate(entries)]
        for lines in (entries, hours, [line + "." for line in entries]):
            page = paragraph(lines, 100, ending=False)
            self.assertEqual(make(each(page)).text, "\n".join(lines) + "\n")

    def test_boxes_that_say_nothing_do_no_harm(self) -> None:
        flat = [(text, [400, 100 + i * PITCH, 400 - 300 * (i % 2), 100 + i * PITCH + HEIGHT * (i % 3)]) for i, text in enumerate(GARDEN + EVENING)]
        point = [(text, [0, 0, 0, 0]) for text in GARDEN]
        for lines in (flat, point, flat[::-1], point + flat):
            self.assertEqual(words_of(make(each(lines)).text), [word for text, _ in lines for word in text.split()])

    def test_the_line_over_the_signatures_stands_alone(self) -> None:
        a = paragraph(GARDEN[:2] + ["את הרעפים אחד אחד עד שמצא לבסוף את הסדק הדק בגג."], 100, ending=False)
        for line in ("ולראיה באו הצדדים על החתום:", "חתימות הצדדים"):
            text = make(each(a + short_lines([line], below(a)))).text
            self.assertTrue(text.endswith(f"\n\n{line}\n"), text)

    def test_a_form_keeps_its_lines(self) -> None:
        form = ["שם הלקוח: ______", "כתובת: ______", "מספר הטלפון: ______", "תאריך: ______"]
        a = paragraph(GARDEN, 100)
        text = make(each(a + short_lines(form, below(a, PITCH)))).text
        self.assertEqual(text, f"{text_of(GARDEN)}\n\n" + "\n".join(form) + "\n")

    def test_rows_of_figures_keep_their_lines_between_paragraphs(self) -> None:
        a = paragraph(GARDEN, 100)
        rows = ["שנה מכירות 12 48 305 17", "אביב 14.5 21.0 3.5 9", "קיץ 22.1 25.7 7.0 2"]
        table = [(t, [RIGHT - WIDTH, below(a, 6) + i * PITCH, RIGHT, below(a, 6) + i * PITCH + HEIGHT]) for i, t in enumerate(rows)]
        b = paragraph(EVENING, below(table, 6))
        self.assertEqual(make(each(a + table + b)).text, f"{text_of(GARDEN)}\n\n" + "\n".join(rows) + f"\n\n{text_of(EVENING)}\n")

    def test_a_table_between_paragraphs(self) -> None:
        a, b = paragraph(GARDEN, 100), paragraph(EVENING, 300)
        table = Block(kind="table", cells=[[Cell("שם"), Cell("כמות")], [Cell("תפוח"), Cell("3")]], page=0, source="ocr")
        text = make([block(a), table, block(b)]).text
        self.assertEqual(text, f"{text_of(GARDEN)}\n\nשם | כמות\nתפוח | 3\n\n{text_of(EVENING)}\n")

    def test_a_sentence_cut_by_a_page_break_is_whole(self) -> None:
        one = paragraph(GARDEN[:2], 100, ending=False)
        two = paragraph(GARDEN[2:], 100)
        three = paragraph(BAKERY, below(two), indent=3 * CHAR)
        doc = make([block(one, 0), block(two + three, 1)], pages=2)
        # The sentence stays with its first page; the page break comes before the next paragraph.
        self.assertEqual(doc.text, f"{text_of(GARDEN)}\f{text_of(BAKERY)}\n")

    def test_a_running_head_is_not_part_of_the_sentence(self) -> None:
        one = paragraph(GARDEN[:3], 100, ending=False)
        head = [("תיאור הגן והגג", [RIGHT - 84, 60, RIGHT, 70])]
        two = paragraph(GARDEN[3:], 100)
        three = paragraph(BAKERY, below(two), indent=3 * CHAR)
        doc = make([block(one, 0), block(head + two + three, 1)], pages=2)
        self.assertEqual(doc.text, f"{text_of(GARDEN[:3])}\fתיאור הגן והגג\n\n{GARDEN[3]}\n\n{text_of(BAKERY)}\n")

    def test_a_finished_page_does_not_go_on(self) -> None:
        one = paragraph(GARDEN, 100)
        two = paragraph(EVENING, 100)
        self.assertEqual(make([block(one, 0), block(two, 1)], pages=2).text, f"{text_of(GARDEN)}\f{text_of(EVENING)}\n")

    def test_nothing_is_lost_added_or_moved(self) -> None:
        a = paragraph(GARDEN, 100)
        b = paragraph(EVENING, below(a), indent=3 * CHAR)
        poem = short_lines(["שורה אחת קצרה", "שורה שנייה", "שלישית"], below(b, 2 * PITCH))
        blocks = each(a + b + poem)
        self.assertEqual(words_of(make(blocks).text), words_of(make(blocks, join=False).text))


# A made-up page as it was read: a title, a heading, two paragraphs of two lines, a small ruled table, a heading. Scanned
# (the table column by column) and photographed on a dark table, a little turned. Boxes in points, by block.
GARDEN_SCAN = [
    [("גינה קהילתית ברחוב הדקלים", [55, 48, 347, 71])],
    [("סיכום הפגישה", [56, 97, 162, 109])],
    [("ביום שלישי נפגשו שנים עשר תושבים כדי לתכנן את עונת השתילה. הוחלט לפתוח שלוש ערוגות", [86, 115, 565, 132])],
    [("חדשות ליד הספרייה, ולהתקין ברז מים נוסף בפינה הצפונית.", [254, 128, 565, 143])],
    [("התקציב לשנה הקרובה הוא 4,250 שקלים. רוב הסכום ילך לזרעים, לאדמה ולכלי עבודה, והשאר", [78, 155, 565, 172])],
    [("יישמר לתיקונים.", [478, 167, 566, 180]),
     ("פריט", [136, 205, 160, 213]),
     ("זרעי עגבניות", [136, 239, 199, 248]),
     ("שקי אדמה", [136, 274, 190, 284])],
    [("מגרפות", [137, 309, 174, 316])],
    [("כמות", [100, 206, 126, 213])],
    [("12", [100, 239, 112, 247])],
    [("20", [101, 273, 113, 282])],
    [("מחיר", [61, 206, 87, 214])],
    [("180", [61, 239, 79, 248])],
    [("1,400", [62, 274, 91, 284])],
    [("320", [62, 309, 80, 317])],
    [("הצעדים הבאים", [58, 355, 171, 367])],
    [("בשבוע הבא נסמן את הערוגות בחבלים, ונבקש מהעירייה אישור לשעות ההשקיה.", [157, 373, 568, 390])],
    [("An English summary will go to the volunteers by Friday", [59, 402, 356, 418])],
]
GARDEN_PHOTO = [
    [("גינה קהילתית ברחוב הדקלים", [79, 78, 275, 102])],
    [("סיכום הפגישה", [80, 115, 153, 130]),
     ("ביום שלישי נפגשו שנים עשר תושבים כדי לתכנן את עונת השתילה. הוחלט לפתוח שלוש ערוגות", [102, 116, 422, 143]),
     ("חדשות ליד הספרייה, ולהתקין ברז מים נוסף בפינה הצפונית.", [213, 124, 422, 146])],
    [("התקציב לשנה הקרובה הוא 4,250 שקלים. רוב הסכום ילך לזרעים, לאדמה ולכלי עבודה, והשאר", [98, 143, 423, 169]),
     ("יישמר לתיקונים.", [363, 150, 424, 164])],
    [("פריט כמות מחיר", [86, 186, 156, 199])],
    [("זרעי עגבניות 12 180", [87, 207, 183, 223])],
    [("שקי אדמה 20 1,400", [88, 231, 178, 246])],
    [("מגרפות 4 320", [89, 255, 168, 268])],
    [("הצעדים הבאים", [90, 287, 167, 301]),
     ("בשבוע הבא נסמן את הערוגות בחבלים, ונבקש מהעירייה אישור לשעות ההשקיה.", [155, 288, 431, 313]),
     ("An English summary will go to the volunteers by Friday", [92, 313, 291, 335])],
]
GARDEN_PARAGRAPHS = [
    "ביום שלישי נפגשו שנים עשר תושבים כדי לתכנן את עונת השתילה. הוחלט לפתוח שלוש ערוגות חדשות ליד הספרייה, ולהתקין ברז מים נוסף בפינה הצפונית.",
    "התקציב לשנה הקרובה הוא 4,250 שקלים. רוב הסכום ילך לזרעים, לאדמה ולכלי עבודה, והשאר יישמר לתיקונים."]


class IndentedColumnTest(unittest.TestCase):
    """Short paragraphs that open with one first-line indent (heocr#609): too little text to join, but their bounds are seen."""

    TEXTS = (("בבוקר יצאנו אל הגינה הקטנה", "שמאחורי הבית החדש בשכונה.", "שם חיכתה לנו הפתעה נעימה."),
             ("בצהריים הגיעו הילדים מהכיתה", "עם שקיות של זרעים וכלי עבודה.", "יחד הכנו ערוגה חדשה."),
             ("בערב חזרנו בשביל אל הבית", "ועצרנו לרגע ליד עץ הלימון.", "השמש כבר שקעה."))

    def views(self, texts=TEXTS, insets=(12.0, 12.0, 12.0), gap=0.0, cut=()):
        """The shown texts of one column; ``cut``: the places where OCR started another block."""
        lines, top = [], 40.0
        for paragraph_, inset in zip(texts, insets):
            for k, text in enumerate(paragraph_):
                right = 380.0 - (inset if k == 0 else 0.0)
                lines.append((text, [right - 4.5 * len(text), top, right, top + 10]))
                top += 15.6
            top += gap
        edges = [0, *cut, len(lines)]
        blocks = [block(lines[a:b]) for a, b in zip(edges, edges[1:])]
        return [shown.text for shown, _ in paragraphs(blocks)]

    def test_paragraphs_stand_apart_and_their_lines_together(self):
        wanted = ["\n".join(lines) for lines in self.TEXTS]
        for gap in (0.0, 11.0):
            for cut in ((), (2, 3, 4, 6, 7), (1, 5)):
                with self.subTest(gap=gap, cut=cut):
                    self.assertEqual(self.views(gap=gap, cut=cut), wanted)

    def test_nothing_changes_without_a_clear_indent(self):
        first, second, third = self.TEXTS
        for name, texts, insets in (
                ("one opening", (first, second), (12.0, 0.0)), ("none", self.TEXTS, (0.0, 0.0, 0.0)),
                ("not one measure", self.TEXTS, (9.0, 30.0, 12.0)), ("too far in", self.TEXTS, (90.0, 90.0, 90.0)),
                ("the line before ends no sentence", (first, (*second[:2], "יחד הכנו ערוגה חדשה"), third), (12.0,) * 3),
                ("an opening line ends a sentence", (first, (second[0] + ".", *second[1:]), third), (12.0,) * 3),
                ("a list", (first, ("1. " + second[0], *second[1:]), third), (12.0,) * 3)):
            with self.subTest(name):
                lines = sum(len(texts_) for texts_ in texts)
                self.assertEqual(len(self.views(texts, insets, cut=(1,))), 2)
                self.assertEqual("\n".join(self.views(texts, insets, cut=(1,))).count("\n") + 1, lines)


class NarrowColumnTest(unittest.TestCase):
    """A narrow column, as a newspaper's: its full lines are shorter than ``LONG`` letters, so they are running text only
    where most lines of the column around them are full, measured ``NEAR`` lines to each side."""

    PARAS = [
        ["הגנן עלה, עם סולם קצר, אל הגג", "ובדק את הרעפים אחד, אחד עד הערב", "בלי לדבר עם איש."],
        ["בערב ירד אל החצר, וישב ליד העץ", "והסתכל על הענן, שעבר מעל הגבעה", "עד שהחשיך לגמרי."],
        ["האופה פתח, מוקדם בבוקר, את התנור", "והניח על השולחן, שלוש כיכרות חמות", "ושקית של עוגיות."],
        ["הנהר ירד מן ההר, בין סלעים לבנים", "ואחר כך התרחב, בעמק ונעלם בשדות", "לפני שהגיע לים."],
        ["הילדים רצו אל הגן, אחרי הצהריים", "ושיחקו שם בכדור, עד שקראו להם", "לבוא הביתה."],
    ]

    def test_paragraphs_at_the_top_and_bottom_of_the_column_are_joined_too(self) -> None:
        """The first and last paragraphs have fewer lines on one side: the column is measured over as many lines as the
        middle ones are (a list's markers are looked for nearer)."""
        lines, y = [], 100.0
        for para in self.PARAS:
            lines += paragraph(para, y, indent=3 * CHAR)
            y = below(lines)
        for line in lines:
            if line[1][0] == RIGHT - WIDTH:
                line[1][0] = RIGHT - 32 * CHAR  # a column 32 letters wide
        self.assertEqual(make(each(lines)).text, "\n\n".join(text_of(para) for para in self.PARAS) + "\n")


class GardenPageTest(unittest.TestCase):
    """A page on which headings and the cells of a table must not be joined to anything."""

    def _check(self, page, size, degrees: int, signals: dict | None = None, flags: tuple = ()) -> None:
        width, height = size
        if degrees:  # the record keeps the boxes of the page as it lay before it was turned for reading
            before = (height, width) if degrees % 180 else size
            page = [[(text, box_before_turn(box, degrees, before)) for text, box in lines] for lines in page]
            width, height = before
        doc = make([block(lines) for lines in page])
        if signals is None:
            signals = {"ocr_page_turn_degrees": degrees} if degrees else {}
        doc.pages.append(Page(0, width, height, "image", "ocr", signals, flags=list(flags)))
        lines = [text for group in page for text, _ in group]
        expected = [line for line in lines if not any(line in paragraph for paragraph in GARDEN_PARAGRAPHS)]
        self.assertEqual([line for line in doc.text.split("\n") if line and line not in GARDEN_PARAGRAPHS], expected)
        for paragraph_text in GARDEN_PARAGRAPHS:
            self.assertIn(f"\n\n{paragraph_text}\n\n", doc.text)

    def test_the_scan_at_every_quarter_turn(self) -> None:
        for degrees in (0, 90, 180, 270):
            with self.subTest(degrees=degrees):
                self._check(GARDEN_SCAN, (595.44, 469.44), degrees)

    def test_the_photo_at_every_quarter_turn(self) -> None:
        for degrees in (0, 90, 180, 270):
            with self.subTest(degrees=degrees):
                self._check(GARDEN_PHOTO, (492.96, 408.96), degrees)

    def test_a_page_the_handwriting_route_read_turned(self) -> None:
        for degrees in (90, 180, 270):
            for printed in ({}, {"ocr_page_turn_degrees": (degrees + 180) % 360}):  # print can choose the opposite turn
                with self.subTest(degrees=degrees, printed=printed):
                    self._check(GARDEN_SCAN, (595.44, 469.44), degrees, {**printed, "hw_page_turn_degrees": degrees}, ("hw_page_turned",))

    def test_a_turn_the_handwriting_route_only_looked_at_changes_nothing(self) -> None:
        for degrees, printed in ((0, {}), (90, {"ocr_page_turn_degrees": 90})):
            with self.subTest(degrees=degrees):
                self._check(GARDEN_SCAN, (595.44, 469.44), degrees, {**printed, "hw_page_turn_degrees": 270})

    def test_a_turned_handwritten_page_leaves_the_printed_page_before_it_in_paragraphs(self) -> None:
        printed = paragraph(GARDEN, 100)
        size = (595.44, 841.92)
        written = [(f"שורה כתובה {i}", box_before_turn([60, 100 + 20 * i, 780, 112 + 20 * i], 90, size)) for i in range(4)]
        doc = make([*each(printed), *each(written, 1)], pages=2)
        doc.pages += [Page(0, *size, "T5", "ocr"), Page(1, *size, "T5", "ocr", {"hw_page_turn_degrees": 90}, flags=["hw_page_turned"])]
        self.assertIn(text_of(GARDEN), doc.text)


class HyphenTest(unittest.TestCase):
    def _two_lines(self, first: str, second: str, extra: list[str] = ()) -> str:
        first = "בסוף היום, כשכולם כבר הלכו, " + first
        second = second + " ליד החלון הגדול של האולם"
        lines = paragraph([GARDEN[0], first, second, GARDEN[2], "והנה סוף השורה."], 100)
        rest = [(t, [RIGHT - len(t) * CHAR, 300 + i * PITCH, RIGHT, 310 + i * PITCH]) for i, t in enumerate(extra)]
        return make(each(lines) + [block(rest)] * bool(rest)).text

    def test_a_hyphen_is_kept_when_in_doubt(self) -> None:
        text = self._two_lines("הם דיברו על המחש-", "בון הישן שעמד בפינה")
        self.assertIn("המחש-בון", text)

    def test_a_maqaf_is_never_dropped(self) -> None:
        text = self._two_lines("המנהל הראשי ראש־", "העיר הגיע אל הכפר")
        self.assertIn("ראש־העיר", text)

    def test_a_hyphen_is_dropped_when_the_word_is_written_whole_elsewhere(self) -> None:
        text = self._two_lines("הם דיברו על המחש-", "בון הישן שעמד בפינה", ["כל המחשבון הזה קטן מאוד"])
        self.assertIn("המחשבון הישן", text)

    def test_a_compound_with_a_hyphen_elsewhere_keeps_it(self) -> None:
        text = self._two_lines("הם דיברו על בית-", "ספר חדש שנפתח בעיר", ["בית-ספר", "ביתספר"])
        self.assertIn("בית-ספר חדש", text)

    def test_a_dash_between_spaces_is_not_a_hyphen(self) -> None:
        text = self._two_lines("הם דיברו על הבית ואחר כך -", "הלכו אל הנהר הרחב והארוך", ["כךהלכו"])
        self.assertIn("כך - הלכו", text)

    def test_a_mark_after_the_hyphen_keeps_it(self) -> None:
        text = self._two_lines("הם דיברו על המחש-\u200f", "בון הישן שעמד בפינה", ["כל המחשבון הזה קטן מאוד"])
        self.assertIn("-\u200fבון", text)

    def test_a_hyphen_after_a_point_is_a_hyphen(self) -> None:
        text = self._two_lines("הם דיברו על המַחְשְ-", "בון הישן שעמד בפינה")
        self.assertIn("המַחְשְ-בון הישן", text)

    def test_a_word_written_whole_elsewhere_may_be_pointed_there_or_here(self) -> None:
        for first, second, whole in (("המחש-", "בון", "הַמַּחְשְׁבּוֹן"), ("המַחְשְ-", "בּוֹן", "המחשבון")):
            with self.subTest(whole=whole):
                text = self._two_lines("הם דיברו על " + first, second + " הישן שעמד בפינה", [f"כל {whole} הזה קטן מאוד"])
                self.assertIn(first[:-1] + second + " הישן", text)

    def test_a_soft_hyphen_is_dropped(self) -> None:
        text = self._two_lines("הם דיברו על המחש\u00ad", "בון הישן שעמד בפינה")
        self.assertIn("המחשבון הישן", text)


class RecordTest(unittest.TestCase):
    def _doc(self, join: bool = True) -> Document:
        a = paragraph(GARDEN, 100)
        b = paragraph(EVENING, below(a), indent=3 * CHAR)
        return make(each(a + b), join=join)

    def test_the_record_is_the_same_before_and_after_the_views(self) -> None:
        doc = self._doc()
        before = doc.to_json()
        doc.text, doc.markdown, doc.to_docx()
        self.assertEqual(doc.to_json(), before)
        self.assertEqual(self._doc(join=False).to_json(), before)
        self.assertEqual(len(json.loads(before)["blocks"]), 8)

    def test_the_option_keeps_the_lines(self) -> None:
        # One block for the whole column: with the option every printed line stays a line.
        a = paragraph(GARDEN, 100)
        b = paragraph(EVENING, below(a), indent=3 * CHAR)
        doc = make([block(a + b)], join=False)
        self.assertEqual(doc.text, "\n".join(GARDEN + EVENING) + "\n")
        self.assertEqual(doc.markdown, "<!-- page 1 -->\n\n" + "  \n".join(GARDEN + EVENING) + "\n")
        self.assertEqual(len(re.findall(r"<w:br/>", parts(doc)["word/document.xml"])), 7)

    def test_markdown_has_the_paragraphs(self) -> None:
        self.assertEqual(self._doc().markdown, f"<!-- page 1 -->\n\n{text_of(GARDEN)}\n\n{text_of(EVENING)}\n")
        self.assertEqual(self._doc(join=False).markdown.count("  \n"), 0)

    def test_word_has_the_paragraphs(self) -> None:
        document = parts(self._doc())["word/document.xml"]
        self.assertEqual(len(re.findall(r"<w:p>", document)), 2)
        self.assertNotIn("<w:br/>", document)
        lines = parts(self._doc(join=False))["word/document.xml"]
        self.assertEqual(len(re.findall(r"<w:p>", lines)), 8)

    def test_a_line_with_a_low_box_is_not_spread_out(self) -> None:
        # A line with no tall or deep letter has a lower box; its letters are as wide as the others'.
        lines = paragraph(GARDEN, 100)
        text, box = lines[2]
        lines[2] = (text, [box[0], box[1] + 0.25 * HEIGHT, box[2], box[3] - 0.25 * HEIGHT])
        self.assertEqual(make(each(lines)).text, f"{text_of(GARDEN)}\n")

    def test_other_sources_are_left_as_they_are(self) -> None:
        a = paragraph(GARDEN, 100)
        doc = make([block(a, source="docx")])
        self.assertEqual(doc.text, "\n".join(GARDEN) + "\n")
        self.assertEqual(paragraphs(doc.blocks)[0][1], False)

    def test_a_text_layer_column_is_split_at_its_indents(self) -> None:
        # The PDF reader starts a block only at a wider gap: a column set apart by indents alone is one block.
        a = paragraph(GARDEN, 100)
        b = paragraph(EVENING, below(a), indent=3 * CHAR)
        c = paragraph(BAKERY, below(b), indent=3 * CHAR)
        doc = make([block(a + b + c, source="text_layer")])
        self.assertEqual(doc.text, f"{text_of(GARDEN)}\n\n{text_of(EVENING)}\n\n{text_of(BAKERY)}\n")

    def test_two_text_layer_columns_keep_their_order_and_paragraphs(self) -> None:
        right = paragraph(GARDEN, 100)
        right += paragraph(EVENING, below(right), indent=3 * CHAR)
        left = paragraph(BAKERY, 100, right=SECOND)
        left += paragraph(RIVER, below(left), right=SECOND, indent=3 * CHAR)
        doc = make([block(right, source="text_layer"), block(left, source="text_layer")])
        self.assertEqual(doc.text, "\n\n".join(text_of(p) for p in (GARDEN, EVENING, BAKERY, RIVER)) + "\n")

    ITEMS = [["• בדיקת הסולם הקצר לפני העלייה אל הגג בכל בוקר של יום", "ראשון"], ["• ניקוי המרזבים והרעפים בחלק הצפוני של הבית הישן ליד", "המרתף הגדול"]]

    def items(self, texts, source):
        """List items of two lines each; the second hangs under the first one's words."""
        lines, top = [], 100.0
        for first, second in texts:
            hang = 2 * CHAR if first.startswith("•") else 0.0
            lines += [(first, [RIGHT - WIDTH, top, RIGHT, top + HEIGHT]),
                      (second, [RIGHT - hang - len(second) * CHAR, top + PITCH, RIGHT - hang, top + PITCH + HEIGHT])]
            top += 2 * PITCH
        return make([block(lines, source=source)]).text

    def test_a_list_item_of_a_text_layer_needs_no_stop_to_be_joined(self) -> None:
        self.assertEqual(self.items(self.ITEMS, "text_layer"), "\n".join(text_of(item) for item in self.ITEMS) + "\n")
        self.assertEqual(self.items(self.ITEMS, "ocr").strip().split("\n"), [line for item in self.ITEMS for line in item])  # OCR: as before

    def test_nothing_is_joined_to_a_list_item_after_its_sentence_or_lead_in_ends(self) -> None:
        # Under such a line stands a new paragraph, or the first of some entries that have no marker.
        for end, joined in (("הישן.", False), ("הישן:", False), ("הישן ליד", True)):
            item = ["• ניקוי המרזבים והרעפים בחלק הצפוני של הבית " + end, "הסולם הקצר"]
            text = self.items([self.ITEMS[0], item], "text_layer")
            self.assertEqual(text_of(item) in text, joined, end)
            self.assertIn(text_of(self.ITEMS[0]), text)

    def test_a_list_item_is_joined_up_to_the_line_that_ends_a_sentence(self) -> None:
        lines = ["1. הגנן ינקה את המרזבים והרעפים בחלק הצפוני של הבית", "ואחר כך יחזיר את הסולם הקצר אל המחסן שבחצר האחורית.",
                 "השכן מן הכפר יביא שקית ירוקה עם מסמרים ורעפים חדשים", "לפני הגשם"]
        text = make([block(paragraph(lines, 100, ending=False), source="text_layer")]).text
        self.assertIn(text_of(lines[:2]) + "\n", text)
        self.assertNotIn(text_of(lines[1:3]), text)
        open_bracket = ["1. הגנן ינקה את המרזבים והרעפים של ועד הבית (להלן:", "הוועד) בחלק הצפוני של הבית הישן ואת הסולם הקצר שבו", "לפני הגשם"]
        text = make([block(paragraph(open_bracket, 100, ending=False), source="text_layer")]).text
        self.assertEqual(text, text_of(open_bracket) + "\n")

    def test_a_text_layer_line_that_cannot_end_there_goes_on(self) -> None:
        for end, joined in (("הישן של", True), ("ליד הבית,", True), ("(מול הבית", True), ("ליד הבית", False)):
            texts = [["הגנן עלה אל הגג עם סולם קצר ושקית ירוקה " + end, "השכן מן הכפר" + (")" if "(" in end else "")]]
            text = self.items([[EVENING[0], "הענן"], *texts], "text_layer")
            self.assertEqual(text_of(texts[0]) in text, joined, end)

    def test_a_line_with_several_numbers_goes_on_in_running_text(self) -> None:
        lines = ["הגנן מסר לוועד את רשימת הרעפים שהוחלפו. הסכומים היו", "בשנת 2019, 120 רעפים, בשנת 2020 עוד 85 רעפים וגם 14", "מרזבים, ולאחר מכן ירדה הכמות משנה לשנה עד שלא נותר",
                 "דבר לתקן בגג, והגנן חזר אל החצר ואל העצים שנטע שם", *GARDEN[:2], "לפני שנים רבות."]
        for source in ("text_layer", "ocr"):
            text = make([block(paragraph(lines, 100), source=source)]).text
            self.assertEqual(text_of(lines[:2]) in text, source == "text_layer")

    def test_rows_of_figures_are_not_joined_to_a_sentence_that_ended_or_to_few_lines(self) -> None:
        row = "2019 120 85 14 רעפים 2020 130 95 24 רעפים 2021 140 22."
        ended = [*GARDEN[:3], "הגנן מסר לוועד את רשימת הרעפים שהוחלפו השנה בגג הישן."]
        few = ["הגנן מסר לוועד, כמו בכל שנה, את רשימת הרעפים שהוחלפו", "בגג הישן ואת רשימת המסמרים, הסולמות והשקיות שנקנו"]
        for lines in (ended, few):
            text = make([block(paragraph([*lines, row], 100, ending=False), source="text_layer")]).text
            self.assertIn("\n" + row, text)

    def test_text_layer_lines_that_do_not_run_on_are_kept(self) -> None:
        verse = short_lines(["הגשם ירד", "על הגג הישן", "כל הלילה", "עד הבוקר"], 100)
        doc = make([block(verse, source="text_layer")])
        self.assertEqual(doc.text, "\n".join(t for t, _ in verse) + "\n")
        self.assertEqual(make([block(paragraph(GARDEN, 100), source="text_layer")], join=False).text, "\n".join(GARDEN) + "\n")

    def test_a_page_on_its_side_is_left_alone(self) -> None:
        # Lines that stand on end: taller than wide.
        lines = [(f"שורה {i}", [100 + i * PITCH, 100, 100 + i * PITCH + HEIGHT, 300]) for i in range(6)]
        doc = make(each(lines))
        self.assertEqual(doc.text, "\n".join(t for t, _ in lines) + "\n")

    def test_blocks_the_views_get_are_new(self) -> None:
        a = paragraph(GARDEN, 100)
        blocks = each(a)
        shown = paragraphs(blocks)
        self.assertEqual(len(shown), 1)
        self.assertTrue(shown[0][1])
        self.assertEqual(len(blocks), 4)
        self.assertEqual(blocks[0].text, GARDEN[0])

    def test_extract_takes_the_option(self) -> None:
        html = "<html><body><p>שלום עולם</p></body></html>".encode()
        self.assertTrue(heocr.extract(html)._join_paragraphs)
        self.assertFalse(heocr.extract(html, join_paragraphs=False)._join_paragraphs)
        self.assertEqual(heocr.extract(html).to_json(), heocr.extract(html, join_paragraphs=False).to_json())

    def test_the_command_line_names_the_option(self) -> None:
        self.assertTrue(_parser().parse_args(["x.png"]).join_paragraphs)
        self.assertFalse(_parser().parse_args(["x.png", "--no-join-paragraphs"]).join_paragraphs)


class DetachedMarkers(unittest.TestCase):
    @staticmethod
    def items(first="7.", second="8."):
        return [(first, [470, 20, 490, 30]), ("הגינה תיפתח בבוקר", [310, 20, 450, 30]),
                (second, [470, 40, 490, 50]), ("השער ייסגר בערב", [320, 40, 450, 50])]

    def test_same_printed_line_in_the_three_views_only(self):
        for first, second in [("7.", "8."), ("(1)", "(2)"), ("(א)", "(ב)"), ("ג.", "ד."), ("1.2.9", "1.2.10.")]:
            lines = self.items(first, second)
            for blocks in (each(lines), [block(lines)]):
                with self.subTest(first=first, count=len(blocks)):
                    doc, raw = make(blocks), make(blocks, join=False)
                    before = raw.to_json()
                    self.assertEqual(doc.text, f"{first} הגינה תיפתח בבוקר\n{second} השער ייסגר בערב\n")
                    for phrase in (first + " הגינה", second + " השער"):
                        self.assertIn(phrase, doc.markdown)
                        self.assertIn(phrase, parts(doc)["word/document.xml"])
                    self.assertEqual(doc.to_json(), before)
                    self.assertEqual(raw.text, "\n".join(text for text, _ in lines) + "\n")

    def test_never_infer_a_marker_or_join_different_lists(self):
        for pair in [("7.", "9."), ("7.", ""), ("7", "8"), ("(7)", "8."), ("1.2.3", "1.3.4"), ("א.", "ג.")]:
            with self.subTest(pair=pair):
                blocks = each(self.items(*pair))
                self.assertEqual(make(blocks).text, make(blocks, join=False).text)
        one = each(self.items()[:2])
        self.assertEqual(make(one).text, make(one, join=False).text)

    def test_other_rows_columns_and_sources_stay_apart(self):
        for case in ("above", "other edge", "votes", "contents", "typed", "row", "note", "second page", "number"):
            lines = self.items()
            if case == "above":
                lines[0] = ("7.", [470, 10, 490, 19])
            elif case == "other edge":
                lines[2] = ("8.", [454, 40, 469, 50])
            elif case == "votes":
                lines.append(("נגד ההצעה", [100, 20, 180, 30]))
            elif case == "contents":
                lines[1] = ("הגינה החדשה ..... 25", lines[1][1])
            elif case == "number":
                lines[1] = ("3. הגינה החדשה", lines[1][1])
            blocks = each(lines)
            if case == "typed":
                blocks[0].source = "text_layer"
            elif case == "row":
                blocks[1].flags.append("ocr_rows")
            elif case == "note":
                blocks[1].note_refs = [{"kind": "footnote", "id": "1", "offset": 2}]
            elif case == "second page":
                blocks[2].page = blocks[3].page = 1
            with self.subTest(case=case):
                self.assertEqual(make(blocks).text, make(blocks, join=False).text)


if __name__ == "__main__":
    unittest.main()
