"""Headings from a PDF's own structure tags (invented text)."""

import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest

import heocr
from heocr.cli import main
from tests.synth.pdf import PdfPage, TextLine, make_pdf

BODY = ["השורה הראשונה של הפסקה המומצאת ארוכה למדי", "השורה השנייה של הפסקה ממשיכה את הטקסט כאן", "והשורה השלישית מסיימת אותו במקום הזה היום"]


def page(*lines):
    """Lines from the top of the page down: text, or (text, tag, size)."""
    out = []
    for i, item in enumerate(lines):
        text, tag, size = item if isinstance(item, tuple) else (item, ("P", 1000 + i), 12)
        out.append(TextLine(text, 520, 760 - 24 * i, size, tag=tag))
    return make_pdf([PdfPage(lines=out)])


class TaggedHeadings(unittest.TestCase):
    def read(self, data, **kw):
        doc = heocr.extract(data, ocr=False, **{"pdf_tagged_headings": True, **kw})
        self.assertEqual(heocr.validate(doc.to_dict()), [])
        return doc

    def headings(self, data, **kw):
        return [(b.level, b.text) for b in self.read(data, **kw).blocks if b.kind == "heading"]

    def test_heading_with_its_level(self):
        data = page(("מבוא מומצא", ("H1", 0), 16), *BODY, ("פרק משנה", ("H3", 1), 14), *BODY)
        self.assertEqual(self.headings(data), [(1, "מבוא מומצא"), (3, "פרק משנה")])  # a skipped level stays as the file has it

    def test_words_and_order_stay(self):
        data = page(("מבוא מומצא", ("H1", 0), 16), *BODY)
        on, off = self.read(data), self.read(data, pdf_tagged_headings=False)
        self.assertEqual(on.text, off.text)
        self.assertEqual("\n".join(b.text for b in on.blocks), "\n".join(b.text for b in off.blocks))
        self.assertEqual([b for b in off.blocks if b.kind == "heading"], [])
        self.assertIn("# מבוא מומצא", on.markdown)

    def test_off_by_default(self):
        doc = heocr.extract(page(("מבוא מומצא", ("H1", 0), 16), *BODY), ocr=False)
        self.assertEqual([b for b in doc.blocks if b.kind == "heading"], [])
        self.assertNotIn("pdf_tagged_headings", doc.options)

    def test_larger_line_without_a_heading_tag(self):
        self.assertEqual(self.headings(page(("מבוא מומצא", ("P", 0), 16), *BODY)), [])

    def test_tag_on_text_like_the_rest(self):
        self.assertEqual(self.headings(page(("מבוא מומצא", ("H1", 0), 12), *BODY)), [])

    def test_everything_tagged(self):
        lines = [(text, ("H1", i), 12) for i, text in enumerate(BODY + BODY)]
        self.assertEqual(self.headings(page(("הודעה מומצאת", ("H1", 9), 18), *lines)), [(1, "הודעה מומצאת")])

    def test_heading_over_two_lines(self):
        data = page(("כותרת מומצאת ארוכה", ("H2", 0), 16), ("שנמשכת לשורה נוספת", ("H2", 0), 16), *BODY)
        self.assertEqual(self.headings(data), [(2, "כותרת מומצאת ארוכה\nשנמשכת לשורה נוספת")])

    def test_paragraph_or_sentence_tagged_as_heading(self):
        four = [(f"{text} שוב", ("H2", 0), 16) for text in ("אחת", "שתיים", "שלוש", "ארבע")]
        self.assertEqual(self.headings(page(*four, *BODY)), [])
        self.assertEqual(self.headings(page((f"{BODY[0]}", ("H2", 0), 14), (f"{BODY[1]} {BODY[2]}.", ("H2", 0), 14), *BODY)), [])

    def test_empty_tag_and_tag_without_letters(self):
        self.assertEqual(self.headings(page((" ", ("H1", 0), 16), ("* * *", ("H1", 1), 16), ("12", ("H2", 2), 16), *BODY)), [])

    def test_tag_on_part_of_a_line(self):
        lines = [TextLine("כותרת", 520, 760, 16, tag=("H1", 0)), TextLine("והמשך השורה בפסקה", 460, 760, 12, tag=("P", 1))]
        lines += [TextLine(text, 520, 736 - 24 * i, 12, tag=("P", 2)) for i, text in enumerate(BODY)]
        self.assertEqual(self.headings(make_pdf([PdfPage(lines=lines)])), [])

    def test_list_item_stays_an_item(self):
        data = page(("1. סעיף ראשון מומצא", ("H1", 0), 16), ("2. סעיף שני מומצא", ("H1", 1), 16), *BODY)
        on, off = self.read(data), self.read(data, pdf_tagged_headings=False)
        items = [(b.label, b.text) for b in off.blocks if b.kind == "list_item"]
        self.assertEqual([(b.label, b.text) for b in on.blocks if b.kind == "list_item"], items)
        self.assertEqual(len(items), 2)

    def test_numbered_heading_alone(self):
        self.assertEqual(self.headings(page(("4. סיכום מומצא", ("H2", 0), 16), *BODY)), [(2, "4. סיכום מומצא")])

    def test_heading_nobody_can_see(self):
        body = [TextLine(text, 520, 700 - 24 * i, 12, tag=("P", 9)) for i, text in enumerate(BODY)]
        for colour, count in (((1, 1, 1), 0), ((.98, .98, 1), 0), ((0, .4, .7), 1), ((.6, .6, .6), 1)):
            title = TextLine("מבוא מומצא", 520, 740, 16, tag=("H1", 0), colour=colour)
            self.assertEqual(len(self.headings(make_pdf([PdfPage(lines=[title, *body])]))), count, colour)
        title = TextLine("מבוא מומצא", 520, 740, 16, tag=("H1", 0))
        covered = PdfPage(lines=[title, *body], fills=[(300, 730, 240, 30)])
        self.assertEqual(self.headings(make_pdf([covered])), [])

    def paged(self, titles, y, body_top=700):
        """A page for each title, at height ``y``, over the same body."""
        return make_pdf([PdfPage(lines=[TextLine(title, 520, y, 16, tag=("H2", 0)),
                                        *(TextLine(f"{text} {'אבגדה'[n]}", 520, body_top - 24 * i, 12, tag=("P", 1)) for i, text in enumerate(BODY))])
                         for n, title in enumerate(titles)])

    def test_tagged_running_header(self):
        titles = ["חדשות מומצאות", "תרבות מומצאת", "ספורט מומצא", "דעות מומצאות"]
        self.assertEqual(self.headings(self.paged(titles, 810)), [])
        self.assertEqual(len(self.headings(self.paged(titles[:2], 810))), 2)  # two pages show no habit
        self.assertEqual(len(self.headings(self.paged(titles, 750))), 4)  # chapters that start a page, below the margin

    def test_nearly_the_same_header_repeated(self):
        titles = ["ידיעון הכפר המומצא", "ידיעון הכפר  המומצא!", "ידיעון הכפר המומצאת", "ידיעון כפר המומצא"]
        for count, kept in ((4, 0), (3, 0), (2, 0), (1, 1)):  # one page alone shows no repeat
            self.assertEqual(len(self.headings(self.paged(titles[:count], 775))), kept, count)
        other = ["ידיעון הכפר המומצא", "תוכנית העבודה לשנה", "סיכום והמלצות"]
        self.assertEqual(len(self.headings(self.paged(other, 775))), 3)

    def test_page_top_headings_where_body_text_also_starts(self):
        titles = ["פרק מומצא", "פרק אחר", "פרק נוסף"]
        chapters = [PdfPage(lines=[TextLine(title, 520, 810, 16, tag=("H2", 0)), *(TextLine(text, 520, 780 - 24 * i, 12) for i, text in enumerate(BODY))]) for title in titles]
        plain = [PdfPage(lines=[TextLine(f"{text} {'אבג'[n]}", 520, 810 - 24 * i, 12) for i, text in enumerate(BODY)]) for n in range(3)]
        self.assertEqual(len(self.headings(make_pdf(chapters + plain))), 3)

    def test_words_that_are_no_heading(self):
        for text in ("זה משפט מומצא קצר.", "בואו אלינו היום!", "(נכון ליום מומצא)", "פרטים באתר www.example.org", "תרשים 3: נתונים מומצאים",
                     "מבוא מומצא ........ 7", "שם הממלא ______", "לכבוד", "בברכה,", "א.ג.נ.,", "חתימת המצהיר", "חובה למלא טופס זה",
                     "ולראיה באו הצדדים על החתום:", "חברה מומצאת (להלן: \"החברה\")",
                     "הערות יתקבלו עד ל-06/12/2031", "מאי 2031", "ה' באייר תשצ\"א", "הצדדים המומצאים הסכימו כדלקמן:",
                     "רשימת הפריטים המומצאים מתעדכנת מדי שנה לפי שלושה מרכיבים:"):
            with self.subTest(text):
                self.assertEqual(self.headings(page(*BODY, (text, ("H2", 0), 14), *BODY)), [])

    def test_address_of_a_letter(self):
        def letter(gap):
            lines = [TextLine("לכבוד", 520, 700, 12, tag=("P", 0)), TextLine("דנה כהן", 520, 683, 14, tag=("H2", 1)), TextLine("מנהלת הספרייה", 520, 683 - gap, 14, tag=("H2", 2)),
                     *(TextLine(text, 520, 600 - 24 * i, 12, tag=("P", 10 + i)) for i, text in enumerate(BODY))]
            return self.headings(make_pdf([PdfPage(lines=lines)]))
        self.assertEqual(letter(17), [])
        self.assertEqual(letter(45), [(2, "מנהלת הספרייה")])

    def test_words_that_start_like_a_date_or_a_body(self):
        for text in ("תשתיות", "תשבץ", "משרדים להשכרה", "חתימה על ההסכם", "אבני דרך 2031", "תעריפים מיום 01.01.2031 עד 31.12.2031"):
            with self.subTest(text):
                self.assertEqual(self.headings(page(*BODY, (text, ("H2", 0), 14), *BODY)), [(2, text)])

    def test_name_of_a_body_on_the_first_pages(self):
        def sheet(*top):
            return PdfPage(lines=[*(TextLine(text, 520, 740 - 34 * i, 24, tag=("H1", i)) for i, text in enumerate(top)),
                                  *(TextLine(text, 520, 560 - 24 * i, 12, tag=("P", 10 + i)) for i, text in enumerate(BODY))])
        self.assertEqual(self.headings(make_pdf([sheet("מועצה מקומית", "גן מומצא")])), [])
        self.assertEqual(self.headings(make_pdf([sheet("משרד הדמיון")])), [])
        self.assertEqual(self.headings(make_pdf([sheet("דוח שנתי מומצא"), sheet("סיכום"), sheet("משרד הדמיון")])),
                         [(1, "דוח שנתי מומצא"), (1, "סיכום"), (1, "משרד הדמיון")])  # later on, a chapter about it

    def test_small_print_on_a_cover(self):
        cover = PdfPage(lines=[TextLine("עיריית דמיון", 520, 740, 30, tag=("H1", 0)), TextLine("תכנית מומצאת", 520, 600, 24, tag=("H1", 1)),
                               TextLine("הוכן בידי דנה כהן", 520, 500, 16, tag=("H2", 2)), TextLine("כל הזכויות שמורות לעירייה המומצאת", 520, 300, 12, tag=("P", 3))])
        body = PdfPage(lines=[TextLine(text, 520, 700 - 24 * i, 12, tag=("P", i)) for i, text in enumerate(BODY)])
        self.assertEqual(self.headings(make_pdf([cover, *[body] * 4])), [(1, "תכנית מומצאת")])

    def test_label_of_a_blank(self):
        def form(rules, text="שעות הפתיחה:"):
            lines = [TextLine(text, 520, 700, 14, tag=("H2", 0)), *(TextLine(text, 520, 640 - 24 * i, 12, tag=("P", 1 + i)) for i, text in enumerate(BODY))]
            return make_pdf([PdfPage(lines=lines, rules=rules)])
        blank = [(150, 702, 400, 702)]
        self.assertEqual(self.headings(form(blank)), [])
        self.assertEqual(self.headings(form([])), [(2, "שעות הפתיחה:")])
        self.assertEqual(self.headings(form(blank, "שעות הפתיחה")), [(2, "שעות הפתיחה")])  # a line that adorns a title
        self.assertEqual(self.headings(form([(100, 690, 520, 690)])), [(2, "שעות הפתיחה:")])  # the top of a table

    def test_small_copy_over_other_text(self):
        lines = [TextLine("מבוא מומצא", 520, 700, 24, tag=("P", 1)), TextLine("מבוא מומצא", 510, 703, 15, tag=("H2", 2)),
                 *(TextLine(text, 520, 640 - 24 * i, 12, tag=("P", 10 + i)) for i, text in enumerate(BODY))]
        self.assertEqual(self.headings(make_pdf([PdfPage(lines=lines)])), [])
        self.assertEqual(self.headings(make_pdf([PdfPage(lines=lines[1:])])), [(2, "מבוא מומצא")])

    def test_call_in_a_title_s_letters(self):
        self.assertEqual(self.headings(page(("בואו אלינו היום!", ("H1", 0), 20), *BODY)), [(1, "בואו אלינו היום!")])

    def test_nothing_follows_on_the_page(self):
        lines = [("הודעה מומצאת", ("H1", 0), 20), *BODY, ("לחצו כאן", ("H2", 1), 14)]
        self.assertEqual(self.headings(page(*lines)), [(1, "הודעה מומצאת")])
        self.assertEqual(self.headings(page(*lines, *BODY)), [(1, "הודעה מומצאת"), (2, "לחצו כאן")])

    def test_names_under_titles(self):
        def article(title, name, tag):
            return PdfPage(lines=[TextLine(title, 520, 700, 20, tag=("P", 1)), TextLine(name, 520, 670, 15, tag=tag),
                                  *(TextLine(text, 520, 600 - 24 * i, 12, tag=("P", 10 + i)) for i, text in enumerate(BODY))])
        pages = [article("מסע מומצא", "דנה כהן", ("H2", 2)), article("סיפור אחר", "יוסי לוי", ("H2", 2))]
        self.assertEqual(self.headings(make_pdf(pages)), [])
        self.assertEqual(self.headings(make_pdf(pages[:1])), [(2, "דנה כהן")])  # one page alone shows no habit

    def test_section_names_in_a_banner(self):
        def sheet(name, title):
            return PdfPage(lines=[TextLine(name, 520, 750, 15, tag=("H4", 1)), TextLine(title, 520, 640, 30, tag=("H2", 2)),
                                  *(TextLine(text, 520, 560 - 24 * i, 12, tag=("P", 10 + i)) for i, text in enumerate(BODY))])
        data = make_pdf([sheet("מחקר", "ים מומצא"), sheet("קהילה", "גן מומצא"), sheet("בוגרים", "הר מומצא")])
        self.assertEqual(self.headings(data), [(2, "ים מומצא"), (2, "גן מומצא"), (2, "הר מומצא")])

    def test_greeting_in_several_tags(self):
        def lines(step):
            return make_pdf([PdfPage(lines=[*(TextLine(text, 520, 760 - 24 * i, 12, tag=("P", 10 + i)) for i, text in enumerate(BODY)),
                                            *(TextLine(text, 520, 660 - step * i, 15, tag=("H2", i)) for i, text in enumerate(("אגודה מומצאת", "ובריאות טובה", "צוות המרפאה"))),
                                            *(TextLine(text, 520, 500 - 24 * i, 12, tag=("P", 20 + i)) for i, text in enumerate(BODY))])])
        self.assertEqual(self.headings(lines(18)), [])
        self.assertEqual(len(self.headings(lines(45))), 3)

    def test_last_line_of_a_bold_paragraph(self):
        data = page(*BODY, ("משפט מודגש ארוך שנמשך על פני רוב הרוחב של העמוד המומצא", ("P", 5), 16), ("וגם על השורה הזו", ("H3", 1), 16), *BODY)
        self.assertEqual(self.headings(data), [])

    def test_untagged_file(self):
        self.assertEqual(self.headings(make_pdf([PdfPage(lines=[TextLine("מבוא", 520, 760, 16), TextLine(BODY[0], 520, 730)])])), [])

    def test_command_line_switch(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder, "a.pdf")
            path.write_bytes(page(("מבוא מומצא", ("H1", 0), 16), *BODY))
            for arguments, count in ((["--pdf-tagged-headings"], 1), ([], 0)):
                out = io.StringIO()
                with contextlib.redirect_stdout(out):
                    main([str(path), "--no-ocr", "--format", "json", *arguments])
                self.assertEqual(sum(b["kind"] == "heading" for b in json.loads(out.getvalue())["blocks"]), count)


if __name__ == "__main__":
    unittest.main()
