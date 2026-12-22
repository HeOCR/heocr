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
        doc = heocr.extract(data, ocr=False, **kw)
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

    def test_untagged_file(self):
        self.assertEqual(self.headings(make_pdf([PdfPage(lines=[TextLine("מבוא", 520, 760, 16), TextLine(BODY[0], 520, 730)])])), [])

    def test_command_line_switch(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder, "a.pdf")
            path.write_bytes(page(("מבוא מומצא", ("H1", 0), 16), *BODY))
            for arguments, count in (([], 1), (["--no-pdf-tagged-headings"], 0)):
                out = io.StringIO()
                with contextlib.redirect_stdout(out):
                    main([str(path), "--no-ocr", "--format", "json", *arguments])
                self.assertEqual(sum(b["kind"] == "heading" for b in json.loads(out.getvalue())["blocks"]), count)


if __name__ == "__main__":
    unittest.main()
