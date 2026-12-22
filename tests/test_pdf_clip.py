"""Text and table lines that a PDF's clipping paths hide (invented text)."""

import unittest

import heocr
from tests.synth.pdf import PdfPage, TextLine, make_pdf

PAPER = (0, 100, 595, 700)  # what each page shows: y from 100 to 800


def grid(top, rows, step=30, xs=(100, 250, 350, 500)):
    """The lines of a grid with ``rows`` rows from ``top`` down."""
    bottom = top - rows * step
    return [(xs[0], top - i * step, xs[-1], top - i * step) for i in range(rows + 1)] + [(x, top, x, bottom) for x in xs]


def words(top, rows, step=30, clip=None):
    """A question and an answer in each row."""
    out = []
    for i, name in enumerate(rows):
        y = top - i * step - 20
        out += [TextLine(name, 490, y, clip=clip), TextLine("כן", 340, y, clip=clip)]
    return out


class ClippedOff(unittest.TestCase):
    def read(self, *pages, **kw):
        doc = heocr.extract(make_pdf(list(pages)), ocr=False, **kw)
        self.assertEqual(heocr.validate(doc.to_dict()), [])
        return doc

    def tables(self, doc):
        return [[[cell.text for cell in row] for row in b.cells] for b in doc.blocks if b.kind == "table"]

    def test_hidden_line_is_not_read(self):
        doc = self.read(PdfPage(lines=[TextLine("שורה גלויה לעין", 520, 700, clip=PAPER), TextLine("שורה נסתרת", 520, 60, clip=PAPER)]))
        self.assertEqual(doc.text.strip(), "שורה גלויה לעין")
        self.assertIn("text_clipped_off", doc.pages[0].flags)
        (entry,) = [u for u in doc.unread if u.reason == "text_clipped_off"]
        self.assertEqual((entry.page, entry.detail.split()[0]), (0, "9"))

    def test_line_cut_in_part_is_read(self):
        for y in (96, 104):  # the clip's edge, at 100, runs through the first
            doc = self.read(PdfPage(lines=[TextLine("שורה בקצה הדף", 520, y, clip=PAPER)]))
            self.assertEqual(doc.text.strip(), "שורה בקצה הדף")
            self.assertNotIn("text_clipped_off", doc.pages[0].flags)

    def shown(self, clip, y=60, **page):
        """What is read of a line at height ``y`` under a clipping, beside a line without one."""
        doc = self.read(PdfPage(lines=[TextLine("שורה גלויה", 520, 700), TextLine("שורה בחיתוך", 520, y, clip=clip)], **page))
        return "שורה בחיתוך" in doc.text

    def test_nested_clips(self):
        outer = "0 40 595 760 re W n "
        self.assertFalse(self.shown(outer + "0 100 595 700 re W n"))
        self.assertTrue(self.shown(outer + "0 50 595 700 re W n"))
        self.assertFalse(self.shown("0 50 595 40 re W n 0 600 595 40 re W n"))  # two that share nothing

    def test_clipping_not_known(self):
        self.assertTrue(self.shown("W n"))  # no path
        self.assertTrue(self.shown("50 650 0 0 re W n"))
        self.assertTrue(self.shown("50 650 m W n"))
        self.assertTrue(self.shown("50 650 m 450 650 l W n"))
        self.assertFalse(self.shown("50 650 0 0 re W n 0 100 595 700 re W n"))  # the other path still counts

    def test_clip_set_by_letters(self):
        letters = "BT 7 Tr /F1 60 Tf 1 0 0 1 100 600 Tm <0102> Tj ET"
        self.assertTrue(self.shown(letters))
        self.assertFalse(self.shown("0 100 595 700 re W n " + letters))

    def test_rotated_page(self):
        for rotate in (0, 90, 180, 270):  # the page's flag: an upside-down page is not read as Hebrew lines
            lines = [TextLine("שורה גלויה", 520, 700), TextLine("שורה בחיתוך", 520, 400, clip=PAPER)]
            doc = self.read(PdfPage(lines=lines, rotate=rotate))
            self.assertNotIn("text_clipped_off", doc.pages[0].flags, rotate)
            doc = self.read(PdfPage(lines=[*lines, TextLine("שורה נסתרת", 520, 60, clip=PAPER)], rotate=rotate))
            self.assertEqual([u.detail.split()[0] for u in doc.unread if u.reason == "text_clipped_off"], ["9"], rotate)

    def test_hidden_spaces_are_not_reported(self):
        doc = self.read(PdfPage(lines=[TextLine("שורה גלויה", 520, 700), TextLine("  ", 520, 60, clip=PAPER)]))
        self.assertEqual((doc.pages[0].flags, doc.unread), ([], []))

    def test_no_table_from_hidden_lines(self):
        page = PdfPage(lines=[TextLine("שורה גלויה לעין", 520, 700), *words(90, ["שאלה א", "שאלה ב"], clip=PAPER)], rules=grid(90, 2), rules_clip=PAPER)
        self.assertEqual(self.tables(self.read(page)), [])

    def long_page(self, shift):
        """One long page drawn whole, moved up by ``shift``: each PDF page shows its own part."""
        rows = ["שאלה ראשונה", "שאלה שנייה", "שאלה שלישית", "שאלה רביעית", "שאלה חמישית", "שאלה שישית"]
        top = 185 + shift  # the page's edge runs through the third row, under its text
        return PdfPage(lines=words(top, rows, clip=PAPER), rules=grid(top, 6), rules_clip=PAPER)

    def test_table_cut_by_the_clip_keeps_its_rows(self):
        first, second = self.tables(self.read(self.long_page(0), self.long_page(700)))
        self.assertEqual([row[0] for row in first], ["שאלה ראשונה", "שאלה שנייה", "שאלה שלישית"])
        self.assertEqual([row[0] for row in second if any(row)], ["שאלה רביעית", "שאלה חמישית", "שאלה שישית"])

    def test_hidden_tables_are_not_joined(self):
        visible = [TextLine("עמוד עם טקסט גלוי בלבד", 520, 500)]
        pages = [PdfPage(lines=[*visible, *words(95, ["שאלה א", "שאלה ב"], clip=PAPER)], rules=grid(95, 2), rules_clip=PAPER),
                 PdfPage(lines=[*visible, *words(862, ["שאלה ג", "שאלה ד"], clip=PAPER)], rules=grid(862, 2), rules_clip=PAPER)]
        doc = self.read(*pages, join_tables=True)
        self.assertEqual([b.checks for b in doc.blocks if (b.checks or {}).get("table_continuation")], [])
        self.assertEqual(self.tables(doc), [])


if __name__ == "__main__":
    unittest.main()
