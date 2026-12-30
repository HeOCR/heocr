"""Centred, underlined native titles on invented pages."""

import unittest

import heocr
from tests.synth.pdf import PdfPage, TextLine, make_pdf


_TITLE = "תכנית לשיקום הגינה הציבורית"
_BODY = ["בשנה הבאה יוקם בגינה שביל חדש להולכי רגל ובצדו יוצבו ספסלים",
         "לאורך השביל יישתלו עצים שייתנו צל בעונת הקיץ לכל העוברים בגינה"]


def page(*titles, shift=0, short=0, body=True, side=False, rules_as="stroke"):
    lines, rules = [], []
    for i, text in enumerate(titles):
        width = sum(3 if c == " " else 6 for c in text)
        right, y = 300 + shift + width / 2, 680 - 15 * i
        lines.append(TextLine(text, right, y))
        rules.append((right - width + short, y - 1, right, y - 1))
    if side:
        lines.append(TextLine("הערה", 545, 680))
    if body:
        lines.extend(TextLine(t, 535, y - 24 - j * 18) for j, t in enumerate(_BODY))
    return PdfPage(width=600, lines=lines, rules=rules, rules_as=rules_as)


class CentredTitles(unittest.TestCase):
    def read(self, *pages, **kw):
        doc = heocr.extract(make_pdf(list(pages)), ocr=False, **kw)
        self.assertEqual(heocr.validate(doc.to_dict()), [])
        return doc

    def test_title_has_its_own_block_and_plain_text_is_unchanged(self):
        for style in ("stroke", "rects"):
            with self.subTest(style=style):
                sheet = page(_TITLE, rules_as=style)
                doc = self.read(sheet)
                off = self.read(sheet, document_roles=False)
                headings = [b for b in doc.blocks if b.kind == "heading"]
                self.assertEqual([(b.text, b.level) for b in headings], [(_TITLE, 1)])
                self.assertIn("pdf_centred_title", headings[0].flags)
                self.assertIn("# " + _TITLE, doc.markdown)
                self.assertEqual(doc.text, off.text)
                self.assertFalse(any(b.kind == "heading" for b in off.blocks))

    def test_wrapped_title_is_one_heading(self):
        second = "לקראת פתיחת השנה"
        doc = self.read(page(_TITLE, second))
        self.assertEqual([b.text for b in doc.blocks if b.kind == "heading"], [_TITLE + "\n" + second])

    def test_short_final_word_stays_with_the_title(self):
        second = "העירוני"
        doc = self.read(page(_TITLE, second))
        self.assertEqual([b.text for b in doc.blocks if b.kind == "heading"], [_TITLE + "\n" + second])

    def test_centred_date_is_not_the_end_of_the_title(self):
        doc = self.read(page(_TITLE, "12/12/2030"))
        self.assertEqual([b.text for b in doc.blocks if b.kind == "heading"], [_TITLE])

    def test_ambiguous_lines_remain_body(self):
        for sheet in [page(_TITLE, short=50), page(_TITLE, shift=80), page(_TITLE, side=True),
                      page(_TITLE, body=False), page("שם המבקש וחתימה:"), page("חתימת המבקש"),
                      page("בשעה 16:00 באולם המועצה"), page("טופס בקשה לאישור עבודה"),
                      page("1. " + _TITLE), page("השביל הארוך בגינה הושלם."),
                      page("תרשים 3 הגינה העירונית"), page("מידע נוסף באתר example.org")]:
            with self.subTest(text=sheet.lines[0].text):
                self.assertFalse(any(b.kind == "heading" for b in self.read(sheet).blocks))

    def test_close_centred_line_above_is_not_left_behind(self):
        sheet = page(_TITLE)
        sheet.lines.insert(0, TextLine(_TITLE, sheet.lines[0].x, 698))
        self.assertFalse(any(b.kind == "heading" for b in self.read(sheet).blocks))

    def test_explicit_structure_keeps_its_level(self):
        sheet = page(_TITLE)
        sheet.lines[0].tag = ("H3", 0)
        sheet.lines[0].size = 16
        sheet.lines[0].x = 300 + (sheet.lines[0].x - 300) * 4 / 3
        sheet.rules = [(600 - sheet.lines[0].x, 679, sheet.lines[0].x, 679)]
        doc = self.read(sheet, pdf_tagged_headings=True)
        self.assertEqual([(b.text, b.level) for b in doc.blocks if b.kind == "heading"], [(_TITLE, 3)])

    def test_repeated_line_is_not_a_title(self):
        doc = self.read(page(_TITLE), page(_TITLE))
        self.assertFalse(any(b.kind == "heading" for b in doc.blocks))
