"""D3c: prose with a continuous printed counter at the left edge."""

import unittest
from unittest.mock import patch

import heocr
from heocr.pdf import reader
from tests.synth.pdf import PdfPage, TextLine, make_pdf


def read(page, *, margin=True, prose=True):
    with patch.object(reader, "_MARGIN_NUMBERS", margin), patch.object(reader, "_PROSE_TABLES", prose):
        return heocr.extract(make_pdf([page]), ocr=False)


def numbered(*, quote=True):
    lines = []
    for n in range(1, 19):
        y = 730 - 19 * n
        lines.append(TextLine(str(n), 65, y, size=10))
        if n in (4, 15):
            continue
        if quote and 7 <= n <= 11:
            lines.append(TextLine("הסירה הקטנה שטה לאטה לעבר האי הרחוק", 460, y))
        elif n == 14:
            lines.append(TextLine("המסע הסתיים כאן.", 495, y))
        else:
            text = "ביום בהיר אפשר לראות מן החוף את המגדל שעל ההר ואת הסירות העוגנות במפרץ"
            lines.append(TextLine(text, 83 + 6 * len(text) - 3 * text.count(" "), y))
    return PdfPage(lines)


class LineNumberTest(unittest.TestCase):
    def test_inline_detached_and_empty_lines(self):
        page = numbered(quote=False)
        doc = read(page)
        record = doc.pages[0]
        marks = record.signals["margin_line_numbers"]
        self.assertEqual([m["text"] for m in marks], list(map(str, range(1, 19))))
        self.assertTrue(all(m["bbox"][2] == 65 for m in marks))
        self.assertNotRegex(doc.text, r"\d")
        self.assertEqual(doc.text.count("המגדל"), 15)
        self.assertIn("המסע", doc.text)
        self.assertNotIn("coverage_mismatch", record.flags)
        coverage = record.coverage
        self.assertEqual(coverage["chars_in_margin"], 27)
        self.assertEqual(coverage["chars_total"], coverage["chars_read"])
        self.assertEqual(coverage["chars_in_lines"] + coverage["chars_in_margin"], coverage["chars_read"])
        self.assertEqual(heocr.validate(doc.to_dict()), [])

    def test_prose_beside_counter(self):
        page = numbered()
        before = read(page, margin=False, prose=False)
        self.assertTrue(any(b.kind == "table" for b in before.blocks))
        for margin in (False, True):
            with self.subTest(margin=margin):
                doc = read(page, margin=margin)
                self.assertFalse(any(b.kind == "table" for b in doc.blocks))
                self.assertEqual(doc.text.count("הסירה"), 5)
                self.assertEqual(doc.pages[0].coverage["chars_in_tables"], 0)
                self.assertEqual("margin_line_numbers" in doc.pages[0].signals, margin)
                self.assertEqual("18" in doc.text, not margin)

    def assert_unchanged(self, page):
        old = read(page, margin=False, prose=False).to_dict()
        new = read(page).to_dict()
        self.assertEqual(new["blocks"], old["blocks"])
        self.assertEqual(new["pages"], old["pages"])
        self.assertNotIn("margin_line_numbers", new["pages"][0]["signals"])

    def test_broken_sequence_and_punctuated_list(self):
        for suffix in ("", "."):
            page = numbered()
            for line in page.lines:
                if line.text.isdecimal():
                    line.text = line.text + suffix if suffix else ("42" if line.text == "9" else line.text)
            self.assert_unchanged(page)

    def test_numbered_verse_and_bill(self):
        for text in ("רוח קלה על המים", "סעיף לחיוב"):
            page = numbered()
            for line in page.lines:
                if not line.text.isdecimal():
                    line.text = text
            if text == "סעיף לחיוב":
                page.lines.extend(TextLine(f"{n * 3}.50", 240, 730 - 19 * n) for n in range(1, 19))
            self.assert_unchanged(page)

    def test_ruled_table_with_number_column_and_form(self):
        page = numbered()
        page.rules = [(40, y, 530, y) for y in range(380, 742, 19)]
        page.rules.extend((x, 380, x, 741) for x in (40, 76, 530))
        self.assertTrue(any(b.kind == "table" for b in read(page).blocks))
        self.assert_unchanged(page)
        form = numbered()
        form.rules = [(40, 500, 75, 500), (40, 530, 75, 530), (40, 500, 40, 530), (75, 500, 75, 530)]
        self.assert_unchanged(form)

    def test_right_hand_clause_labels_stay_with_the_text(self):
        page = numbered(quote=False)
        for line in page.lines:
            if line.text.isdecimal():
                line.x = 560
                line.text += "."
        self.assert_unchanged(page)

    def test_real_columns_with_sequential_ids(self):
        lines = []
        for n in range(1, 20):
            y = 700 - 22 * n
            lines += [TextLine(str(n), 65, y), TextLine("כחול בהיר", 230, y),
                      TextLine("מסגרת עץ", 420, y), TextLine(str(n * 12), 540, y)]
        page = PdfPage(lines)
        doc = read(page)
        self.assertTrue(any(b.kind == "table" for b in doc.blocks))
        self.assert_unchanged(page)

    def test_counter_corroborates_an_ocr_reading_only_at_its_own_position(self):
        from heocr.contract import Block, Page
        from heocr.pdf.line_numbers import ocr_body
        from heocr.pdf.lines import Atom

        page = Page(0, 600, 800, "T3", "ocr")
        groups = [[Atom("1", 60, 200, 65, 210, 10, 0)]]
        reading = {"status": "unverified", "mean_confidence": 81}
        hit = Block("text", "1", source="ocr", bbox=[61, 201, 64, 209], ocr=reading)
        other = Block("text", "1", source="ocr", bbox=[91, 201, 94, 209], ocr=reading)
        misread = Block("text", "7", source="ocr", bbox=hit.bbox, ocr=reading)
        self.assertEqual(ocr_body([hit, other, misread], page, groups), [other, misread])
        (saved,) = page.signals["margin_line_numbers"]
        self.assertEqual((saved["text"], saved["bbox"], saved["ocr"]), ("1", hit.bbox, reading))

    def test_counted_paragraph_at_the_bottom_is_still_body(self):
        from heocr.contract import Line, Page
        from heocr.pdf.document_roles import _role

        page = Page(0, 600, 800, "T1", "text_layer")
        line = Line("8. הספינה חזרה אל הנמל", [130, 710, 505, 723], "rtl")
        page.signals["margin_line_numbers"] = [{"text": "24", "bbox": [55, 711, 65, 721]}]
        self.assertEqual(_role(line, page, 100, 665), "body")
        line.bbox = [130, 738, 505, 751]
        self.assertEqual(_role(line, page, 100, 665), "footnote")

    def test_same_size_list_with_one_item_per_row(self):
        page = numbered()
        for n in (4, 15):
            page.lines.append(TextLine("פריט נוסף", 490, 730 - 19 * n))
        for line in page.lines:
            line.size = 12
        self.assert_unchanged(page)
