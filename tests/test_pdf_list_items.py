import unittest

import heocr
from tests.synth.pdf import PdfPage, TextLine, make_pdf

RIGHT = 520


def _read(lines, **kw):
    data = make_pdf([PdfPage(lines=lines)])
    return heocr.extract(data, ocr=False, **kw), heocr.extract(data, ocr=False, document_roles=True)


class PdfListItemsTest(unittest.TestCase):
    def test_dotted_list_becomes_items_with_label_and_level(self):
        lines = [TextLine("דף תרגול מומצא", RIGHT, 760),
                 TextLine("1. הכנת סימוני מדף", RIGHT, 735),
                 TextLine("1.1. סימון קבוצה", RIGHT - 24, 710),
                 TextLine("1.2. בקרת תוצאה", RIGHT - 24, 685),
                 TextLine("2. סיכום הפעולה", RIGHT, 660)]
        doc, plain = _read(lines)
        items = [b for b in doc.blocks if b.kind == "list_item"]
        self.assertEqual([(b.label, b.level, b.text) for b in items],
                         [("1.", 0, "הכנת סימוני מדף"), ("1.1.", 1, "סימון קבוצה"),
                          ("1.2.", 1, "בקרת תוצאה"), ("2.", 0, "סיכום הפעולה")])
        self.assertEqual(doc.blocks[0].kind, "text")
        self.assertEqual(doc.text, plain.text)
        self.assertEqual(heocr.validate(doc.to_dict()), [])

    def test_markers_that_do_not_count_on_stay_text(self):
        lines = [TextLine("1. ראשון", RIGHT, 735), TextLine("3. שלישי", RIGHT, 710)]
        doc, _ = _read(lines)
        self.assertFalse([b for b in doc.blocks if b.kind == "list_item"])

    def test_single_number_line_and_years_are_not_a_list(self):
        lines = [TextLine("2024 דוח שנתי", RIGHT, 735), TextLine("2025 דוח נוסף", RIGHT, 710)]
        doc, _ = _read(lines)
        self.assertFalse([b for b in doc.blocks if b.kind == "list_item"])
        lines = [TextLine("1. אחד בלבד", RIGHT, 735), TextLine("טקסט רגיל אחריו", RIGHT, 710)]
        doc, _ = _read(lines)
        self.assertFalse([b for b in doc.blocks if b.kind == "list_item"])

    def test_hebrew_letter_markers(self):
        lines = [TextLine("א. ראשון", RIGHT, 735), TextLine("ב. שני", RIGHT, 710), TextLine("ג. שלישי", RIGHT, 685)]
        doc, _ = _read(lines)
        self.assertEqual([(b.label, b.text) for b in doc.blocks if b.kind == "list_item"],
                         [("א.", "ראשון"), ("ב.", "שני"), ("ג.", "שלישי")])

    def test_line_starting_with_final_letter_is_not_a_marker(self):
        lines = [TextLine("פסקה מומצאת של טקסט", RIGHT, 735), TextLine("ם. ועוד שורה בהמשך", RIGHT, 710)]
        doc, plain = _read(lines)
        self.assertFalse([b for b in doc.blocks if b.kind == "list_item"])
        self.assertIn("ם. ועוד שורה בהמשך", doc.text)
        self.assertEqual(doc.text, plain.text)


if __name__ == "__main__":
    unittest.main()
