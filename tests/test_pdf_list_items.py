import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import heocr
from heocr import cli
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


def _page(*rows, top=760, pitch=16):
    """One page of ``(text, start edge)`` or plain text rows, a line each."""
    rows = [row if isinstance(row, tuple) else (row, RIGHT) for row in rows]
    return PdfPage(lines=[TextLine(text, edge, top - pitch * n) for n, (text, edge) in enumerate(rows)])


class PdfWideListsTest(unittest.TestCase):
    def items(self, *pages, **kw):
        data = make_pdf(list(pages))
        doc = heocr.extract(data, ocr=False, **kw)
        old = heocr.extract(data, ocr=False, pdf_wide_lists=False)
        self.assertEqual(doc.text, old.text)
        self.assertEqual(heocr.validate(doc.to_dict()), [])
        return [(b.label, b.text) for b in doc.blocks if b.kind == "list_item"]

    def test_bullets_are_items(self):
        page = _page("רשימת ציוד לטיול המומצא", "• בקבוק מים גדול", "• כובע רחב שוליים", "• מפה מקופלת")
        self.assertEqual(self.items(page), [("•", "בקבוק מים גדול"), ("•", "כובע רחב שוליים"), ("•", "מפה מקופלת")])
        self.assertEqual(self.items(page, pdf_wide_lists=False), [])

    def test_dashes_and_bullets_without_words_are_not(self):
        self.assertEqual(self.items(_page("- דנה המומצאת", "- רון הבדוי", "• 12", "* הערה בדויה")), [])

    def test_a_stray_number_does_not_hide_the_list(self):
        page = _page("7. שורה בודדת", "1. לפתוח את הארגז", "2. לספור את הברגים", "3. לסגור את הארגז")
        self.assertEqual([label for label, _ in self.items(page)], ["1.", "2.", "3."])
        self.assertEqual(self.items(page, pdf_wide_lists=False), [])

    def test_letters_inside_numbers_and_in_parentheses(self):
        # make_pdf draws the characters as given; a real right-to-left line holds its brackets mirrored.
        page = _page("1. חלק ראשון", (")א( פרט אחד", RIGHT - 24), (")ב( פרט שני", RIGHT - 24), "2. חלק שני")
        self.assertEqual([label for label, _ in self.items(page)], ["1.", "(א)", "(ב)", "2."])

    def test_letters_go_on_as_numerals(self):
        page = _page("ט. סעיף תשיעי", "י. סעיף עשירי", "יא. סעיף נוסף", "יב. סעיף אחרון")
        self.assertEqual([label for label, _ in self.items(page)], ["ט.", "י.", "יא.", "יב."])

    def test_a_list_goes_on_over_the_page(self):
        pages = _page("1. לקרוא את ההוראות", "2. למדוד את הקיר"), _page("3. לסמן את הקיר")
        self.assertEqual([label for label, _ in self.items(*pages)], ["1.", "2.", "3."])

    def test_numbered_headings_with_text_between_are_not_a_list(self):
        section = ["שורה מומצאת של טקסט רגיל בפסקה"] * 4
        self.assertEqual(self.items(_page("1. פתיחה", *section, "2. המשך", *section, "3. סיום")), [])

    def test_contents_with_dot_leaders_are_not_a_list(self):
        self.assertEqual(self.items(_page("1. פתיחה ........ 3", "2. המשך ........ 7", "3. סיום ........ 9")), [])

    def test_dates_and_numbers_at_another_edge_are_not_a_list(self):
        self.assertEqual(self.items(_page("12.5.2031 פגישה בדויה", "13.5.2031 פגישה נוספת")), [])
        self.assertEqual(self.items(_page("1. שורה אחת", ("2. שורה במקום אחר", RIGHT - 90))), [])

    def test_rtl_markers_with_an_open_parenthesis_count_on(self):
        # The printed parentheses are mirrored by the native line builder.
        for a, b in (("1", "2"), ("א", "ב")):
            with self.subTest(first=a):
                page = _page(f"{a}) קופסה כחולה", f"{b}) קופסה ירוקה")
                self.assertEqual(self.items(page), [(a + "(", "קופסה כחולה"), (b + "(", "קופסה ירוקה")])
                self.assertEqual(self.items(page, pdf_wide_lists=False), [])

    def test_medium_square_bullets(self):
        page = _page("◼ מפתח קטן", "◼ מנעול חדש")
        self.assertEqual(self.items(page), [("◼", "מפתח קטן"), ("◼", "מנעול חדש")])
        self.assertEqual(self.items(page, pdf_wide_lists=False), [])

    def test_hanging_numbered_records_with_short_lines(self):
        rows = ["1. המחסן המזרחי ובו ציוד רב לעבודה בגינה",
                ("סוג הציוד", RIGHT - 24), ("כלי גינה", RIGHT - 24), ("יעד המשלוח", RIGHT - 24)]
        page = _page(*rows, top=760)
        page.lines.extend(_page("2. המחסן המערבי ובו ציוד רב לעבודה בגינה",
                                ("ארגזים", RIGHT - 24), ("צבע כחול", RIGHT - 24),
                                ("מועד המשלוח", RIGHT - 24), top=660).lines)
        self.assertEqual(self.items(page), [
            ("1.", "המחסן המזרחי ובו ציוד רב לעבודה בגינה\nסוג הציוד\nכלי גינה\nיעד המשלוח"),
            ("2.", "המחסן המערבי ובו ציוד רב לעבודה בגינה\nארגזים\nצבע כחול\nמועד המשלוח"),
        ])

    def test_marker_lookalikes_stay_text(self):
        for rows in [
            ("2031 הייתה שנה גשומה", "2032 הייתה שנה קרה"),
            ("12 פרחים צמחו בגינה", "13 עצים ניטעו בחורשה"),
            ("– האם ירד גשם", "– השמש זרחה"),
            ("12.04.2031 יום טיול", "13.04.2031 יום חופשי"),
            ("לפי סעיף 1) אפשר לצאת", "לפי סעיף 2) אפשר לחזור"),
            ("1) כתובת בלבד", "3) כותרת אחרת"),
            ("1) שורה אחת", ("2) שורה בהזחה שונה", RIGHT - 50)),
            ("1) שורה אחת", "2. סימון אחר"),
        ]:
            with self.subTest(rows=rows):
                self.assertEqual(self.items(_page(*rows)), [])

    def test_unlabelled_small_print_below_the_body_is_not_a_list(self):
        page = _page("בגינה גדלו עצים רבים", "הפירות נאספו בסלים", "הסלים נשלחו לשוק")
        page.lines.extend([TextLine("1) הנתון כולל גם שקדים", RIGHT, 160, size=9),
                           TextLine("2) הקטיף נערך בסתיו", RIGHT, 148, size=9)])
        self.assertEqual(self.items(page), [])

    def test_tables_and_footnotes_do_not_form_a_sequence(self):
        from heocr.contract import Block, Line
        from heocr.pdf.list_items import mark
        from types import SimpleNamespace

        for kind, role in (("table", "body"), ("text", "footnote")):
            blocks = []
            for i, t in enumerate(("1( קופסה כחולה", "2( קופסה ירוקה", "◼ מנעול חדש")):
                box = [100, 50 + 16 * i, 300, 62 + 16 * i]
                blocks.append(Block(kind=kind, role=role, text=t, lines=[Line(t, box, "rtl")],
                                    page=0, bbox=box, source="text_layer", direction="rtl"))
            self.assertFalse(mark(SimpleNamespace(blocks=blocks, _plain_blocks=None)))

    def test_the_command_line_has_the_switch(self):
        for arguments, count in (([], 2), (["--no-pdf-wide-lists"], 0)):
            with self.subTest(arguments), tempfile.TemporaryDirectory() as folder:
                source = Path(folder, "a.pdf")
                source.write_bytes(make_pdf([_page("• מים קרים", "• לחם טרי")]))
                with patch("sys.stdout", new_callable=io.StringIO) as out:
                    cli.main([str(source), "--no-ocr", "--format", "json", *arguments])
                self.assertEqual(sum(b["kind"] == "list_item" for b in json.loads(out.getvalue())["blocks"]), count)


if __name__ == "__main__":
    unittest.main()
