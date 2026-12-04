import unittest

from heocr.ocr.tesseract import OcrLine, OcrWord
from heocr.pdf.ocrrows import table_rows
from heocr.pdf.tables import Rule


def line(y, *items):
    words = [OcrWord(text, [x - 10, y, x + 10, y + 10], 95) for x, text in reversed(items)]
    return OcrLine(" ".join(word.text for word in words),
                   [min(w.bbox[0] for w in words), y, max(w.bbox[2] for w in words), y + 10], words=words)


def cell_text(table):
    return [[" ".join(piece.text for piece in cell) for cell in row] for row in table.rows]


class WrappedTableHeaderTest(unittest.TestCase):
    def test_section_title_stays_outside_complete_column_names(self):
        title = line(2, (200, "תשלומים"))
        title.bbox[3] = title.words[0].bbox[3] = 18
        headings = line(32, (50, "סכום"), (125, "כמות"), (200, "תיאור"))
        body = [line(50 + i * 19, (50, str(410 + i)), (125, str(10 + i)), (200, str(90 + i))) for i in range(4)]
        (table,) = table_rows([title, headings, *body], 1, True)
        self.assertEqual(cell_text(table)[0], ["תיאור", "כמות", "סכום"])
        self.assertNotIn(title, table.lines)

    def test_names_wrap_at_different_heights_above_a_ruled_row(self):
        lines = [line(5, (50, "משך")), line(19, (50, "הפעילות"), (125, "מספר")),
                 line(33, (50, "בשנים"), (125, "הימים"), (200, "תקציב")),
                 line(52, (50, "3"), (125, "120"), (200, "5200")), line(71, (125, "פעילים"))]
        tables = table_rows(lines, 1, True, rulings=lambda: ([Rule(47, 30, 224), Rule(86, 30, 224)], []))
        self.assertEqual(len(tables), 1)
        self.assertEqual(cell_text(tables[0]), [["תקציב", "מספר הימים", "משך הפעילות בשנים"],
                                                ["5200", "120 פעילים", "3"]])
        self.assertEqual(tables[0].lines, lines)

    def test_group_heading_precedes_the_names_under_it_without_rules(self):
        lines = [line(-4, (162.5, "תכנון")), line(10, (162.5, "שנתי")), line(28, (50, "יתרת"), (200, "סעיף")),
                 line(42, (50, "התקציב"), (125, "הוצאות"), (200, "שירות"))]
        lines += [line(60 + i * 19, (50, str(394 + i)), (125, str(41 + i)), (200, str(90 + i))) for i in range(3)]
        tables = table_rows(lines, 1, True)
        self.assertEqual(len(tables), 1)
        self.assertEqual(cell_text(tables[0])[:2], [["תכנון שנתי", ""], ["סעיף שירות", "הוצאות", "יתרת התקציב"]])
        self.assertEqual(tables[0].spans, {(0, 0): 2})

    def test_two_prose_columns_are_not_column_names(self):
        lines = [line(10, (50, "מדיניות"), (200, "תפעול")), line(24, (50, "עירונית"), (200, "המועדון"))]
        for i in range(5):
            lines += [line(44 + 16 * i, *((10 + 21 * n, "מלל") for n in range(6))),
                      line(44 + 16 * i, *((162 + 21 * n, "המשך") for n in range(6)))]
        self.assertFalse(table_rows(lines, 1, True))

    def test_a_blank_body_cell_cannot_merge_two_separate_names(self):
        lines = [line(12, (180, "אישור")),
                 line(28, (40, "משך"), (85, "יתרה"), (180, "מנהל"), (310, "הוצאות")),
                 line(48, (40, "310"), (180, "9"), (310, "2980"))]
        self.assertFalse(table_rows(lines, 1, True, rulings=lambda: ([Rule(43, 24, 330), Rule(65, 24, 330)], [])))

    def test_form_rows_with_amount_labels_are_not_wrapped_cells(self):
        lines = [line(19, (65, "תאריך"), (185, "סימון"), (305, "ערך")),
                 line(33, (65, "בדיקה"), (185, "רישום"), (305, "מאומת"), (425, "שדה"))]
        for i in range(17):
            lines.append(line(52 + 14 * i, (54, "נרשם"), (76, "14/06/2026"),
                              (174, "נבדק"), (196, "[X]"), (284, "חיוב"), (305, f"{800 + i}.50"),
                              (326, "₪"), (414, "פריט"), (436, f"{i + 1:02}")))
        for top, bottom in ((47, 84), (63, 79)):
            with self.subTest(top=top, bottom=bottom):
                rules = [Rule(top, 30, 455), Rule(bottom, 30, 455)]
                self.assertFalse(table_rows(lines, 1, True, rulings=lambda: (rules, [])))
