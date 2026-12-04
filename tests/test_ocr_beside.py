"""Short entries beside the items of a wider column (heocr.ocr.beside). Text invented."""

import unittest

from heocr.ocr import beside
from heocr.ocr.tesseract import OcrLine, OcrWord

H = 20


def line(text, right, top, paragraph="1", *, gaps=(), height=H, word=40, space=10):
    """One line of a Hebrew page, its first word on the right; ``gaps`` are wider spaces before the words of these numbers."""
    words, x = [], right
    for i, part in enumerate(text.split()):
        x -= dict(gaps).get(i, 0)
        words.append(OcrWord(part, [x - word, top, x, top + height], 90.0))
        x -= word + space
    return OcrLine(text, [min(w.bbox[0] for w in words), top, right, top + height], [90.0] * len(words), (paragraph, "1"), words)


def texts(lines):
    return [item.text for item in lines]


BODY = [("1. שורה ראשונה של סעיף אחד בתקנות", "המשך של סעיף אחד עד סופו"), ("2. שורה ראשונה של סעיף שני בתקנות", "המשך של סעיף שני"),
        ("3. שורה ראשונה של סעיף שלישי בתקנות", "המשך של סעיף שלישי", "סוף של סעיף שלישי"), ("4. שורה ראשונה של סעיף רביעי כאן", "המשך של סעיף רביעי")]


def regulation(notes, *, shift=0, note_right=1000):
    """Sections in one wide column, and their short headings in the margin, which Tesseract read first."""
    body, heads, top = [], [], 100
    for n, (section, note) in enumerate(zip(BODY, notes)):
        if note:
            heads += [line(part, note_right, top + shift + 22 * k, "margin", height=16) for k, part in enumerate(note)]
        for text in section:
            body.append(line(text, 800, top, f"b{n}"))
            top += 26
        top += 14
    return heads, body


class BesideTest(unittest.TestCase):
    def test_headings_in_the_margin_come_before_their_sections(self):
        heads, body = regulation([("הגדרות",), ("תחולת", "התקנות"), None, ("ביטול",)])
        out = texts(beside.in_items([*heads, *body]))
        self.assertEqual(out, ["הגדרות", *BODY[0], "תחולת", "התקנות", *BODY[1], *BODY[2], "ביטול", *BODY[3]])

    def test_a_heading_is_a_paragraph_of_its_own(self):
        heads, body = regulation([("הגדרות",), ("תחולה",), None, ("ביטול",)])
        out = beside.in_items([*heads, *body])
        self.assertEqual(len({item.paragraph for item in out}), 7)

    def test_headings_with_a_figure_are_headings(self):
        heads, body = regulation([("תיקון תקנה 12",), None, ("תיקון תקנה 14",), None], note_right=1060)
        out = texts(beside.in_items([*heads, *body]))
        self.assertEqual(out, ["תיקון תקנה 12", *BODY[0], *BODY[1], "תיקון תקנה 14", *BODY[2], *BODY[3]])

    def one_heading(self, section="3."):
        rows = [line("שורה ראשונה של פתיח ארוך", 800, 100)] + [line("המשך של הפתיח הזה בעמוד", 800, 100 + 26 * k) for k in range(1, 8)]
        rows += [line(f"{section} שורה ראשונה של הסעיף", 800, 330)] + [line("המשך של הסעיף הזה בעמוד", 800, 330 + 26 * k) for k in range(1, 6)]
        return [line("תחילה", 1000, 330, "margin", height=16), *rows]

    def test_one_heading_is_enough_beside_a_numbered_section(self):
        out = texts(beside.in_items(self.one_heading()))
        self.assertEqual(out[7:10], ["המשך של הפתיח הזה בעמוד", "תחילה", "3. שורה ראשונה של הסעיף"])

    def test_one_heading_beside_anything_else_is_left_alone(self):
        self.assertIsNone(beside.in_items(self.one_heading("לכן")))

    def test_words_joined_by_the_number_check_do_not_stop_it(self):
        """The check leaves the line one confidence for each word that Tesseract read."""
        heads, body = regulation([("הגדרות",), ("תחולה",), None, ("ביטול",)])
        body[3].confidences.append(80.0)
        out = beside.in_items([*heads, *body])
        self.assertEqual(texts(out)[:4], ["הגדרות", *BODY[0], "תחולה"])

    def test_headings_on_the_far_side_come_after(self):
        heads, body = regulation([("הגדרות",), ("תחולה",), None, ("ביטול",)], note_right=420)
        out = texts(beside.in_items([*heads, *body]))
        self.assertEqual(out[:4], [*BODY[0], "הגדרות", BODY[1][0]])

    def test_amounts_read_into_the_middle_of_a_wrapped_label_come_after_it(self):
        """Tesseract read straight across: the amount and who pays it stand between the two lines of the label."""
        labels = [("1. העברת סכום מחשבון אחד", "לחשבון אחר", "4.10 השולח"), ("2. ביטול הוראה לפי בקשה", "של השולח", "2.35 המבקש"),
                  ("3. העתק של מסמך שאבד", "לאחר משלוח", "7.80 השולח"), ("4. בדיקה של הוראה ישנה", "מן הארכיון", "1.15 המבקש")]
        lines, top = [], 100
        for first, second, amount in labels:
            lines.append(line(f"{first} {amount}", 900, top, gaps=((len(first.split()), 150),)))
            lines.append(line(second, 900, top + 26))
            top += 70
        out = beside.in_items(lines)
        self.assertEqual(texts(out), [text for label in labels for text in label])
        self.assertEqual(sorted(w.text for item in out for w in item.words), sorted(w.text for item in lines for w in item.words))
        for item in out:
            self.assertEqual(len(item.words), len(item.confidences))

    def test_a_note_on_a_number_goes_with_the_piece_that_holds_it(self):
        whole = line("אחת שתיים 4.10", 900, 100)
        whole.number_readings, whole.numbers_replaced = [{"first": "410", "second": "4.10"}], 1
        first, second = beside._pieces(whole, [whole.words[:2], whole.words[2:]])
        self.assertEqual((first.text, first.number_readings, first.numbers_replaced), ("אחת שתיים", [], 0))
        self.assertEqual((second.text, second.number_readings, second.numbers_replaced), ("4.10", [{"first": "410", "second": "4.10"}], 1))

    def test_two_columns_of_text_are_left_alone(self):
        right = [line("מילים של טור ימני בעמוד", 900, 100 + 26 * k, "r") for k in range(16)]
        left = [line("מילים של טור שמאלי כאן" if k % 4 else "שורה קצרה", 500, 100 + 26 * k, "l") for k in range(16)]
        self.assertIsNone(beside.in_items([*right, *left]))

    def close_columns(self, shift):
        """Two columns of a periodical with little space between them. In some lines of the right one the first word stands apart."""
        right = [line("מלה ראשונה ואחריה עוד טקסט רץ", 1000, 100 + 30 * k, f"r{k // 5}", gaps={1: 40} if 3 <= k <= 6 else ()) for k in range(11)]
        left = [line("בטור השני רץ טקסט אחר לגמרי", 640, 100 + shift + 30 * k, f"l{k // 5}") for k in range(11)]
        return right + left

    def test_two_columns_close_together_are_no_wide_column(self):
        for shift in (0, 12):  # level with each other, and not
            with self.subTest(shift):
                self.assertIsNone(beside.in_items(self.close_columns(shift)))

    def test_rows_of_one_line_are_left_alone(self):
        """A plain table, or a form's fields: nothing wraps."""
        labels = [line(f"{n}. פריט מספר אחד ברשימה", 900, 100 + 40 * n, "r") for n in range(1, 9)]
        amounts = [line(f"{n}0.50", 400, 100 + 40 * n, "l") for n in range(1, 9)]
        self.assertIsNone(beside.in_items([*labels, *amounts]))

    def test_entries_beside_the_middle_of_paragraphs_are_left_alone(self):
        heads, body = regulation([("הערה",), ("הערה אחרת",), None, ("הערה שלישית",)], shift=26)
        self.assertIsNone(beside.in_items([*heads, *body]))

    def test_the_numbers_of_sections_stay_with_their_text(self):
        for numbers in (("4.1",), ("4.2",), ("4.3",), ("4.4",)), (("א.",), ("ב.",), ("ג.",), ("ד.",)):
            heads, body = regulation(numbers)
            self.assertIsNone(beside.in_items([*heads, *body]))
        heads, body = regulation([("הגדרות",), ("תחולה",), ("4.3",), ("ביטול",)])  # one number among headings changes nothing
        self.assertIsNotNone(beside.in_items([*heads, *body]))

    def test_a_page_number_is_no_entry(self):
        heads, body = regulation([("הגדרות",), None, None, None])
        foot = [line("עמוד מתוך קובץ של תקנות", 800, 460, "f"), line("248", 1000, 460, "n")]
        self.assertIsNone(beside.in_items([*heads, *body, *foot]))

    def test_a_page_in_order_stays_as_it_is(self):
        heads, body = regulation([("הגדרות",), ("תחולה",), None, ("ביטול",)])
        ordered = beside.in_items([*heads, *body])
        self.assertIsNone(beside.in_items(ordered))


if __name__ == "__main__":
    unittest.main()
