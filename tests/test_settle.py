"""What a line model's reading takes over from Tesseract's reading of the same line (``heocr.ocr.settle``)."""
from __future__ import annotations

import unittest

from heocr.ocr.settle import settle


class SettleTest(unittest.TestCase):
    def check(self, *cases):
        for read, first, right in cases:
            with self.subTest(read):
                self.assertEqual(settle(read, first), right)

    def test_a_zero_at_the_edge_of_a_hebrew_word_is_a_samekh(self):
        self.check(("0ך הכול: 310.50 ₪", "סך הכול: 310.50 ₪", "סך הכול: 310.50 ₪"), ('0ה"כ', "סהכ", 'סה"כ'), ("טופ0: 81", "טופן: 81", "טופס: 81"),
                   ('עו"0 האזור', "עוז האזור", 'עו"ס האזור'), ("מoגרת", "מחגרת", "מסגרת"),
                   ("יורד ל0 בלילה", "יורד ל0 בלילה", "יורד ל0 בלילה"), ("יורד מ0", "יורד מס", "יורד מס"), ("גדל ב0.5", "גדל ב0.5", "גדל ב0.5"),
                   ("ב2030", "ב2030", "ב2030"), ("דגם X0ב", "דגם X0ב", "דגם X0ב"), ("0פרחים", "פרחים", "פרחים"))

    def test_a_space_comes_back_where_something_ends(self):
        self.check(("Via Roma 14,00184", "Via Roma 14, 00184", "Via Roma 14, 00184"), ("דף A5,90 גרם", "דף A5, 90 גרם", "דף A5, 90 גרם"),
                   ("7.Close the door", "7. Close the door", "7. Close the door"), ("קו31", "קו 31", "קו 31"), ("חיפה|04-5550123", "חיפה | 04-5550123", "חיפה | 04-5550123"),
                   ("המסמכיםהנדרשים", "המסמכים הנדרשים", "המסמכים הנדרשים"))

    def test_a_number_stays_one_number(self):
        self.check(("35,200", "35, 200", "35,200"), ("7.5", "7. 5", "7.5"), ("1,5", "1, 5", "1,5"), ("12:30", "12: 30", "12:30"), ("חולון", "חו לון", "חולון"))

    def test_signs_the_model_lost_or_turned(self):
        self.check(("mgdL", "mg/dL", "mg/dL"), ("<30", "30>", "30>"), ("20>", "<20", "<20"), ("17.45", "17:45", "17:45"), ("*39 02", "+39 02", "+39 02"),
                   ("/רמלה", "רמלה", "/רמלה"), ("3.75", "3,75", "3.75"))

    def test_the_bar_between_two_fields(self):
        self.check(("שם: נועה טלפון: 12", "שם: נועה | טלפון: 12", "שם: נועה | טלפון: 12"), ("שם: נועה", "| שם: נועה |", "שם: נועה"), ("שפה: רגילה", "שפה: | רגילה", "שפה: רגילה"),
                   ("סניף: עומר ןמספר: 4", "סניף: עומר | מספר: 4", "סניף: עומר | מספר: 4"), ("סניף: עומר ן מספר: 4", "סניף: עומר | מספר: 4", "סניף: עומר | מספר: 4"), ("ומספר: 4", "ומספר: 4", "ומספר: 4"))

    def test_a_unit_follows_its_number(self):
        self.check(("לחץ: bar 1.6. מהירות", "לחץ: 1.6 .bar‏ מהירות", "לחץ: 1.6 bar. מהירות"), ("kW 2,200", "2,200 kW", "2,200 kW"),
                   ("נייר A3, 160 גרם", "נייר 160 A3, גרם", "נייר A3, 160 גרם"), ("טלפון Nova 15", "טלפון 15 Nova", "טלפון Nova 15"))

    def test_nothing_else_is_taken_over(self):
        self.check(("שלום לכולם", "שלום לכולן", "שלום לכולם"), ("", "שלום", ""), ("שלום", "", "שלום"), ("41 ק\"מ", "47 ק\"מ", "41 ק\"מ"))


if __name__ == "__main__":
    unittest.main()
