"""Invented native lines at the boundaries of Hebrew and bracketed Latin runs."""

import unittest

import heocr
from tests.synth.pdf import PdfPage, TextLine, make_pdf


class MixedPdfLineTest(unittest.TestCase):
    def test_reference_numbers_and_nested_latin_groups(self) -> None:
        specimens = [
            ("₪ 2,480.35 תולעב )Annex R-14) 2031/46 'סמ קית",
             "תיק מס' 2031/46 (Annex R-14) בעלות 2,480.35 ₪"),
            (".ינש םויב רמשנ ]Field Log Q-17] 991/8 ץבוקה",
             "הקובץ 991/8 [Field Log Q-17] נשמר ביום שני."),
            (".14 ןסחמב רמשנ (Batch Q-6 [Sample 2]( טירפה",
             "הפריט (Batch Q-6 [Sample 2]) נשמר במחסן 14."),
            (".םיבבס 2 ירחא Report [Site 7 (Bay C)] תא ונקדב",
             "בדקנו את Report [Site 7 (Bay C)] אחרי 2 סבבים."),
        ]
        for drawn, logical in specimens:
            with self.subTest(logical=logical):
                page = PdfPage(lines=[TextLine(drawn, 75, 760, rtl=False, single_object=True)])
                record = heocr.extract(make_pdf([page]), ocr=False, convert=False)
                self.assertEqual([b.text for b in record.blocks], [logical])

    def test_quotes_numbers_and_ranges_around_a_latin_pair(self) -> None:
        """A closing quote before a pair, numbers in the pair and a dash range beside it, as two producers draw them."""
        specimens = [
            # Chrome draws the pair as it is read (its curly quotes are told by their glyphs); LibreOffice names both brackets by one character, or by the mirrored ones.
            ('.ןושאר םויב הפסונ Zone 5" [Rev 2]" הרעה', 'הערה "Zone 5" [Rev 2] נוספה ביום ראשון.'),
            ('.ןושאר םויב הפסונ Zone 5" [Rev 2[" הרעה', 'הערה "Zone 5" [Rev 2] נוספה ביום ראשון.'),
            (".לומתא הקחמנ Pier 19“ )14:50(” הרושה", "השורה “Pier 19” (14:50) נמחקה אתמול."),
            # A range left of the pair follows the Latin text before it (UAX #9 W7); the pair's own side is not changed.
            (".הפמה יפל ,רטמ 40–75 )Leg B( ךרדה קחרמ", "מרחק הדרך (Leg B) 40–75 מטר, לפי המפה."),
            (".הפמה יפל ,רטמ 40–75 )Leg B) ךרדה קחרמ", "מרחק הדרך (Leg B) 40–75 מטר, לפי המפה."),
            (".בבס לכב תוקד 09–17 ]Step 4[ הלועפה ךשמ", "משך הפעולה [Step 4] 09–17 דקות בכל סבב."),
            (".בבס לכב תוקד 09–17 ]Step 4] הלועפה ךשמ", "משך הפעולה [Step 4] 09–17 דקות בכל סבב."),
            # One bracket name for both ends of a pair that holds Hebrew and Latin words.
            (".תישארה הייקיתב ]Draft B-3 ץבוק] רמשנ", "נשמר [קובץ Draft B-3] בתיקייה הראשית."),
        ]
        for drawn, logical in specimens:
            with self.subTest(logical=logical, drawn=drawn):
                page = PdfPage(lines=[TextLine(drawn, 75, 760, rtl=False, single_object=True)])
                record = heocr.extract(make_pdf([page]), ocr=False, convert=False)
                self.assertEqual([b.text for b in record.blocks], [logical])

    def test_list_labels_are_not_a_bracket_pair(self) -> None:
        """Two closing brackets that each hug the text before them are list labels, not the ends of one pair."""
        drawn = ".םינש ךשמ ב) תוריש ךרוא א) ךרדה"
        page = PdfPage(lines=[TextLine(drawn, 75, 760, rtl=False, single_object=True)])
        record = heocr.extract(make_pdf([page]), ocr=False, convert=False)
        text = record.blocks[0].text
        self.assertEqual(text.count("(") + text.count(")"), 2)
        self.assertNotEqual((text.count("("), text.count(")")), (1, 1))
