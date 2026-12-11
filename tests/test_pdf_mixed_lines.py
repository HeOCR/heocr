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
