"""Invented python-bidi 0.6.12 references; no python-bidi needed to run these tests."""
import json
from pathlib import Path
import unittest

from heocr.ocr.bidi import display

# Each exception is explicit: N0 pairs brackets around numbers after a Latin word,
# and UAX #9 L3 keeps each Hebrew combining mark with its base after reversal.
EXCEPTIONS = {
    'שלום pH (19) סוף': 'ףוס pH (19) םולש',
    'שלום שֵׁם סוף': 'ףוס םשֵׁ םולש',
    'ספר חדש pH (19) סוף': 'ףוס pH (19) שדח רפס',
    'ספר חדש שֵׁם סוף': 'ףוס םשֵׁ שדח רפס',
    'בדיקה pH (19) סוף': 'ףוס pH (19) הקידב',
    'בדיקה שֵׁם סוף': 'ףוס םשֵׁ הקידב',
    'בית קטן pH (19) סוף': 'ףוס pH (19) ןטק תיב',
    'בית קטן שֵׁם סוף': 'ףוס םשֵׁ ןטק תיב',
    'מכתב pH (19) סוף': 'ףוס pH (19) בתכמ',
    'מכתב שֵׁם סוף': 'ףוס םשֵׁ בתכמ',
    'צבע כחול pH (19) סוף': 'ףוס pH (19) לוחכ עבצ',
    'צבע כחול שֵׁם סוף': 'ףוס םשֵׁ לוחכ עבצ',
    'שדה pH (19) סוף': 'ףוס pH (19) הדש',
    'שדה שֵׁם סוף': 'ףוס םשֵׁ הדש',
    'ערך pH (19) סוף': 'ףוס pH (19) ךרע',
    'ערך שֵׁם סוף': 'ףוס םשֵׁ ךרע',
    'דוגמה pH (19) סוף': 'ףוס pH (19) המגוד',
    'דוגמה שֵׁם סוף': 'ףוס םשֵׁ המגוד',
    'כותרת pH (19) סוף': 'ףוס pH (19) תרתוכ',
    'כותרת שֵׁם סוף': 'ףוס םשֵׁ תרתוכ',
    'עוד פריט pH (19) סוף': 'ףוס pH (19) טירפ דוע',
    'עוד פריט שֵׁם סוף': 'ףוס םשֵׁ טירפ דוע',
    'נתון pH (19) סוף': 'ףוס pH (19) ןותנ',
    'נתון שֵׁם סוף': 'ףוס םשֵׁ ןותנ',
    'מועד pH (19) סוף': 'ףוס pH (19) דעומ',
    'מועד שֵׁם סוף': 'ףוס םשֵׁ דעומ',
    'מספר pH (19) סוף': 'ףוס pH (19) רפסמ',
    'מספר שֵׁם סוף': 'ףוס םשֵׁ רפסמ',
    'סכום pH (19) סוף': 'ףוס pH (19) םוכס',
    'סכום שֵׁם סוף': 'ףוס םשֵׁ םוכס',
    'תיאור pH (19) סוף': 'ףוס pH (19) רואית',
    'תיאור שֵׁם סוף': 'ףוס םשֵׁ רואית',
    'אזור pH (19) סוף': 'ףוס pH (19) רוזא',
    'אזור שֵׁם סוף': 'ףוס םשֵׁ רוזא',
    'סימן pH (19) סוף': 'ףוס pH (19) ןמיס',
    'סימן שֵׁם סוף': 'ףוס םשֵׁ ןמיס',
    'תוצאה pH (19) סוף': 'ףוס pH (19) האצות',
    'תוצאה שֵׁם סוף': 'ףוס םשֵׁ האצות',
    'שָׁלוֹם alpha סוף': 'ףוס alpha םוֹלשָׁ',
    'שָׁלוֹם A12 סוף': 'ףוס A12 םוֹלשָׁ',
    'שָׁלוֹם 19 סוף': 'ףוס 19 םוֹלשָׁ',
    'שָׁלוֹם 03/12/2031 סוף': 'ףוס 03/12/2031 םוֹלשָׁ',
    'שָׁלוֹם 1,250.75 סוף': 'ףוס 1,250.75 םוֹלשָׁ',
    'שָׁלוֹם $42 סוף': 'ףוס $42 םוֹלשָׁ',
    'שָׁלוֹם 50% סוף': 'ףוס 50% םוֹלשָׁ',
    'שָׁלוֹם (19) סוף': 'ףוס (19) םוֹלשָׁ',
    'שָׁלוֹם [abc] סוף': 'ףוס [abc] םוֹלשָׁ',
    'שָׁלוֹם {12} סוף': 'ףוס {12} םוֹלשָׁ',
    'שָׁלוֹם "hello" סוף': 'ףוס "hello" םוֹלשָׁ',
    "שָׁלוֹם 'test' סוף": "ףוס 'test' םוֹלשָׁ",
    'שָׁלוֹם pH (19) סוף': 'ףוס pH (19) םוֹלשָׁ',
    'שָׁלוֹם (pH 19) סוף': 'ףוס (pH 19) םוֹלשָׁ',
    'שָׁלוֹם 12-34 סוף': 'ףוס 12-34 םוֹלשָׁ',
    'שָׁלוֹם אבג סוף': 'ףוס גבא םוֹלשָׁ',
    'שָׁלוֹם x + y סוף': 'ףוס x + y םוֹלשָׁ',
    'שָׁלוֹם (abc) סוף': 'ףוס (abc) םוֹלשָׁ',
    'שָׁלוֹם (שלום) סוף': 'ףוס (םולש) םוֹלשָׁ',
    'שָׁלוֹם שֵׁם סוף': 'ףוס םשֵׁ םוֹלשָׁ',
}


class BidiReferenceTest(unittest.TestCase):
    def test_reference_corpus(self):
        rows = json.loads((Path(__file__).parent / "fixtures/bidi_reference.json").read_text())
        self.assertEqual(len(rows), 400)
        seen = set()
        for line, reference in rows:
            with self.subTest(line=line):
                expected = EXCEPTIONS.get(line, reference)
                self.assertEqual(display(line), expected)
                if line in EXCEPTIONS:
                    self.assertNotEqual(expected, reference)
                    seen.add(line)
        self.assertEqual(seen, set(EXCEPTIONS))

    def test_brackets_and_marks(self):
        self.assertEqual(display("אב pH (19) גד"), "דג pH (19) בא")
        self.assertEqual(display("אב pH [19] גד"), "דג pH [19] בא")
        self.assertEqual(display("אב pH ｢19｣ גד"), "דג pH ｢19｣ בא")
        self.assertEqual(display("שָׁלוֹם"), "םוֹלשָׁ")
        self.assertEqual(display("abc אב", rtl=False), "abc בא")
