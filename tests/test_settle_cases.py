"""Made-up lines for the step that settles the line reader's text with Tesseract's reading: the reader's line, Tesseract's, its
confidence, the texts that are right, and whether a difference must be recorded (True), must not (False) or may be (None)."""
from __future__ import annotations

import unittest

from heocr.ocr.crnn import LineReading, figures_differ, ordered_as

S, U = 95.0, 20.0
CASES = [
 # a nought and its neighbour
 ("נותרו 0בדיקות פתוחות", "נותרו 0 בדיקות פתוחות", S, {"נותרו 0 בדיקות פתוחות"}, None), ("יתרה:0 שקלים", "יתרה: 0 שקלים", S, {"יתרה: 0 שקלים"}, None),
 ('סה"כ0', 'סה"כ 0', S, {'סה"כ 0'}, None), ("יתרה0", "יתרה (0)", S, {"יתרה0", "יתרה 0", "יתרה (0)"}, None), ("יתרה0", "יתרה 0%", S, {"יתרה0", "יתרה 0", "יתרה 0%"}, None),
 ("0פרים חדשים", "ספרים חדשים", S, {"ספרים חדשים"}, None),
 ("דירה 0א", "דירה 7א", S, {"דירה 0א", "דירה 7א"}, True), ("דירה 0א", "דירה 0א", S, {"דירה 0א"}, False), ("יתרה --88", "יתרה -88", S, {"יתרה -88"}, None), ("יתרה --88", "יתרה -88", U, {"יתרה -88"}, None),
 ("יתרה --88", "יתרה 88", S, {"יתרה +88", "יתרה 88"}, None), ("יתרה --88", "יתרה 88-", U, {"יתרה -88", "יתרה 88-"}, None), ("יתרה --83", "יתרה -88", U, {"יתרה -83", "יתרה -88"}, True),
 ("יתרה --83 מתוך -5", "יתרה 83 מתוך -5", S, {"יתרה +83 מתוך -5", "יתרה 83 מתוך -5"}, None), ("בגולן *29°C", "בגולן -29°C", S, {"בגולן -29°C"}, None),
 # letters and digits in Hebrew words
 ("חדר1", "חדרו", S, {"חדר1", "חדר 1"}, True), ("קומה3", "קומהג", S, {"קומה3", "קומה 3"}, True), ("מ7לכת", "מזלכת", S, {"מזלכת"}, None),
 # a 4 is no plus
 *[(a, b, c, {a}, True) for a, b in (("חדרים 4 מתוך 5", "חדרים + מתוך 5"), ("דירה 4", "דירה +"), ("סעיף 4 לחוק", "סעיף + לחוק")) for c in (S, U)],
 ("5 4 3", "5 + 3", S, {"5 + 3"}, None), ("דירה 64", "דירה 6+", S, {"דירה 64", "דירה 6+"}, True), ("תיק 4120", "תיק +120", S, {"תיק 4120", "תיק +120"}, True),
 ("ב-20°C4", "ב-20°C", S, {"ב-20°C"}, None), ("גיל 654", "גיל 65+", S, {"גיל 65+"}, None), ("18- שנים", "18+ שנים", S, {"18+ שנים"}, None),
 # signs and separators of numbers
 ("יתרה -45", "יתרה +45", S, {"יתרה +45"}, True), ("יתרה 1500", "יתרה 15.00", S, {"יתרה 15.00", "יתרה 1500"}, True), ("תיק 47", "תיק 4/7", S, {"תיק 4/7", "תיק 47"}, True),
 ("יתרה 1500", "יתרה 1,500", S, {"יתרה 1,500", "יתרה 1500"}, None), ("תאריך 120526", "תאריך 12.05.26", S, {"תאריך 12.05.26"}, None), ("שעה 18.00", "שעה 18:00", S, {"שעה 18:00"}, None), ("מחיר 2.75", "מחיר 2:75", S, {"מחיר 2.75"}, None), ("ריבית 2.35%", "ריבית 2:35%", S, {"ריבית 2.35%"}, None),
 ("Total 1,500 NIS", "Total 1.500 NIS", S, {"Total 1,500 NIS", "Total 1.500 NIS"}, None), ("מחיר 15$ ל-kg", "מחיר 18$ ל-kg", S, {"מחיר 15$ ל-kg", "מחיר 18$ ל-kg"}, True),
 # Latin words with a digit: it must not go without a flag
 *[(f"פריט {a}", f"פריט {b}", c, {f"פריט {a}", f"פריט {b}"}, True) for a, b in (("MP3", "MP"), ("V8", "V"), ("A4", "A"), ("X5", "X"), ("ISO9", "ISO"), ("LG27", "LG"), ("CO2", "CO"), ("WiFi6", "WiFi"),
   ("H2O", "HO"), ("H2O", "HIO"), ("B2B", "BB"), ("MP4", "MPA"), ("B12", "B+"), ("A1", "A+"), ("C3", "C-"), ("A4", "A+"), ("B12", "B"), ("GT500", "GT"), ("V8", "V&")) for c in (S, U)],
 ("הספק 60W", "הספק 6OW", S, {"הספק 60W"}, None), ("דגם X200", "דגם X20O", S, {"דגם X200"}, None),
 # grades, languages, names with a sign
 ("סוג דם A-", "סוג דם A+", S, {"סוג דם A+"}, None), ("ציון B", "ציון B+", S, {"ציון B+"}, None), ("גרסה C++ 17", "גרסה C++ 17", S, {"גרסה C++ 17"}, False), ("שפת CH", "שפת C#", S, {"שפת C#"}, None), ("שפת CH", "שפת C#", U, {"שפת CH"}, None),
 ("מחלקת R8D", "מחלקת R&D", S, {"מחלקת R&D"}, None), ("מידה XL", "מידה XL-", U, {"מידה XL"}, None), ("ויטמין D", "ויטמין D-", U, {"ויטמין D"}, None), ("מספר #B", "מספר #B", S, {"מספר #B"}, False),
 ("תיק #A12", "תיק #A12", S, {"תיק #A12"}, False), ("תגית #Love", "תגית #Love", S, {"תגית #Love"}, False), ('דוא"ל a.cohen@mail.co.il', 'דוא"ל a_cohen@mail.co.il', S, {'דוא"ל a_cohen@mail.co.il'}, None),
 ("2.3 bar", "2:3 bar", S, {"2.3 bar"}, None), ("2.3 bar", "23 bar", S, {"2.3 bar"}, True), ("2.3 L/min", "2,3 L/min", S, {"2.3 L/min"}, None),
 ("ריבית S8W ,6.45%, קוד", "ריבית 6.45%, ,S&W קוד", S, {"ריבית 6.45%, S&W, קוד"}, None), ("עמלה B8B ,2.75%, ערוץ", "עמלה ,2:75% ,B&B ערוץ", S, {"עמלה 2.75%, B&B, ערוץ"}, None),
 ("מע״מ M8M ,17.5%.", "מע״מ 317.5% ,M&M", S, {"מע״מ 17.5%, M&M."}, None), ("נייר A4 ,20%, הנחה", "נייר A4 ,20%, הנחה", S, {"נייר A4 ,20%, הנחה"}, False),
 # a sign that only the reader has, on a letter; a sharp in its place; a decimal point that only Tesseract has, beside a unit
 *[(f"ציון {a}", f"ציון {b}", c, {f"ציון {a}"}, None) for a, b in (("A+", "A"), ("B-", "B"), ("C++", "C"), ("C#", "C")) for c in (S, U)],
 ("מפתחים ב־#C וב־#F", "מפתחים ב־C וב־F", S, {"מפתחים ב־C# וב־F#"}, None), ("סדנת #C# ,F למתחילים", "סדנת C# ,F# למתחילים", S, {"סדנת C#, F# למתחילים"}, None),
 ("קומה #7", "קומה #7", S, {"קומה #7"}, False), ("אולם #C2", "אולם #C2", S, {"אולם #C2"}, False),
 ("תכולה L38", "תכולה L3.8", S, {"תכולה L3.8"}, None), ("תכולה L38", "תכולה L38", S, {"תכולה L38"}, False), ("פריט K38", "פריט K3.8", U, {"פריט K38"}, None),
 # order
 ("מסך inch 27", "מסך 27 inch", S, {"מסך 27 inch"}, None), ("תקציב R8D ,12.5%", "תקציב 12.5%, R&D", S, {"תקציב 12.5%, R&D"}, None), ('מק"ט A1, 250', 'מק"ט A1, 250', S, {'מק"ט A1, 250'}, False),
 # the two agree: nothing changes
 *[(t, t, c, {t}, False) for t in ("טמפרטורה 24°C", "ב-5°C", "UTC+3", "טלפון +972-3-5550123", "5 - 4 = 1", "גילאי 18+", "הנחה 12.5%", "תקן ISO 9001:2015", "נייר A4", "דגם X5-B", "1/2 כוס", "<20 יחידות") for c in (S, U)],
]


class SettleCasesTest(unittest.TestCase):
    def test_each_line(self):
        for reader, first, sure, right, flagged in CASES:
            with self.subTest(reader=reader, tesseract=first, confidence=sure):
                reading = ordered_as(LineReading(reader), first, [(word, sure) for word in first.split()])
                self.assertIn(reading.text, right)
                if flagged is not None:
                    self.assertEqual(bool(figures_differ(first, reading.text) or any(reading.signs)), flagged)


if __name__ == "__main__":
    unittest.main()
