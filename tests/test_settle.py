"""What a line model's reading takes over from Tesseract's reading of the same line (``heocr.ocr.settle``)."""
from __future__ import annotations

from types import SimpleNamespace
import unittest
from unittest import mock

from PIL import Image

from heocr.contract import Block, Line
from heocr.ocr import crnn
from heocr.ocr.crnn import LineReading, figures_differ, number_reading, ordered_as
from heocr.ocr.settle import latin_line, maqaf_as_seen, mostly_latin, pointed_words, quotes_as_seen, round_letters, settle, signed, values


class SettleTest(unittest.TestCase):
    def check(self, *cases):
        for read, first, right in cases:
            with self.subTest(read):
                self.assertEqual(settle(read, first), right)

    def test_a_zero_at_the_edge_of_a_hebrew_word_is_a_samekh(self):
        self.check(("0ך הכול: 310.50 ₪", "סך הכול: 310.50 ₪", "סך הכול: 310.50 ₪"), ('0ה"כ', "סהכ", 'סה"כ'), ("טופ0: 81", "טונס: 81", "טופס: 81"),
                   ('עו"0 האזור', "עוז האזור", 'עו"ס האזור'), ("מoגרת", "מחגות", "מסגרת"),
                   ("יורד ל0 בלילה", "יורד ל0 בלילה", "יורד ל0 בלילה"), ("יורד מ0", "יורד מס", "יורד מס"), ("גדל ב0.5", "גדל ב0.5", "גדל ב0.5"),
                   ("ב2030", "ב2030", "ב2030"), ("דגם X0ב", "דגם X0ב", "דגם X0ב"), ("0פרחים", "פרחים", "פרחים"))

    def test_a_nought_of_its_own_stays(self):
        self.check(("נותרו 0בדיקות פתוחות", "נותרו 0 בדיקות פתוחות", "נותרו 0 בדיקות פתוחות"), ("יתרה:0 שקלים", "יתרה: 0 שקלים", "יתרה: 0 שקלים"),
                   ("מלאי עד0", "מלאי עד 0", "מלאי עד 0"), ("נותרו 0בדיקה", "נותרו 0 בדיקות", "נותרו 0בדיקה"), ("מלאי0 יחידות", "מלאי יחידות 0", "מלאי0 יחידות"),
                   ("יתרה0", "יתרה (0)", "יתרה0"), ("יתרה0", "יתרה 0%", "יתרה0"), ("יתרה0 ₪", "יתרה 0.00 ₪", "יתרה0 ₪"))

    def test_digits_inside_a_hebrew_word_are_letters(self):
        self.check(("תש1ם", "תשום", "תשום"), ("מ7מין", "מזמין", "מזמין"), ("חדר1", "חדרו", "חדר1"), ("דירה12", "דירהוו", "דירה12"), ("ב7", "בז", "ב7"), ("כיתה ג2", "כיתה גב", "כיתה ג2"),
                   ("קומה 11", "קומה וו", "קומה 11"), ("12ב", "יבב", "12ב"), ("תקנה 4א", "תקנה גא", "תקנה 4א"))

    def test_a_space_comes_back_where_something_ends(self):
        self.check(("Via Roma 14,00184", "Via Roma 14, 00184", "Via Roma 14, 00184"), ("דף A5,90 גרם", "דף A5, 90 גרם", "דף A5, 90 גרם"),
                   ("7.Close the door", "7. Close the door", "7. Close the door"), ("קו31", "קו 31", "קו 31"), ("חיפה|04-5550123", "חיפה | 04-5550123", "חיפה | 04-5550123"),
                   ("המסמכיםהנדרשים", "המסמכים הנדרשים", "המסמכים הנדרשים"))

    def test_a_number_stays_one_number(self):
        self.check(("35,200", "35, 200", "35,200"), ("7.5", "7. 5", "7.5"), ("1,5", "1, 5", "1,5"), ("12:30", "12: 30", "12:30"), ("חולון", "חו לון", "חולון"))

    def test_signs_the_model_lost_or_turned(self):
        self.check(("mgdL", "mg/dL", "mg/dL"), ("<30", "30>", "30>"), ("20>", "<20", "<20"), ("17.45", "17:45", "17:45"), ("*39 02", "+39 02", "+39 02"),
                   ("/רמלה", "רמלה", "/רמלה"), ("3.75", "3,75", "3.75"))

    def test_what_stands_around_a_figure_is_tesseracts(self):
        self.check(("זיכוי: -61.30", "זיכוי: +61.30", "זיכוי: +61.30"), ("UTC-4", ".UTC+4\u200f", "UTC+4"), ("UTC44", "UTC+4", "UTC+4"), ("-17.40", "17.40-", "-17.40"), ("+-2,400.00", "-2,400.00", "-2,400.00"), ("12.50-", "-12.50", "-12.50"),
                   ("הנחה 15", "הנחה 15%", "הנחה 15%"), ("הנחה 15%", "הנחה 15", "הנחה 15%"), ("מ40 ומעלה", "מ-40 ומעלה", "מ-40 ומעלה"), ("סכום: 47", "סכום: 41", "סכום: 47"),
                   ("-47", "+41", "+47"), ("31.604.10", "31,604.10", "31,604.10"), ("14.5.1951", "14,5.1951", "14.5.1951"), ("קומה 3, 12", "קומה 3 12", "קומה 3, 12"))

    def test_a_plus_seen_as_something_else(self):
        self.check(("*62.40", "+62.40", "+62.40"), ("*62.40", "62.40+", "62.40+"), ("-8°C", "+8°C", "+8°C"), ("+-8°C", "+8°C", "+8°C"), ("--12°C", "+12°C", "+12°C"),
                   ("UTC--5", "UTC+5", "UTC+5"), ("UTC4+5", "UTC+5", "UTC+5"), ("+83.204", "+83.20", "+83.20"), ("+83.204", "83.20+", "+83.20"), ("454", "+54", "+54"),
                   ("+554", "+55", "+55"), ("שינוי: -6, -6, 16", "שינוי: +6, -6, +16", "שינוי: +6, -6, +16"), ("--6", "-6", "-6"), ("5-9", "5-9", "5-9"),
                   ("*הערה", "הערה", "*הערה"), ("* 5", "5", "* 5"), ("2*3", "2*3", "2*3"))

    def test_where_tesseract_has_a_plus_the_sign_and_the_number_of_digits_are_its(self):
        self.check(("שינוי *62.40", "שינוי +63.40", "שינוי +62.40"), ("שינוי 4462.40", "שינוי +62.40", "שינוי +62.40"), ("שינוי 2.40", "שינוי +62.40", "שינוי +62.40"),
                   ("שינוי --", "שינוי +6", "שינוי +6"), ("שינוי * 54 ק", "שינוי +54 ק", "שינוי +54 ק"), ("שינוי או", "שינוי +1", "שינוי או"),
                   ("3 4 5 = 8", "3 + 5 = 8", "3 + 5 = 8"), ("3 5 = 8", "3 + 5 = 8", "3 + 5 = 8"), ("3 * 5", "3 * 5", "3 * 5"), ("(*62.40)", "(+62.40)", "(+62.40)"))
        self.assertEqual(settle("*62.40", "+62.40", [("+62.40", 8.0)]), "+62.40")
        self.assertEqual(settle("-62.404", "+62.40", [("+62.40", 8.0)]), "+62.40")
        self.assertEqual(settle("ab 5", ", 5"), "ab 5")  # nothing of Tesseract's word is left without its edges
        self.assertEqual(settle("736-", "-736", [("-736", 30.0)]), "-736")
        self.assertEqual(signed("62.40+ ועוד +5 2-"), ["+62.40", "+5"])

    def test_a_plus_beside_a_number_that_tesseract_reads_badly(self):
        self.check(("חיסכון 1,207.00", "חיסכון +,207.00", "חיסכון +1,207.00"), ("12 Oct Grant -1,207.00", "12 Oct Grant + 1,207.00", "12 Oct Grant +1,207.00"),
                   ("שוטף + 60. ניתן", "שוטף + 60. ניתן", "שוטף + 60. ניתן"), ("שוטף - 60. ניתן", "שוטף + 60. ניתן", "שוטף + 60. ניתן"),
                   ("הפרשים: 374, -37, 6.14, -6.1.", "הפרשים: +37, -37, +6.1, .6.1-", "הפרשים: +37, -37, +6.1, -6.1."), ("+14 (212)", "1+ (212)", "+1 (212)"), ("חיוג: 20 38ד", "חיוג: 20 +38", "חיוג: 20 +38"), ("H82 הפרש", "82+ הפרש", "82+ הפרש"), ("סעיף 5ד", "סעיף 5ד", "סעיף 5ד"), ("חוף: 5.2%+, גשר 23.4%-", "חוף: 5.2%, גשר 23.4%", "חוף: 5.2%+, גשר 23.4%-"),
                   ("הר: 6,974.61--", "הר: 6,974.61", "הר: 6,974.61+"), ("יתרה: 450.09ד", "יתרה: 450.09", "יתרה: 450.09+"), ("סעיף 5.2ד'", "סעיף 5.2ד'", "סעיף 5.2ד'"), ("-₪50", "₪50", "-₪50"), ("הפרש: +4,-4, +17.", "הפרש: +4, -4; +17.", "הפרש: +4,-4, +17."), ("+9,731.10,4%", "9,731.10+, 4%", "+9,731.10,4%"), ("23%,*5%,6.5", "23%, +5%, 6.5", "23%, +5%, 6.5"), ("הפרש: 4,-4,*17.", "הפרש: +4, -4, +17.", "הפרש: +4, -4, +17."), ("*972-4-5550152", "972-4-5550152+", "972-4-5550152+"), ("972-4-55501524", "972-4-5550152+", "972-4-5550152+"),
                   ("ניכוי: 458.7%, 443.1%", "ניכוי: 58.7%+, 43.1%+", "ניכוי: 58.7%+, 43.1%+"), ("I7 Oct Discount 4-258.36", "Oct Discount +258.36 17", "I7 Oct Discount +258.36"),
                   ("Pages 3-9, 6 - 2 — 8", "Pages 3-9, 6+ 2 =8.", "Pages 3-9, 6 + 2 = 8"), ("4 cm,6 - 2 — 8", "4 cm, 6+ 2 =8.", "4 cm, 6 + 2 = 8"), ("6 - 2 = 4", "6 - 2 = 4", "6 - 2 = 4"), ("6 4 2 = 8", "6 + 2 = 8", "6 + 2 = 8"))

    def test_marks_seen_for_a_plus_and_numbers_tesseract_cut(self):
        self.check(("<0.43", "0.43+", "0.43+"), ("י5", "5+", "5+"), ("<0.43", "<0.43", "<0.43"), ("<5", "+5", "+5"), ("ב5", "5+", "ב5+"), ("12 Oct Grant -1,207.00", "12 Oct Grant + ,207.00", "12 Oct Grant +1,207.00"),
                   ("Pages 23-36,6 x 8 cm", "Pages 23-36, 6 x 8 cm", "Pages 23-36, 6 x 8 cm"), ("A4,70 gr", "A4, 70 gr", "A4, 70 gr"), ("1,234", "1, 234", "1,234"), ("3,5", "3, 5", "3,5"),
                   ("מסך inch 27", "מסך 27 inch", "מסך 27 inch"), ("הנחה0%", "הנחה", "הנחה0%"))
        self.assertEqual(signed("Grant + ,207.00"), ["+,207.00"])
        self.assertEqual(signed("3,992.37-"), signed("-3,992.37"))
        self.assertEqual(signed("19.3-,29+ 4.5%- 2020- 5-"), ["-19.3", "+29", "-4.5"])
        self.assertEqual(signed("שוטף + 60"), ["+60"])
        self.assertEqual(signed("5 + 4 = 9, התשפ\"ו -2026"), [])

    def test_a_printed_four_stays(self):
        self.check(("חדרים 4 מתוך 5", "חדרים + מתוך 5", "חדרים 4 מתוך 5"), ("דירה 4", "דירה +", "דירה 4"), ("5 4 9", "5 + 9", "5 + 9"), ("ב-20°C4", "ב-20°C", "ב-20°C"), ("20°C4", '20"C+', "+20°C"))
        self.assertEqual(settle("* הערה", "+ הערה", [("+", 20.0)]), "* הערה")

    def test_a_separator_that_changes_the_number_is_recorded(self):
        self.assertEqual(values("1,500 1500 15.00 12.05.26 120526 4/7"), ["1500", "1500", "15.00", "120526", "4/7"])
        for read, first, signs in (("יתרה 1500", "יתרה 15.00", ("15.00", "1500")), ("תיק 47", "תיק 4/7", ("4/7", "47")), ("יתרה 1500", "יתרה 1,500", ("", "")), ("יום 120526", "יום 12.05.26", ("", "")), ("at 18.00", "at 18:00", ("", "")),
                                   ("הסכום 29.648.54", "הסכום 29,648.54", ("", ""))):
            with self.subTest(read):
                self.assertEqual(ordered_as(LineReading(read), first).signs, signs)

    def test_latin_words_in_a_hebrew_line(self):
        self.check(("סוג דם: -A, אם: -O, שפה: +C", "סוג דם: A+, אם: O-, שפה: C++", "סוג דם: A+, אם: O-, שפה: C++"), ("דירוג -AA, ויטמין", "דירוג ,+AA ויטמין", "דירוג AA+, ויטמין"),
                   ("משתמש dana_k@ או R8D", "משתמש @dana_k או R&D", "משתמש @dana_k או R&D"), ("באתר www.gan.examplelcontact", "באתר www.gan.example/contact", "באתר www.gan.example/contact"),
                   ("סימון H43", "סימון #43", "סימון #43"), ("סימון 443", "סימון #43", "סימון #43"), ("מלח: NaCI", "מלח: NaCl", "מלח: NaCl"), ("חלק K7-0046-X", "חלק K7-O046-X", "חלק K7-0046-X"),
                   ("גיבוי: backup 08.zip", "גיבוי: backup_08.zip", "גיבוי: backup_08.zip"), ("סוללות B-Batteries ו A-4", "סוללות B-Batteries ו A-4", "סוללות B-Batteries ו A-4"),
                   ("נייר A4 וציון A", "נייר A4 וציון A", "נייר A4 וציון A"), ("דואר m.bar32@gmail.co.il", "דואר m.bar3Z@gmail.co.il", "דואר m.bar32@gmail.co.il"))

    def test_a_sharp_and_a_number_before_a_latin_word(self):
        self.check(("שפת C", "שפת C#", "שפת C#"), ("שפת Cf", "שפת C#", "שפת C#"), ("סולם F4", "סולם F#", "סולם F#"), ("ב־Cf, וב־++C", "ב־#C, וב־++C", "ב־C#, וב־C++"), ("שפת CH", "שפת CH", "שפת CH"),
                   ("החזר R8D ,12.5% מחוץ", "החזר 512.5% R&D מחוץ", "החזר 12.5%, R&D מחוץ"), ("הנחה B8B ,20% בגליל", "הנחה ,20% B&B בגליל", "הנחה 20%, B&B בגליל"),
                   ("השנה: Q8A ,4.75% בסוף", "השנה: 4.75%, Q&A בסוף", "השנה: 4.75%, Q&A בסוף"), ("נייר A4 ,20% הנחה", "נייר A4 ,20% הנחה", "נייר A4 ,20% הנחה"),
                   ("רישיון B-+E", "רישיון B+E", "רישיון B+E"), ("רישיון B4E", "רישיון B+E", "רישיון B+E"), ("ויטמין ב־B12", "ויטמין ב־B12", "ויטמין ב־B12"))

    def test_a_digit_in_a_latin_word_is_never_lost_in_silence(self):
        self.check(("נגן MP3", "נגן MP", "נגן MP3"), ("מנוע V8", "מנוע V", "מנוע V8"), ("תקן ISO9", "תקן ISO", "תקן ISO9"), ("מסך LG27", "מסך LG", "מסך LG27"), ("גז CO2", "גז CO", "גז CO2"),
                   ("רשת WiFi6", "רשת WiFi", "רשת WiFi6"), ("מים H2O", "מים HO", "מים H2O"), ("שיווק B2B", "שיווק BB", "שיווק B2B"), ("סרט MP4", "סרט MPA", "סרט MP4"), ("נייר A4", "נייר A", "נייר A4"),
                   ("מספר #B", "מספר #B", "מספר #B"), ("מלון C1ub", "מלון Club", "מלון Club"))
        self.assertEqual(ordered_as(LineReading("מחלקת R8D"), "מחלקת R&D").signs, ("R&D", "R8D"))
        self.assertEqual(ordered_as(LineReading("נגן MP3"), "נגן MP").signs, ("", ""))
        self.assertEqual(ordered_as(LineReading("סך 0ך"), "סך סך").signs, ("", ""))
        self.assertEqual(ordered_as(LineReading("הורים 1 ילדים"), "הורים | ילדים").signs, ("", ""))

    def test_a_letter_with_a_number_is_no_grade(self):
        self.check(("ויטמין B12", "ויטמין B+", "ויטמין B12"), ("בניין C3", "בניין C-", "בניין C3"), ("קבוצה A1", "קבוצה A+", "קבוצה A1"), ("ציון B4", "ציון B+", "ציון B+"), ("שפה C44", "שפה C++", "שפה C++"),
                   ("בן: 0+", "בן: O+", "בן: O+"), ("ציון B", "ציון B-", "ציון B-"))
        self.assertEqual(settle("מידה XL", "מידה XL-", [("מידה", 95.0), ("XL-", 40.0)]), "מידה XL")
        self.assertEqual(settle("דף A4", "דף A+", [("דף", 95.0), ("A+", 40.0)]), "דף A4")
        self.assertEqual(ordered_as(LineReading("דף A4"), "דף A+").signs, ("A+", "A4"))
        self.assertEqual(ordered_as(LineReading("דף A4"), "דף A4").signs, ("", ""))

    def test_a_temperatures_sign_is_in_the_note(self):
        # A sign after the unit is how the line model sees the sign before a temperature. Only one of the two readings has it.
        for first, second, text, notes in (("170", "17°C-", "-17°C", ("170", "-17")), ("17°C", "17°C-", "-17°C", ("", "-17")), ("17°C+", "-17°C", "+17°C", ("+17", "-17")),
                                           ("+17°C", "17°C+", "+17°C", None), ("17°C-", "-17°C", "-17°C", None), ("5-9°C", "5-9°C", "5-9°C", None)):
            with self.subTest(first=first, second=second):
                reading = ordered_as(LineReading(second), first)
                self.assertEqual(reading.text, text)
                self.assertEqual(any(reading.signs) or figures_differ(first, reading.text), notes is not None)
                if notes:
                    entry = number_reading((), first, reading, (0, 0, 1, 1))
                    self.assertEqual((entry["first"], entry["second"]), notes)

    def test_single_pointed_words_of_older_print(self):
        for read, first, right in (("שפינו קפלר, החוזה", "שפינו קֶפְּלֶר, החוזה", "שפינו קֶפְּלֶר, החוזה"), ('הוא "לידן" הנודע', 'הוא "לֵידָן" הנודע', 'הוא "לֵידָן" הנודע'),
                                   ("הוא בן־אדם.", "הוא בֶּן־אָדָם.", "הוא בֶּן־אָדָם."), ("לבית־ספר", "לְבֵית-סֵפֶר", "לְבֵית־סֵפֶר"),
                                   ("כי לא ידע", "כי לֹא ידע", "כי לא ידע"), ("היתה פתוחה", "היתה פַּתוּהה", "היתה פתוחה"), ("שָׁלוֹם רב", "שָׁלֹום רב", "שָׁלוֹם רב"), ("שלום רב", "שלום רב", "שלום רב")):
            with self.subTest(read):
                self.assertEqual(pointed_words(read, [(word, 40.0) for word in first.split()]), right)

    def test_single_pointed_words_of_modern_print(self):
        """The reader of modern print often leaves out the niqqud of a book's few pointed words."""
        modern, old = SimpleNamespace(settles_words=True), SimpleNamespace(settles_words=False)
        seen = [("זה", 90.0), ("היה", 90.0), ("טַבָּח", 60.0), ("שבא.", 90.0)]
        for reader in (modern, old):
            self.assertEqual(crnn._settled_by(reader, LineReading("זה היה טבח שבא."), seen), "זה היה טַבָּח שבא.")
            self.assertEqual(crnn._settled_by(reader, LineReading("זה היה מבח שבא."), seen), "זה היה מבח שבא.")  # other letters

    def test_a_page_keeps_the_points_of_its_single_pointed_words(self):
        """Also with a reader whose alphabet has points: its line, without them here, then takes the place of Tesseract's pointed one."""
        first, letters, points = "זה היה טַבָּח שבא אל העדר", "אבגדהוזחטיךכלםמןנסעףפץצקרשת ", "".join(map(chr, range(0x05B0, 0x05BD)))
        for alphabet in (letters, letters + points):
            line = Line(first, [10, 0, 90, 12], _words=tuple((word, 92.0) for word in first.split()))
            block = Block("text", first, page=0, bbox=[10, 0, 90, 12], lines=[line], source="ocr", ocr={"engine": "tesseract", "words": 6, "mean_confidence": 92.0})
            reader = mock.Mock(sha256="0" * 64, version="test", alphabet=tuple(alphabet), settles_words=True, convention_aware=False)
            reader.read_many.return_value = [LineReading("זה היה טבח שבא אל העדר")]
            crnn.read_page_lines(SimpleNamespace(_crnn=reader, _deadline=None, unread=[], options={}), [block], Image.new("L", (100, 20), 255), 1.0)
            with self.subTest(len(alphabet)):
                self.assertEqual(block.text, first)

    def test_geresh_and_gershayim_take_the_form_tesseract_read(self):
        for read, first, right in (('צה״ל ושב״כ', 'צה"ל ושב"כ', 'צה"ל ושב"כ'), ("ג׳ירפה", "ג'ירפה", "ג'ירפה"),  # a typed quote in a modern font
                                   ('צה"ל', 'צה״ל', 'צה״ל'), ("ג'ירפה", "ג׳ירפה", "ג׳ירפה"),  # the Hebrew marks of a book
                                   ('אמר "שלום" לרש"י', 'אמר רש״י', 'אמר "שלום" לרש״י'),  # a quotation mark stays
                                   ('צה״ל', "צהל", 'צה״ל'), ('צה״ל "כן"', 'צה״ל "כן"', 'צה״ל "כן"')):  # nothing to follow, or both forms
            with self.subTest(read):
                self.assertEqual(quotes_as_seen(read, [(word, 40.0) for word in first.split()]), right)

    def test_a_maqaf_tesseract_saw_and_the_picture_bears_out_stays_a_maqaf(self):
        for read, first, high, right in (
                ("אחר-כך באו", "אחר־כך באו", {"ר-כ"}, "אחר־כך באו"), ("ב-23 במאי", "ב־23 במאי", {"ב-2"}, "ב־23 במאי"),
                ("רוח-הטומאה", "רוה־הטומאה", {"ח-ה"}, "רוח־הטומאה"),  # a letter beside it read otherwise
                ("אַף-עַל-פִּי", "אף־על-פי", {"ף-ע", "ל-פ"}, "אַף־עַל-פִּי"),  # niqqud in one reading; the second is a hyphen in both
                ("אַף-עַל-פִּי", "אף־על־פי", {"ף-ע"}, "אַף־עַל-פִּי"),  # the second stands low: a hyphen that Tesseract took for a maqaf
                ("אחר-כך באו", "אחר־כך באו", set(), "אחר-כך באו"),  # low, or the picture doesn't settle it
                ("אחר-כך", "אחר-כך", {"ר-כ"}, "אחר-כך"), ("אחר־כך", "אחר-כך", set(), "אחר־כך"),  # the model's own maqaf stays
                ("הרמב-ם כתב", "הרמב־ם כתב", {"ב-ם"}, "הרמב-ם כתב"),  # gershayim, not a maqaf
                ("עמודים 4-6, בית-ספר", "עמודים 4־6, בית־ספר", {"4-6", "ת-ס"}, "עמודים 4-6, בית־ספר"),  # between figures it is none
                ("הגיע - ונסע", "הגיע ־ ונסע", {" - "}, "הגיע - ונסע"), ("אב-גד", "הו־זח", {"ב-ג"}, "אב-גד")):
            with self.subTest(read, high=high):
                self.assertEqual(maqaf_as_seen(read, [(word, 40.0) for word in first.split()], high), right)

    def test_every_line_reader_keeps_the_maqaf(self):
        for settles in (True, False):  # of modern print, and of older print
            for high, right in ((frozenset({"ר-כ"}), "אחר־כך באו"), (frozenset(), "אחר-כך באו")):
                with self.subTest(settles=settles, high=high), mock.patch.object(crnn, "_settles_words", return_value=settles):
                    self.assertEqual(crnn._settled_by(None, LineReading("אחר-כך באו", high=high), [("אחר־כך", 90.0), ("באו", 90.0)]), right)

    def test_a_mostly_latin_line_is_tesseracts(self):
        for first, second, right in (("Blood type: B+", "Blood type: B-", True), ("A+", "A-", True), ("C++", "C44", True), ("Pages 4-6", "Pages 4-6", True), ("24°C", "24°C", False), ("K7-0046-X", "K7-0046-X", False),
                                     ("x + 7 = 15", "x + 7 = 15", False), ("12.50", "12.50", False), ("גרסה Windows 11", "גרסה Windows 11", False), ("27 kg", "27 kg", False), ("2:3 bar", "2.3 bar", False), ("23 L/min", "2.3 L/min", False), ("760 mmHg", "760 mmHg", False), ("(2.3 mbar)", "(2.3 mbar)", False), ("2.3 bar max", "2.3 bar max", True), ("SNN O17", "שלום לכם", False), ("SO", "50", False)):
            with self.subTest(first):
                self.assertEqual(mostly_latin(first, second), right)
        self.assertEqual(latin_line("Part K7-OO46-X, body 98.6*F, B+", "Part K7-0046-X,body 98.6°F, B-"), "Part K7-OO46-X, body 98.6*F, B+")  # not the same words
        self.assertEqual(latin_line("Part K7-OO46-X, body 98.6*F, B+", "Part K7-0046-X, body 98.6°F, B-"), "Part K7-0046-X, body 98.6°F, B+")

    def test_time_zones(self):
        self.check(("שעון: UTC42,UTC4+9,UTC-4.", "שעון: UTC+2, UTC+9, UTC-4.", "שעון: UTC+2, UTC+9, UTC-4."), ("(UTC-+1)", "(UTC+1)", "(UTC+1)"), ("GMT43:30", "GMT+3:30", "GMT+3:30"),
                   ("UTC-3", "UTC", "UTC-3"), ("UTC43", "UTC+7", "UTC43"), ("UTC42, UTC-1, UTC47", "UTC+2, UTC-I1, UTC+7", "UTC+2, UTC-1, UTC+7"), ("UTCH-9", "UTC+9", "UTC+9"))

    def test_a_temperature_has_one_sign(self):
        self.check(("גולן: 8°C, ערבה: 37°C4, גליל: -2°C. המחסן: 4°C4.", "גולן: ,89C+ ערבה: ,379C+ גליל: .2*C- המחסן: .49C+", "גולן: +8°C, ערבה: +37°C, גליל: -2°C. המחסן: +4°C."),
                   ("*5.3°C", "5.0", "+5.3°C"), ("26.2°Cד, 62°C-H", "+26.2*C2, 62+", "+26.2°C, +62°C"), ("6°C", ".69°C+", "+6°C"), ("-5.3°C", "5 .30+", "+5.3°C"), ("0.7°C-", "0:778-", "-0.7°C"), ("37°C", "+379", "+37°C"), ("27°C", "27+", "+27°C"), ("437°C", '37"C+', "+37°C"),
                   ("43°C", '43"C+', "+43°C"), ("43°C", '43"C', "43°C"), ("20-24°C", '20-24"C', "20-24°C"), ("ב-5°C", 'ב-5"C', "ב-5°C"), ("ב-5°C", 'ב-5"C+', "ב-+5°C"), ("26°C", "2690", "26°C"))
        self.check(("בהר: -6°C, בעמק: *-9°C, בים: --12°C.", 'בהר: ,6"C- בעמק: ,9"C+ בים: .12*C+', "בהר: -6°C, בעמק: +9°C, בים: +12°C."), ("+-9°C", '9"C+', "+9°C"),
                   ("21°C", '21"C', "21°C"), ("-6°C", '6"C', "-6°C"), ("-6°C", '8"C+', "-6°C"))
        self.assertEqual(settle("-9°C", '9"C+', [('9"C+', 12.0)]), "+9°C")

    def test_tesseract_settles_nothing_where_it_is_unsure(self):
        self.assertEqual(settle("זיכוי: -61.30", "זיכוי: +61.30", [("זיכוי:", 95.0), ("+61.30", 41.0)]), "זיכוי: +61.30")  # but for a plus
        self.assertEqual(settle("זיכוי: 61.30", "זיכוי: -61.30", [("זיכוי:", 95.0), ("-61.30", 41.0)]), "זיכוי: 61.30")

    def test_a_nought_after_a_prefix_and_a_hyphen(self):
        self.check(("נסגר ב־ס תקלות", "נסגר ב־0 תקלות", "נסגר ב־0 תקלות"), ("ירד ל־ס", "ירד ל־0", "ירד ל־0"), ("סעיף ס", "סעיף ס", "סעיף ס"))

    def test_a_samekh_is_known_before_the_line_is_put_in_order(self):
        self.assertEqual(round_letters("064 ףינo ,31 קנב"), "064 ףינס ,31 קנב")
        self.assertEqual(round_letters("064 ףינ0 ,31 קנב"), "064 ףינס ,31 קנב")
        self.assertEqual(round_letters("0ל דרי .0-ב"), "0ל דרי .0-ב")

    def test_numbers_with_a_sign(self):
        self.assertEqual(signed("+48.20 ו־5 עד 7-9, 03-5550123 −3"), ["+48.20", "-3"])

    def test_the_bar_between_two_fields(self):
        self.check(("שם: נועה טלפון: 12", "שם: נועה | טלפון: 12", "שם: נועה | טלפון: 12"), ("שם: נועה", "| שם: נועה |", "שם: נועה"), ("שפה: רגילה", "שפה: | רגילה", "שפה: רגילה"),
                   ("סניף: עומר ןמספר: 4", "סניף: עומר | מספר: 4", "סניף: עומר | מספר: 4"), ("סניף: עומר ן מספר: 4", "סניף: עומר | מספר: 4", "סניף: עומר | מספר: 4"), ("ומספר: 4", "ומספר: 4", "ומספר: 4"))

    def test_a_unit_follows_its_number(self):
        self.check(("לחץ: bar 1.6. מהירות", "לחץ: 1.6 .bar‏ מהירות", "לחץ: 1.6 bar. מהירות"), ("kW 2,200", "2,200 kW", "2,200 kW"),
                   ("GB RAM 64 ו־GB 2.5 פנויים", "64\u200e GB RAM ו־2.5\u200e GB פנויים", "64 GB RAM ו־2.5 GB פנויים"),
                   ("זרימה: Lmin 35. מתאם V /3 A 12.", "זרימה:\u200e 35 .L/min מתאם\u200e 12 .V/ 3A", "זרימה: 35 L/min. מתאם 12 V /3 A."),
                   ("נייר A3, 160 גרם", "נייר 160 A3, גרם", "נייר A3, 160 גרם"), ("טלפון Nova 15", "טלפון 15 Nova", "טלפון Nova 15"))

    def test_nothing_else_is_taken_over(self):
        self.check(("שלום לכולם", "שלום לכולן", "שלום לכולם"), ("", "שלום", ""), ("שלום", "", "שלום"), ("41 ק\"מ", "47 ק\"מ", "41 ק\"מ"))


if __name__ == "__main__":
    unittest.main()
