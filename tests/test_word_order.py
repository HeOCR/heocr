"""Word order of short Hebrew lines with English in them (heocr.ocr.wordorder). Every text here is made up.

``put`` lays words out as they stand on the page and hands them over in the order Tesseract gives them."""

import unittest
from unittest import mock

from heocr.ocr import wordorder
from heocr.ocr.tesseract import OcrLine, OcrResult, OcrWord, Tesseract


def put(visual: str, tesseract: str, *, turned: bool = False) -> OcrLine:
    """``visual``: the words from the left edge to the right one, separated by ``|``; ``tesseract``: in its order."""
    boxes, x = {}, 50.0
    for word in visual.split("|"):
        width = 12.0 * len(word)
        boxes[word] = [100.0, x, 130.0, x + width] if turned else [x, 100.0, x + width, 130.0]
        x += width + 14
    words = [OcrWord(text, boxes[text], 90.0 + i) for i, text in enumerate(tesseract.split("|"))]
    bbox = [min(w.bbox[0] for w in words), min(w.bbox[1] for w in words), max(w.bbox[2] for w in words), max(w.bbox[3] for w in words)]
    return OcrLine(" ".join(w.text for w in words), bbox, [w.confidence for w in words], ("1", "1"), words)


class ReadingOrderTest(unittest.TestCase):
    def check(self, visual, tesseract, expected, **kw) -> None:
        line = put(visual, tesseract, **kw)
        by_word = {w.text: w.confidence for w in line.words}
        before = line.text
        changed = wordorder.restore([line])
        self.assertEqual(line.text, expected)
        self.assertEqual(changed, int(expected != before))
        self.assertEqual(line.word_order_restored, expected != before)
        self.assertEqual([w.text for w in line.words], line.text.split(" "))
        self.assertEqual(line.confidences, [by_word[w.text] for w in line.words])

    def test_a_line_read_left_to_right_is_put_back(self) -> None:
        for visual, tesseract, expected in (
            ("Machine|Learning|על|הרצאה", "Machine|Learning|הרצאה|על", "הרצאה על Machine Learning"),
            ("Annual|Report|שנתי|דוח", "Annual|Report|דוח|שנתי", "דוח שנתי Annual Report"),
            ("Annual|Budget|Planning|נושא", "Annual|Budget|Planning|נושא", "נושא Annual Budget Planning"),
            ("(CRM)|ניהול|מערכת", "(CRM)|מערכת|ניהול", "מערכת ניהול (CRM)"),
            ("404|KEN|קניה", "404|KEN|קניה", "קניה KEN 404"),
        ):
            with self.subTest(expected):
                self.check(visual, tesseract, expected)

    def test_a_line_read_right_to_left_is_left_alone(self) -> None:
        for visual, tesseract in (
            ("העובדים|לכל|Microsoft|Teams", "Microsoft|Teams|לכל|העובדים"),
            ("לציבור|Blue|Kite|של|הודעה", "הודעה|של|Blue|Kite|לציבור"),
            ("בטענה|דנה|(Cohen|1998)", "(Cohen|1998)|דנה|בטענה"),  # the citation's year stays behind the name
            ("מתייחסת|הכותבת|Ibid.,|248", "Ibid.,|248|הכותבת|מתייחסת"),
        ):
            with self.subTest(tesseract):
                self.check(visual, tesseract, tesseract.replace("|", " "))

    def test_lines_without_both_scripts_are_never_touched(self) -> None:
        for visual, tesseract in (
            ("הצדדים|בין|ההסכם|תנאי", "תנאי|ההסכם|בין|הצדדים"),
            ("₪|1,250|סכום", "סכום|1,250|₪"),
            ("₪|1,250|סכום", "₪|1,250|סכום"),  # even read left to right: only lines with English are changed
            ("04.11.2026|תאריך:", "תאריך:|04.11.2026"),
            ("Terms|and|Conditions", "Terms|and|Conditions"),
            ("S(t)|=|1/(1+ץt)", "S(t)|=|1/(1+ץt)"),  # a formula with one letter misread as Hebrew
        ):
            with self.subTest(tesseract):
                self.check(visual, tesseract, tesseract.replace("|", " "))

    def test_an_english_sentence_that_quotes_a_hebrew_word_is_left_alone(self) -> None:
        text = "The|word|שלום|opens|every|letter"
        self.check(text, text, text.replace("|", " "))

    def test_a_formula_with_letters_misread_as_hebrew_is_left_alone(self) -> None:
        self.check("Ax|-|צ1i|+|ותן|Axl".replace("Ax|-", "Ax-"), "Ax-|צ1i|+|ותן|Axl", "Ax- צ1i + ותן Axl")
        self.check("3|=|עך|M2", "3|=|עך|M2", "3 = עך M2")

    def test_a_formula_beside_a_hebrew_phrase_is_put_after_it(self) -> None:
        self.check("(xo|=|B)|החזקה|גולדבך", "(xo|=|B)|גולדבך|החזקה", "גולדבך החזקה (xo = B)")
        self.check("C++|למתחילים|קורס", "C++|קורס|למתחילים", "קורס למתחילים C++")

    def test_a_line_on_its_side_is_left_alone(self) -> None:
        self.check("Machine|Learning|על|הרצאה", "Machine|Learning|הרצאה|על", "Machine Learning הרצאה על", turned=True)

    def test_a_number_beside_a_latin_run_stays_on_the_hebrew_side(self) -> None:
        # "Windows 11" and "50 USD" look the same on the page. The second comes out right, the first does not.
        self.check("USD|50|מחיר", "USD|50|מחיר", "מחיר 50 USD")
        self.check("Windows|11|מערכת", "Windows|11|מערכת", "מערכת 11 Windows")


class PageGateTest(unittest.TestCase):
    def engine(self, *results) -> Tesseract:
        engine = Tesseract(["tesseract"], tessdata=None, lang="heb", psm=3, version="tesseract 5", executable_sha256="0", models={})
        self.enterContext(mock.patch.object(Tesseract, "_recognize_call", return_value=mock.Mock(returncode=0, stderr=b"")))
        self.enterContext(mock.patch("heocr.ocr.tesseract.parse_tsv", side_effect=list(results)))
        self.enterContext(mock.patch("pathlib.Path.is_file", return_value=True))
        self.enterContext(mock.patch("pathlib.Path.read_text", return_value=""))
        return engine

    @staticmethod
    def page(text: str) -> OcrResult:
        return OcrResult([put("|".join(text.split()[::-1]), "|".join(text.split())) for _ in range(5)])

    @staticmethod
    def crop() -> OcrResult:  # 22 Latin letters and 4 Hebrew ones: not Hebrew by its own letters
        return OcrResult([put("Annual|Budget|Planning|נושא", "Annual|Budget|Planning|נושא")])

    def read(self, *results) -> str:
        from PIL import Image

        engine = self.engine(*results)
        for n, _ in enumerate(results):
            out = engine.recognize(Image.new("L", (40, 40), 255), psm=3 if n < len(results) - 1 else 7)
        return out.lines[0].text

    def test_a_crop_takes_the_pages_answer(self) -> None:
        self.assertEqual(self.read(self.page("הוועדה דנה בבקשה ומצאה"), self.crop()), "נושא Annual Budget Planning")

    def test_a_crop_read_alone_goes_by_its_own_letters(self) -> None:
        self.assertEqual(self.read(self.crop()), "Annual Budget Planning נושא")

    def test_crops_of_an_english_page_keep_tesseracts_order(self) -> None:
        tie = OcrResult([put("Annual|Report|שנתי|דוח", "Annual|Report|דוח|שנתי")])
        self.assertEqual(self.read(self.page("The committee approved every request"), tie), "Annual Report דוח שנתי")


if __name__ == "__main__":
    unittest.main()
