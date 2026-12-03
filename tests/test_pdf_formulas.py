"""Formulas inside right-to-left lines of a PDF's text layer (``heocr.pdf.formulas``). Lines are given as the page shows them."""

import unittest

import heocr
from heocr.pdf.lines import Atom, logical_text
from tests.synth.pdf import PdfPage, make_pdf, lines_block


def read(shown: str, objects: str = "", fonts: str = "") -> str:
    """The text of a right-to-left line; ``shown`` is the page from left to right. ``objects`` names each character's text
    object, and ``fonts`` its font."""
    return built(shown, objects, fonts)[0]


def built(shown: str, objects: str = "", fonts: str = "") -> tuple[str, str, list[str]]:
    atoms, x = [], 60.0
    for index, ch in enumerate(shown):
        if ch == " ":
            x += 3.0
            continue
        run = (ord(objects[index]), ord(fonts[index]) if fonts else 1) if objects else (0, 0)
        atoms.append(Atom(ch, x, 100.0, x + 5.0, 112.0, 12.0, index, run=run))
        x += 5.01
    return logical_text(atoms, True)


def line(before: str, formula: str, after: str) -> str:
    """How a page shows a Hebrew sentence with a formula, which is drawn left to right."""
    return f"{after[::-1]}{formula}{before[::-1]}"


FORMULAS = [
    "f(K) = K2 − 2", "δ = 4δ − 3", "∆ = 4δ − 3", "x + 2 = 5", "2x − 3 = 7", "c2 = 10 − 3 · 2", "W(K2 − 2) = U(K) · V(K)", "(a + b)2 = a2 + 2ab + b2",
    "a2 − b2 = (a − b)(a + b)", "|a| > |b − 3|", "−3 < t < 4", "sin(2x) + 1 = 0", "x ∈ {0, 1, 3}", "I(m, n) = 4 − 2k", "g(x) = −5", "α = 0.05 / 10 = 0.005",
]


class FormulasTest(unittest.TestCase):
    def test_in_the_middle_at_the_start_and_at_the_end_of_a_line(self) -> None:
        for formula in FORMULAS:
            with self.subTest(formula=formula):
                self.assertEqual(read(line("לפי הספר ", formula, " בכל גן.")), f"לפי הספר {formula} בכל גן.")
                self.assertEqual(read(line("", formula, " היא הנוסחה")), f"{formula} היא הנוסחה")
                self.assertEqual(read(line("בסוף כתוב ", formula, "")), f"בסוף כתוב {formula}")
                self.assertEqual(read(line("הוכחנו כי ", formula, ", וזה ידוע")), f"הוכחנו כי {formula}, וזה ידוע")

    def test_brackets_whose_characters_were_turned(self) -> None:
        # The PDF library gives some brackets of such a line mirrored, or all of them.
        for stored in ("W)K2 − 2( = U)K(", "W(K2 − 2( = U(K)", "W)K2 − 2) = U(K("):
            with self.subTest(stored=stored):
                self.assertEqual(read(line("תחת ", stored, " בגן")), "תחת W(K2 − 2) = U(K) בגן")

    def test_a_formula_typed_number_first_is_read_as_typed(self) -> None:
        # The page shows "x = 8 + 3": the right-to-left line put "3" and "+" in runs of their own, each an object in the PDF.
        for shown, objects, text in (
            ("ןגב x = 8 + 3 יכ", "aaaabbbbbcccdeee", "כי 3 + x = 8 בגן"),
            ("ןגב y = 40 + 12 יכ", "aaaabbbbbbcccddeee", "כי 12 + y = 40 בגן"),
            ("ןגב p = 1.2 + 0.5 יכ", "aaaabbbbbbbcccdddeee", "כי 0.5 + p = 1.2 בגן"),
            ("ןגב x = 9 + 3 + 2 יכ", "aaaabbbbbcccdeeefggg", "כי 2 + 3 + x = 9 בגן"),
        ):
            with self.subTest(text=text):
                self.assertEqual(read(shown, objects), text)

    def test_a_formula_drawn_as_one_run_is_read_left_to_right(self) -> None:
        for shown, objects, fonts, text in (
            ("ןגב x = 8 + 3 יכ", "aaaabbbbbbbbbccc", "", "כי x = 8 + 3 בגן"),  # one object
            ("ןגב f(K) = K2 − 2 יכ", "aaaabbbbbbbbcddddeee", "", "כי f(K) = K2 − 2 בגן"),  # a raised 2: an object of its own
            ("ןגב x = 8 − 3 יכ", "aaaabbbbbcccdeee", "aaaabbbbbcccbaaa", "כי x = 8 − 3 בגן"),  # LaTeX: the minus has its own font
            ("ןגב x = 8 + 3 יכ", "aaaabbcdeefghiii", "", "כי x = 8 + 3 בגן"),  # MathML: each sign has an object
        ):
            with self.subTest(objects=objects):
                self.assertEqual(read(shown, objects, fonts), text)

    def test_known_limit_typed_number_first_with_nothing_to_tell(self) -> None:
        # "3 + x = 8" typed into the line, in a PDF that draws each character by itself or whose objects aren't known. The page
        # shows "x = 8 + 3", it is read that way, and the flag says that the order isn't sure.
        for objects in ("", "abcdefghijklmnop"):
            text, _, flags = built("ןגב x = 8 + 3 יכ", objects)
            self.assertEqual(text, "כי x = 8 + 3 בגן")
            self.assertIn("bidi_ambiguous_ltr_run", flags)

    def test_two_formulas_with_a_word_between(self) -> None:
        self.assertEqual(read(f"{'ןגב'} x + 2 = 5 {'םגו'} y = 7 − 3k {'יכ'}"), "כי y = 7 − 3k וגם x + 2 = 5 בגן")

    def test_a_remark_in_brackets_after_a_number(self) -> None:
        self.assertEqual(read("ןגב (p = 0.048) 1.76 יפ"), "פי 1.76 (p = 0.048) בגן")
        self.assertEqual(read(".(p < 0.001) 44.8%-ל"), "ל-44.8% (p < 0.001).")
        self.assertEqual(read("ןגב DNA — (p<0.001) 15% םעט"), "טעם 15% (p<0.001) — DNA בגן")

    def test_the_bracket_repair_leaves_a_formulas_brackets(self) -> None:
        from heocr import repairs

        for text in ("על פני w ∈ {20, 30} בלבד", "כי 𝑓(𝐾) = 𝐾2 ידוע", "כי Φ(α) = 5 ידוע"):
            with self.subTest(text=text):
                self.assertEqual(repairs.mirror_brackets(text), text)

    def test_a_formula_cut_after_its_relation(self) -> None:
        self.assertEqual(read("y = A · B ≥ n + 2 = ןכל"), "לכן y = A · B ≥ n + 2 =")

    def test_what_only_looks_like_a_formula_stays(self) -> None:
        for shown, text in (
            ("8 = 3 + 5 ןובשחה", "החשבון 5 + 3 = 8"),  # numbers alone, laid out by a right-to-left paragraph
            ("םיקלח 12 - 10 ןיב", "בין 10 - 12 חלקים"),
            ("21:00 - 19:30 העשב", "בשעה 19:30 - 21:00"),
            ("5550187 - 050 ןופלט", "טלפון 050 - 5550187"),
            ("2021 - 2019 םינשב", "בשנים 2019 - 2021"),
            ("5% + 12% היילעה", "העלייה 12% + 5%"),
            ("7 = ב זאו ,5 = א ןמסנ", "נסמן א = 5, ואז ב = 7"),
            ("8 kg = 10 − 2 לקשמה", "המשקל 2 − 8 kg = 10"),  # a unit is no variable
            ("הרתיה = Q ןאכ", "כאן Q = היתרה"),
            ("t < 4 > 3− ללכה", "הכלל −3 > t < 4"),  # "−3 < t < 4", typed: the sign and the number went to the right
            ("Δ| < 5| גוזה", "הזוג |Δ| < 5"),
            ("50=(BB)לכ", "כל(BB)=50"),
            ("Z = 6.69 + הובג", "גבוה + Z = 6.69"),
        ):
            with self.subTest(text=text):
                self.assertEqual(read(shown).replace(")BB(", "(BB)"), text)

    def test_on_a_page(self) -> None:
        texts = ["הגן נפתח בבוקר, ושביל מוביל אל הבריכה.", "לפי הספר x + 2 = 5 בכל גן.", "המחיר 10 - 12 שקלים ביום 12.3.2027."]
        doc = heocr.extract(make_pdf([PdfPage(lines=lines_block(texts))]), ocr=False)
        self.assertEqual(doc.text.split("\n")[:3], texts)
        self.assertEqual(heocr.validate(doc.to_dict()), [])

    def test_typed_and_drawn_on_a_page(self) -> None:
        # Both lines look the same on the page; the first is drawn in the direction runs of "כי 3 + x = 8 בגן", the second as a whole.
        words = lines_block(["הגן נפתח בבוקר, ושביל מוביל אל הבריכה.", "הספר מונח על השולחן שליד החלון, ויש בו 8 + 3 = x דפים."])
        codes = {ch: i + 1 for i, ch in enumerate(sorted({ch for line in words for ch in line.text}))}
        drawn = []
        for y, pieces in ((700, ["x = 8", " + ", "3"]), (670, ["x = 8 + 3"])):
            x = 300.0
            for piece in ["םגו ", *pieces, " ןכל"]:
                drawn.append(f"BT /F1 12 Tf 1 0 0 1 {x:g} {y} Tm <{''.join(f'{codes[ch]:02X}' for ch in piece)}> Tj ET")
                x += sum(3 if ch == " " else 6 for ch in piece)
        doc = heocr.extract(make_pdf([PdfPage(lines=words, vector_paths=drawn)]), ocr=False)
        self.assertEqual([line for line in doc.text.split("\n") if "לכן" in line], ["לכן 3 + x = 8 וגם", "לכן x = 8 + 3 וגם"])


if __name__ == "__main__":
    unittest.main()
