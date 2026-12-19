import unittest
from unittest.mock import patch

import heocr
from tests.synth.pdf import PdfPage, TextLine, make_pdf


def fixture(*, shared=True, pair="()"):
    run = f"QA{pair[0]}BOX-7, LAB{pair[1]}"
    width = sum(3 if c == " " else 6 for c in run)
    return make_pdf([PdfPage(lines=[
        TextLine("אחר כך", 250, 780),
        TextLine(run, 253, 780, rtl=False, single_object=shared),
        TextLine("לפני כן", 253 + width + 3 + 39, 780),
    ], remap={pair[1]: pair[0]})])


def glyphs(pair="()", *, both=True):
    # This Type3 test font uses rectangles. The real observer's glyph
    # matching is covered independently in test_pdf_punctuation.
    def observe(page, atoms):
        brackets = sorted(atoms, key=lambda atom: atom.x0)
        if brackets:
            brackets[0].pdf_punctuation = pair[1]
        if both and len(brackets) == 2:
            brackets[1].pdf_punctuation = pair[0]

    return observe


class PdfInlineBracketsTest(unittest.TestCase):
    def test_opt_in_recovers_the_witnessed_round_and_square_pairs(self):
        for pair in ("()", "[]"):
            with self.subTest(pair=pair), patch("heocr.pdf.punctuation.observe", side_effect=glyphs(pair)):
                source = fixture(pair=pair)
                before = heocr.extract(source, ocr=False, pdf_inline_brackets=False)
                after = heocr.extract(source, ocr=False, pdf_inline_brackets=True)
                target = f"לפני כן QA{pair[0]}BOX-7, LAB{pair[1]} אחר כך"
                self.assertEqual(after.text.strip(), target)
                self.assertNotEqual(before.text.strip(), target)
                if pair == "()":
                    self.assertEqual((before.text.strip(), after.text.strip()), heocr.repairs.PDF_INLINE_BRACKETS.example)
                self.assertEqual(before.blocks[0].bbox, after.blocks[0].bbox)
                self.assertEqual([rule["rule"] for rule in after.blocks[0].repairs], ["pdf_inline_brackets"])
                self.assertEqual(heocr.validate(after.to_dict()), [])

    def test_requires_both_glyphs_one_native_object_and_repairs_enabled(self):
        for shared, both, repairs in ((False, True, True), (True, False, True), (True, True, False)):
            with self.subTest(shared=shared, both=both, repairs=repairs), patch(
                "heocr.pdf.punctuation.observe", side_effect=glyphs(both=both),
            ):
                source = fixture(shared=shared)
                before = heocr.extract(source, ocr=False, repairs=repairs, pdf_inline_brackets=False)
                after = heocr.extract(source, ocr=False, repairs=repairs, pdf_inline_brackets=True)
                self.assertEqual(before.to_json(), after.to_json())
