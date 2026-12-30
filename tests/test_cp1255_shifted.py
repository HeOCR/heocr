"""The private-use shift and the separately witnessed Western character map."""

import unittest
from unittest.mock import patch


import heocr
from heocr.ocr.tesseract import OcrLine, OcrResult
from tests.synth.pdf import PdfPage, lines_block, make_pdf

HEBREW = "אבגדהוזחטיךכלםמןנסעףפץצקרשת"
LINES = [
    "המציע יגיש את הצעתו עד המועד הקבוע במסמכי המכרז",
    "ולא יאוחר מן התאריך שנקבע לכך בהודעה לכל המציעים",
    "הצעה שתוגש לאחר המועד לא תידון ותוחזר למגישה",
    "על המציע לצרף את כל המסמכים הנדרשים בסעיף זה",
]


def shifted(kind: str) -> dict[str, str]:
    """A ToUnicode remap that writes every Hebrew letter as its cp1255 byte (Latin-1 or U+F000 + byte)."""
    return {ch: chr((0xF000 if kind == "pua" else 0) + ch.encode("cp1255")[0]) for ch in HEBREW}


def read(page, **kwargs):
    doc = heocr.extract(make_pdf([page]), ocr=False, **kwargs)
    assert heocr.validate(doc.to_dict()) == []
    return doc


class ShiftedFontTest(unittest.TestCase):
    def test_private_use_font_reads_as_hebrew(self) -> None:
        plain = read(PdfPage(lines=lines_block(LINES)))
        doc = read(PdfPage(lines=lines_block(LINES), remap=shifted("pua")))
        self.assertEqual(doc.text, plain.text)
        self.assertIn("font_cp1255_shifted", doc.flags)
        self.assertIn("font_cp1255_shifted", doc.pages[0].flags)
        self.assertEqual(doc.pages[0].page_class, "T1")
        self.check_log(doc, "cp1255_shifted_font", "U+F0F9")

    def test_latin1_requires_the_print_even_when_the_font_statistics_match(self) -> None:
        page = PdfPage(lines=lines_block(LINES), remap=shifted("latin1"))
        unverified = read(page)
        self.assertIn("legacy_hebrew_layer_unusable", unverified.pages[0].flags)
        self.assertFalse(unverified.text.strip())
        # The fixture draws rectangles. Supply what a recognizer would see
        # in the first distinct word crops, from the left edge of the line.
        with patch("heocr.pdf.reader.engine_for") as engine:
            engine.return_value.recognize.side_effect = [
                OcrResult([OcrLine(w, [0, 0, 8, 12])]) for w in reversed(LINES[0].split()) if len(w) >= 4
            ]
            doc = read(page)
        self.assertEqual(doc.text, read(PdfPage(lines=lines_block(LINES))).text)
        self.assertIn("legacy_hebrew_by_ocr", doc.pages[0].flags)
        self.assertEqual(doc.pages[0].page_class, "T1")
        self.check_log(doc, "legacy_hebrew_by_ocr", "U+00F9")

    def check_log(self, doc, rule, code):
        logged = [r for b in doc.blocks for r in b.repairs if r["rule"] == rule]
        self.assertEqual(sum(r["count"] for r in logged), sum(1 for line in LINES for ch in line if ch in HEBREW))
        self.assertIn({"rule": rule, "from": code, "to": "ש"}, [{k: r[k] for k in ("rule", "from", "to")} for r in logged])

    def test_repairs_off_keeps_the_codes(self) -> None:
        doc = read(PdfPage(lines=lines_block(LINES), remap=shifted("latin1")), repairs=False)
        self.assertNotIn("font_cp1255_shifted", doc.flags)
        self.assertIn("ù", doc.text)

    def test_latin_text_with_accents_is_not_shifted(self) -> None:
        french = ["Le soumissionnaire déposera son offre à la date prévue dans le dossier", "Une offre déposée après la date ne sera pas examinée ni ouverte", "Le candidat joindra tous les documents exigés à cet article précis"]
        doc = read(PdfPage(lines=lines_block(french, right=545)))
        self.assertNotIn("font_cp1255_shifted", doc.flags)
        self.assertIn("déposera", doc.text)

    def test_too_few_words_are_not_evidence(self) -> None:
        doc = read(PdfPage(lines=lines_block(["המציע יגיש"]), remap=shifted("latin1")))
        self.assertNotIn("font_cp1255_shifted", doc.flags)


if __name__ == "__main__":
    unittest.main()
