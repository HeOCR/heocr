"""Invented character maps. No language model, installed fonts or office program needed."""

from __future__ import annotations

import unittest
from unittest.mock import Mock, patch

import heocr
from heocr.legacy_hebrew import LETTERS, suspect_declaration
from heocr.ocr.tesseract import OcrLine, OcrResult
from heocr.pdf.legacy import check
from heocr.pdf.lines import Atom
from tests.synth.pdf import PdfPage, lines_block, make_pdf

PROSE = "שלום לכל הילדים של בית הספר עם חברים חדשים בשנת 2025."
WORDS = ("שלום", "הילדים", "הספר", "חברים", "חדשים", "בשנת")


def western(text, source="cp1255", target="mac_roman"):
    return text.encode(source).decode(target)


def pdf(order="visual", source="cp1255", target="mac_roman"):
    mapping = dict(zip(LETTERS, western(LETTERS, source, target)))
    return make_pdf([PdfPage(lines_block([PROSE]), remap=mapping, stream_order=order, font_name="Orchard")])


def atoms(text, font=1, y=0):
    return [Atom(c, i * 8, y, i * 8 + 8, y + 12, 12, i, run=(font, font)) for i, c in enumerate(text[::-1])]


class LegacyHebrew(unittest.TestCase):
    def test_legacy_office_warns_only_after_conversion(self):
        from tests.synth.cfb import make_cfb
        from tests.synth.docx import Docx, para

        literal = western(PROSE, target="cp1252")
        rtf = rb"{\rtf1\ansi\ansicpg1252 " + PROSE.encode("cp1255") + b"}"
        for body in (make_cfb(["WordDocument"]), rtf):
            with patch("heocr.convert.LibreOffice.find") as office:
                office.return_value.provenance.return_value = {}
                office.return_value.convert.return_value = Docx([para(literal)]).build()
                doc = heocr.extract(body, ocr=False)
                self.assertIn("suspect_hebrew_encoding", doc.flags)
                self.assertIn(literal, doc.text)
                self.assertNotIn("suspect_hebrew_encoding", heocr.extract(body, convert=False).flags)

    def test_mac_hebrew_punctuation_and_digits(self):
        encoded = western(PROSE).translate(str.maketrans(" .025", "†Æ∞≤µ"))
        group = atoms(encoded)
        self.assertIn("legacy_chars", check(group, western_back))
        self.assertEqual("".join(a.text for a in reversed(group)), PROSE)

    def test_short_title_never_borrows_the_body_map(self):
        for title in ("ספרים", "ס פ ר י ם"):
            group = atoms(western(PROSE)) + atoms(western(title), font=2, y=30)
            self.assertTrue(check(group, western_back)["legacy_layer_unusable"])

    def test_dotted_leaders_are_not_a_latin_word(self):
        group = atoms(western(PROSE) + "Æ" * 80)
        self.assertIn("legacy_chars", check(group, western_back))
        self.assertEqual("".join(a.text for a in reversed(group)), PROSE + "." * 80)

    def test_symbol_font_is_not_dos_hebrew(self):
        self.assertEqual(check(atoms("•" * 30), self.fail), {})

    def test_ocr_disagreement_never_changes_letters(self):
        group = atoms(western(PROSE))
        before = [a.text for a in group]
        self.assertTrue(check(group, lambda word: "משהו")["legacy_layer_unusable"])
        self.assertEqual([a.text for a in group], before)

    def test_stream_orders_and_alphabets(self):
        for order in ("logical", "visual"):
            for source, target in (("cp1255", "mac_roman"), ("iso8859_8", "cp1252"), ("cp862", "cp437")):
                with self.subTest(order=order, source=source), patch("heocr.pdf.reader.engine_for") as engine:
                    engine.return_value.recognize.side_effect = [OcrResult([OcrLine(w, [0, 0, 8, 12])]) for w in reversed(WORDS)]
                    doc = heocr.extract(pdf(order, source, target), ocr=False)
                    self.assertEqual(doc.text.strip(), PROSE)
                    self.assertIn("legacy_hebrew_by_ocr", doc.pages[0].flags)
                    self.assertTrue(any(r["rule"] == "legacy_hebrew_by_ocr" for b in doc.blocks for r in b.repairs))

    def test_no_witness_no_guess(self):
        body = pdf()
        doc = heocr.extract(body, ocr=False)
        self.assertIn("legacy_hebrew_layer_unusable", doc.pages[0].flags)
        self.assertTrue(any(u.reason == "legacy_hebrew_layer_unusable" for u in doc.unread))
        self.assertFalse(doc.text.strip())
        raw = heocr.extract(body, repairs=False, ocr=False)
        self.assertNotIn("legacy_hebrew_layer_unusable", raw.pages[0].flags)

    def test_unconfirmed_font_rejects_entire_layer(self):
        first = atoms(western(PROSE))
        second = atoms(western(PROSE), font=2, y=30)
        original = [a.text for a in first + second]
        read = Mock(side_effect=lambda word: "" if word[0].run[1] == 2 else western_back(word))
        result = check(first + second, read)
        self.assertTrue(result["legacy_layer_unusable"])
        self.assertEqual([a.text for a in first + second], original)
        self.assertEqual([r["agreed"] for r in result["legacy_fonts"]], [3, 0])

    def test_unverified_label_does_not_replace_independent_text(self):
        from heocr.pdf import reader

        native = "קבוצת הגן"
        body = make_pdf([PdfPage(lines_block([native, PROSE, PROSE]))])
        page_text = reader.page_text

        # The synthetic atoms run left to right across the paper, digits included.
        printed = western(PROSE.replace("2025", "5202"))

        def mixed(*args, **kwargs):
            text = page_text(*args, **kwargs)
            text.atoms = (atoms(native, y=30) + atoms(printed, font=2, y=60)
                          + atoms(printed, font=2, y=90) + atoms(western("ס פ ר י ם"), font=3, y=120))
            text.chars_total = sum(not a.is_space for a in text.atoms)
            return text

        with patch.object(reader, "page_text", mixed), patch.object(reader, "engine_for") as engine:
            engine.return_value.recognize.side_effect = [OcrResult([OcrLine(w, [0, 0, 8, 12])]) for w in reversed(WORDS)]
            doc = heocr.extract(body, ocr=False)
        self.assertEqual(" ".join(doc.text.split()), " ".join((native, PROSE, PROSE)))
        self.assertEqual(doc.pages[0].route, "text_layer")
        self.assertEqual(doc.pages[0].coverage["status"], "partial")
        self.assertIn("legacy_hebrew_font_unverified", doc.pages[0].flags)
        misses = [u for u in doc.unread if u.reason == "legacy_hebrew_font_unverified"]
        self.assertTrue(misses)
        self.assertTrue(all(u.page == doc.pages[0].index and u.bbox[1] == 120 for u in misses))
        self.assertFalse(heocr.validate(doc.to_dict()))

    def test_isolated_labels_in_a_dense_index(self):
        known = atoms("מפתח הרחובות")
        index = atoms(western(PROSE * 8), font=2, y=30)
        labels = atoms(western("מדרגות שבילים צמתים"), font=3, y=60)
        digits = atoms("789", font=3, y=90)
        group = known + index + labels + digits
        sideways = atoms(western("דקל"), font=2, y=120)
        other = atoms(western("גן"), font=3, y=150)
        result = check(group, western_back, rotated=sideways + other)
        self.assertTrue(result["legacy_unread_boxes"])
        self.assertEqual("".join(a.text for a in reversed(sideways)), "דקל")
        self.assertTrue(all(a.layer_text for a in sideways))
        self.assertTrue(all(a.is_space for a in other))
        self.assertTrue(all(a.is_space for a in labels))
        self.assertEqual("".join(a.text for a in reversed(digits)), "789")
        self.assertEqual("".join(a.text for a in reversed(known)), "מפתח הרחובות")
        self.assertEqual([a for a in group if not a.is_space], [a for a in known + index + digits if not a.is_space])
        self.assertEqual("".join(a.text for a in reversed(index)), PROSE * 8)

    def test_uncertain_body_or_invisible_layer_still_needs_ocr(self):
        for extra, visible in ((PROSE, True), ("מדרגות שבילים צמתים", True), ("ספרים", False)):
            group = atoms("פרחי הגינה") + atoms(western(PROSE * 2), font=2, y=30) + atoms(western(extra), font=3, y=60)
            before = [a.text for a in group]
            result = check(group, lambda w: "" if w[0].run[1] == 3 else western_back(w), visible=visible)
            self.assertTrue(result["legacy_layer_unusable"])
            self.assertEqual([a.text for a in group], before)

    def test_unchanged_other_font_and_combining_mark(self):
        first = atoms(western(PROSE))
        first[-1].text += "\u05b8"
        latin = atoms("École à côté 12%.", font=2, y=30)
        before = [a.text for a in latin]
        self.assertIn("legacy_chars", check(first + latin, western_back))
        self.assertEqual(first[-1].text, "שָ")
        self.assertEqual([a.text for a in latin], before)

    def test_language_or_word_edges_missing(self):
        for text in ("ילדים שמשות ילדים מחברות", "של את ילםדי צםרי עףרו קןרי"):
            read = Mock()
            self.assertTrue(check(atoms(western(text)), read)["legacy_layer_unusable"])
            read.assert_not_called()

    def test_ordinary_prose(self):
        for text in ("À Noël, le café près du théâtre était fermé.", "Příliš žluťoučký kůň úpěl.", "Bugün gökyüzü çok güzel.", "þjóðhátíð í ágúst"):
            self.assertFalse(suspect_declaration(text))
            self.assertEqual(check(atoms(text), self.fail), {})

    def test_declared_charset_preserves_literal(self):
        for text in (PROSE, PROSE[::-1]):
            html = b'<html><head><meta charset="windows-1252"></head><body><p>' + text.encode("cp1255") + b'</p></body></html>'
            doc = heocr.extract(html, ocr=False)
            self.assertIn("suspect_hebrew_encoding", doc.flags)
            self.assertIn(western(text, target="cp1252"), doc.text)
            self.assertIn("UTF-8", doc.unread[0].detail)


def western_back(word):
    return "".join(a.text[0] for a in word).encode("mac_roman").decode("cp1255")
