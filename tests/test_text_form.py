"""Output text forms (``extract(text_form=...)``, ``--text-form``). Invented strings only."""

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import heocr
from heocr import text_form as T
from heocr.contract import Block, Cell, Document, Line

ALEF, BET, GIMEL, DALET, HE, VAV, YOD, LAMED, MEM, SHIN, TAV = "אבגדהוילמשת"
DAGESH, PATAH, QAMATS, SHIN_DOT = "\u05BC", "\u05B7", "\u05B8", "\u05C1"
GERESH, GERSHAYIM, MAQAF = "\u05F3", "\u05F4", "\u05BE"


def page(body: str) -> bytes:
    return ('<!DOCTYPE html><html lang="he" dir="rtl"><head><meta charset="utf-8"><title>t</title></head>'
            f"<body>{body}</body></html>").encode()


def scored_word(text: str, start: int, scores: list[float]) -> dict:
    return {"text": text, "start": start, "end": start + len(text), "confidence": min(scores),
            "letter_confidences": list(scores), "letter_margins": list(scores),
            "letter_blank_confidences": list(scores)}


def record(blocks) -> Document:
    return Document(sha256="0" * 64, size=1, format="html", format_evidence="test", blocks=list(blocks))


class MappingTest(unittest.TestCase):
    def test_forms_and_invalid(self) -> None:
        self.assertEqual(T.FORMS, ("as_read", "nfc", "unicode"))
        for bad in ("", "NFC", "nfd", "teamim", None):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                T.apply("שלום", bad)

    def test_as_read_is_identity(self) -> None:
        text = f"\uFB2A\u05F0 {BET}'{GIMEL} a-b"
        self.assertEqual(T.apply_with_map(text, "as_read"), (text, list(range(len(text) + 1))))

    def test_yiddish_ligatures_become_letters(self) -> None:
        self.assertEqual(T.apply("\u05F0", "nfc"), VAV + VAV)
        self.assertEqual(T.apply("\u05F1", "nfc"), VAV + YOD)
        self.assertEqual(T.apply("\u05F2", "nfc"), YOD + YOD)
        # The canonical yod-yod-patah presentation form ends as letters too.
        self.assertEqual(T.apply("\uFB1F", "nfc"), YOD + YOD + PATAH)

    def test_canonical_presentation_forms_decompose(self) -> None:
        self.assertEqual(T.apply("\uFB2A", "nfc"), SHIN + SHIN_DOT)
        self.assertEqual(T.apply("\uFB31", "nfc"), BET + DAGESH)
        self.assertEqual(T.apply("\uFB1D", "nfc"), YOD + "\u05B4")

    def test_compatibility_presentation_forms(self) -> None:
        wide = dict(zip("\uFB21\uFB22\uFB23\uFB24\uFB25\uFB26\uFB27\uFB28", "אדהכלםרת"))
        for form, letter in wide.items():
            with self.subTest(form=hex(ord(form))):
                self.assertEqual(T.apply(form, "nfc"), letter)
        self.assertEqual(T.apply("\uFB20", "nfc"), "ע")
        self.assertEqual(T.apply("\uFB29", "nfc"), "+")
        self.assertEqual(T.apply("\uFB4F", "nfc"), ALEF + LAMED)

    def test_nfc_reorders_marks(self) -> None:
        # A dagesh written before a patah: NFC puts the patah (class 17) before the dagesh (class 21).
        text = f"{BET}{DAGESH}{PATAH}{YOD}{TAV}"
        new, index = T.apply_with_map(text, "nfc")
        self.assertEqual(new, f"{BET}{PATAH}{DAGESH}{YOD}{TAV}")
        self.assertEqual((index[0], index[3], index[5]), (0, 3, 5))

    def test_nfc_keeps_ascii_signs(self) -> None:
        text = f"{GIMEL}'{DALET} {HE}\"{MEM} {ALEF}-{BET}"
        self.assertEqual(T.apply(text, "nfc"), text)

    def test_unicode_signs_between_hebrew_letters(self) -> None:
        self.assertEqual(T.apply(f"{GIMEL}'{DALET}", "unicode"), f"{GIMEL}{GERESH}{DALET}")
        self.assertEqual(T.apply(f"{GIMEL}\u2019", "unicode"), GIMEL + GERESH)
        self.assertEqual(T.apply(f"{GIMEL}{QAMATS}'", "unicode"), GIMEL + QAMATS + GERESH)

    def test_a_single_quote_that_closes_a_quotation_is_no_geresh(self) -> None:
        for text, expected in (
            ("הוא אמר 'שלום' לכולם", "הוא אמר 'שלום' לכולם"),
            ("השיר \u2018שלום עולם\u2019 נכתב", "השיר \u2018שלום עולם\u2019 נכתב"),
            ("'צ'יפס' וגם ג' בלי מירכאות", f"'צ{GERESH}יפס' וגם ג{GERESH} בלי מירכאות"),
            ("צה''ל", "צה''ל"),  # two apostrophes for gershayim stay two
        ):
            with self.subTest(text=text):
                self.assertEqual(T.apply(text, "unicode"), expected)
        self.assertEqual(T.apply(f"{HE}{MEM}\"{LAMED}", "unicode"), f"{HE}{MEM}{GERSHAYIM}{LAMED}")
        self.assertEqual(T.apply(f"{HE}{PATAH}\u201D{LAMED}", "unicode"), f"{HE}{PATAH}{GERSHAYIM}{LAMED}")
        self.assertEqual(T.apply(f"{ALEF}-{BET}-{GIMEL}", "unicode"), f"{ALEF}{MAQAF}{BET}{MAQAF}{GIMEL}")

    def test_unicode_leaves_signs_outside_hebrew_context(self) -> None:
        for text in ("don't", "a-b", f"\"{ALEF}{BET}\"", f"{ALEF} - {BET}", f"{ALEF}-1", "12-3",
                     f"'{ALEF}", f"{ALEF}\" {BET}", f"{ALEF}{BET}: {GIMEL}"):
            with self.subTest(text=text):
                self.assertEqual(T.apply(text, "unicode"), text)

    def test_colon_stays_colon(self) -> None:
        self.assertNotIn("\u05C3", T.apply(f"{ALEF}{BET}:", "unicode"))

    def test_map_covers_every_boundary(self) -> None:
        text = f"\u05F2{VAV}\uFB4F {BET}{DAGESH}{PATAH}"
        new, index = T.apply_with_map(text, "unicode")
        self.assertEqual(len(index), len(text) + 1)
        self.assertEqual((index[0], index[-1]), (0, len(new)))
        self.assertEqual(index, sorted(index))
        self.assertEqual(new[index[4]:], f"{BET}{PATAH}{DAGESH}")


class DocumentTest(unittest.TestCase):
    def test_spans_follow_a_length_change(self) -> None:
        word_one, word_two = "\u05F0" + LAMED, f"{SHIN}{LAMED}{VAV}{MEM}"
        text = f"{word_one} {word_two}"
        line = Line(text=text, bbox=[0, 0, 10, 10],
                    words=[scored_word(word_one, 0, [90.0, 80.0]), scored_word(word_two, 3, [70.0, 75.0, 95.0, 85.0])],
                    number_boxes=[{"text": word_two, "start": 3, "end": 7, "bbox": [1, 1, 2, 2]}])
        line._word_source = text
        block = Block(kind="text", text=text, lines=[line], source="ocr", ocr={"status": "unverified"},
                      note_refs=[{"kind": "footnote", "id": "1", "offset": 7}],
                      bidi_runs=[{"start": 3, "end": 7, "direction": "rtl", "kind": "run"}])
        doc = record([block])
        T.apply_to_document(doc, "nfc")

        self.assertEqual(block.text, f"{VAV}{VAV}{LAMED} {word_two}")
        self.assertEqual(block.note_refs[0]["offset"], 8)
        self.assertEqual((block.bidi_runs[0]["start"], block.bidi_runs[0]["end"]), (4, 8))
        first, second = line.words
        self.assertEqual((first["text"], first["start"], first["end"]), (VAV + VAV + LAMED, 0, 3))
        self.assertEqual(first["letter_confidences"], [90.0, 90.0, 80.0])
        self.assertEqual(first["confidence"], min(first["letter_confidences"]))
        self.assertEqual((second["text"], second["start"], second["end"]), (word_two, 4, 8))
        self.assertEqual(line.number_boxes[0]["start"], 4)
        self.assertEqual(line._word_source, line.text)
        line._align_words()  # a later alignment keeps both words
        self.assertEqual(len(line.words), 2)
        out = doc.to_dict()
        self.assertEqual(heocr.validate(out), [])
        self.assertEqual(out["options"]["text_form"], "nfc")
        self.assertEqual(len(out["blocks"][0]["lines"][0]["words"]), 2)
        self.assertEqual(out["blocks"][0]["lines"][0]["number_boxes"][0]["text"], word_two)

    def test_cells_and_plain_blocks(self) -> None:
        cell = Cell(text=f"\u05F2{ALEF} {BET}'", list_label_spans=[{"start": 3, "end": 5}],
                    readings=[{"model": "m", "text": f"{BET}'", "confidence": 50}])
        table = Block(kind="table", cells=[[cell]])
        para = Block(kind="list_item", text=f"{ALEF}-{BET}", label=f"{GIMEL}'")
        doc = record([table, para])
        doc._plain_blocks = (para,)  # shared with doc.blocks: respelled once
        T.apply_to_document(doc, "unicode")
        self.assertEqual(cell.text, f"{YOD}{YOD}{ALEF} {BET}{GERESH}")
        self.assertEqual(cell.list_label_spans, [{"start": 4, "end": 6}])
        self.assertEqual(cell.readings[0]["text"], BET + GERESH)
        self.assertEqual((para.text, para.label), (f"{ALEF}{MAQAF}{BET}", GIMEL + GERESH))
        self.assertEqual(heocr.validate(doc.to_dict()), [])

    def test_as_read_leaves_document_untouched(self) -> None:
        line = Line(text=f"\u05F0{LAMED} {GIMEL}'", bbox=[0, 0, 1, 1])
        doc = record([Block(kind="text", text=line.text, lines=[line])])
        before = doc.to_json()
        T.apply_to_document(doc, "as_read")
        self.assertEqual(doc.to_json(), before)
        self.assertNotIn("text_form", doc.options)


class ExtractTest(unittest.TestCase):
    BODY = page(f"<p>\u05F2{VAV}{MEM} {HE}{MEM}\"{LAMED} {GIMEL}'{DALET} {ALEF}-{BET} \uFB2A{MEM}: {SHIN}</p>"
                f"<table><tr><td>\u05F0{VAV}-{DALET}</td><td>\uFB21{BET}</td></tr></table>")

    def test_default_is_byte_identical_to_as_read(self) -> None:
        default = heocr.extract(self.BODY)
        explicit = heocr.extract(self.BODY, text_form="as_read")
        self.assertEqual(default.to_json(), explicit.to_json())
        self.assertNotIn("text_form", default.options)
        self.assertIn("\u05F2", default.text)
        self.assertIn("\uFB2A", default.text)
        self.assertIn(f"{GIMEL}'", default.text)

    def test_nfc_and_unicode_through_extract(self) -> None:
        nfc = heocr.extract(self.BODY, text_form="nfc")
        uni = heocr.extract(self.BODY, text_form="unicode")
        for doc, form in ((nfc, "nfc"), (uni, "unicode")):
            self.assertEqual(heocr.validate(doc.to_dict()), [])
            self.assertEqual(doc.options["text_form"], form)
            self.assertFalse(any(0xFB1D <= ord(c) <= 0xFB4F or c in "\u05F0\u05F1\u05F2" for c in doc.text))
        self.assertIn(f"{GIMEL}'{DALET}", nfc.text)
        self.assertIn(f"{GIMEL}{GERESH}{DALET}", uni.text)
        self.assertIn(f"{HE}{MEM}{GERSHAYIM}{LAMED}", uni.text)
        self.assertIn(f"{ALEF}{MAQAF}{BET}", uni.text)
        self.assertIn(f"{MEM}:", uni.text)
        cells = [c.text for b in uni.blocks for row in b.cells or [] for c in row]
        self.assertEqual(cells, [f"{VAV}{VAV}{VAV}{MAQAF}{DALET}", ALEF + BET])

    def test_invalid_form_raises(self) -> None:
        with self.assertRaises(ValueError):
            heocr.extract(self.BODY, text_form="nfkc")


class CliTest(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        self.input = self.dir / "input.html"
        self.input.write_bytes(ExtractTest.BODY)

    def test_flag_reaches_extract(self) -> None:
        import heocr.cli

        doc = heocr.extract(self.input)
        for args, form in (([], "as_read"), (["--text-form", "nfc"], "nfc"), (["--text-form", "unicode"], "unicode")):
            with self.subTest(form=form), mock.patch.object(heocr.cli, "extract", return_value=doc) as extract, \
                    contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(heocr.cli.main([str(self.input), *args, "-q"]), 0)
            self.assertEqual(extract.call_args.kwargs["text_form"], form)

    def test_flag_end_to_end_and_bad_value(self) -> None:
        from heocr.cli import main

        out = self.dir / "out.json"
        with contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(main([str(self.input), "--text-form", "unicode", "-o", str(out)]), 0)
        record = json.loads(out.read_text(encoding="utf-8"))
        self.assertEqual(record["options"]["text_form"], "unicode")
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            main([str(self.input), "--text-form", "nfkc"])


if __name__ == "__main__":
    unittest.main()
