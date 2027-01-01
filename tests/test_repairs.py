import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import heocr
from heocr import repairs
from heocr.cli import main
from heocr.contract import Block, Cell, Document, Line
from tests.synth.docx import Docx, abstract_num, lvl, num, para
from tests.synth.pdf import PdfPage, lines_block, make_pdf

BULLETED = [" סעיף ראשון", " סעיף שני", " סעיף שלישי"]


def pdf_lines(doc) -> list[str]:
    return [line.text for block in doc.blocks for line in (block.lines or [])]


class OcrDateBracketTest(unittest.TestCase):
    def test_date_shape_and_validation(self) -> None:
        before, after = repairs.OCR_DATE_BRACKET_ORDER.example
        self.assertEqual(repairs.ocr_date_bracket_order(before)[0], after)
        self.assertEqual(repairs.ocr_date_bracket_order(after), (after, {}))
        self.assertEqual(
            repairs.ocr_date_bracket_order("נפתח 29)  בפברואר (2028,")[0],
            "נפתח (29  בפברואר 2028),",
        )
        for text in (
            "נפתח 29) בפברואר (2027",
            "נפתח 6) בחודש (2028",
            "נפתח 9) במרץ (2028.7",
            "נפתח 9) במרץ\n(2028",
            "נפתח [מחר] 9) במרץ (2028",
        ):
            with self.subTest(text=text):
                self.assertEqual(repairs.ocr_date_bracket_order(text), (text, {}))

    def test_a_pointed_date_gets_the_repair_a_bare_date_gets(self) -> None:
        # Marks go onto a pointed page's lines before the repairs run.
        self.assertEqual(repairs.ocr_date_bracket_order("נִפְתַּח 29)  בְּפֶבְּרוּאָר (2028,"),
                         ("נִפְתַּח (29  בְּפֶבְּרוּאָר 2028),", {("U+0029 U+0028", "U+0028 U+0029"): 1}))
        self.assertEqual(repairs.ocr_date_bracket_order("בְּיוֹם 9) בְּמֶרְץ (2028")[0], "בְּיוֹם (9 בְּמֶרְץ 2028)")
        for text in ("נִפְתַּח 29) בְּפֶבְּרוּאָר (2027", "נִפְתַּח 6) בַּחֹדֶשׁ (2028"):
            with self.subTest(text=text):
                self.assertEqual(repairs.ocr_date_bracket_order(text), (text, {}))

    def test_preserves_a_balanced_wrapped_pair_and_pdf_text_layer(self) -> None:
        box = [0, 0, 1, 1]
        middle = "בשעה 9) במרץ (2028 ניפגש"
        for source, rows in (
            ("ocr", ["השער נפתח (אתמול", middle, "ונסכם כרגיל)"]),
            ("ocr", [middle, "המשך שאינו מאוזן("]),
            ("text_layer", [middle]),
        ):
            with self.subTest(source=source, rows=rows):
                text = "\n".join(rows)
                block = Block("paragraph", text, source=source, direction="rtl",
                              lines=[Line(row, box) for row in rows])
                doc = Document("", 0, "pdf", "invented", blocks=[block])
                repairs.repair_ocr_date_brackets(doc)
                self.assertEqual(block.text, text)
                self.assertEqual(pdf_lines(doc), rows)
                self.assertEqual(block.repairs, [])


def bullet_docx() -> bytes:
    d = Docx()
    d.abstracts = [abstract_num(0, [lvl(0, "bullet", "")])]
    d.nums = [num(1, 0)]
    d.body = [para("פריט", num_id=1, ilvl=0)]
    return d.build()


class RuleListTest(unittest.TestCase):
    def test_hebrew_ellipsis_leaves_other_dot_patterns_as_read(self) -> None:
        raw = "בבית... שוב\r\nהשער נפתח...\nList... options\nפריט ....... 22\nקוד 20...23\nדגם... 45\nשדה.... מילוי"
        expected = raw.replace("בבית...", "בבית…").replace("נפתח...", "נפתח…")
        self.assertEqual(repairs.ocr_hebrew_ellipsis(raw), (expected, {("...", "…"): 2}))
        self.assertEqual(repairs.ocr_hebrew_ellipsis(expected), (expected, {}))

    def test_pointed_text_gets_the_repairs_bare_text_gets(self) -> None:
        # Marks go onto a line before these repairs run; a point after the last letter must not hide the letter.
        def point(text, marks="\u05b8\u05bc"):  # qamats and dagesh after every Hebrew letter
            return "".join(ch + marks if "א" <= ch <= "ת" else ch for ch in text)

        def bare(text):
            return "".join(ch for ch in text if not ("\u0591" <= ch <= "\u05c7" and ch not in "\u05be\u05c0\u05c3\u05c6"))

        samples = [
            "בבית... שוב\r\nהשער נפתח...\nList... options\nפריט ....... 22\nקוד 20...23\nדגם... 45\nשדה.... מילוי",
            "(העציץ פרח)\t,שוב באביב ,\r\nהחלון נסגר ,אבל הדלת פתוחה",
            "נעצר (לרגע) ,  והמשיך\nנגמר\n ,ואז התחיל",
            "מחיר 12 ,345 ו־8,900\nעוד 67 , 890\nרשימה (map , compass) פתוחה\nסוף Chapter IX ,\nMaps ,Compasses",
            "שיר־... ועוד! מה? כן; לא: \"ציטוט\" (סוגר) — קו – מקף׃ פסוק׀ סוף׃",
        ]
        for marks in ("\u05b8\u05bc", "\u05b0", "\u05b4\u0591"):
            for text in samples:
                for rule in (repairs.ocr_hebrew_ellipsis, repairs.hebrew_comma_spacing):
                    with self.subTest(rule=rule.__name__, text=text, marks=marks):
                        expected, changes = rule(text)
                        repaired, pointed_changes = rule(point(text, marks))
                        self.assertEqual(bare(repaired), expected)
                        self.assertEqual(sum(pointed_changes.values()), sum(changes.values()))
        self.assertEqual(repairs.ocr_hebrew_ellipsis("רוּחֲךָ... אַשְׁרֵי")[0], "רוּחֲךָ… אַשְׁרֵי")
        self.assertEqual(repairs.hebrew_comma_spacing("הַבַּיִת ,וְהַגַּן")[0], "הַבַּיִת, וְהַגַּן")

    def test_every_rule_is_documented_and_its_example_holds(self) -> None:
        self.assertIn("symbol_font_bullet", repairs.RULES)
        for rule in repairs.RULES.values():
            self.assertTrue(rule.reason and rule.evidence and rule.formats)
            before, after = rule.example
            if rule in (
                repairs.OCR_MARK_SHAPE,
                repairs.LEGACY_HEBREW,
                repairs.PDF_CELL_DATE_ORDER,
                repairs.PDF_SYMBOL_SHAPE,
                repairs.OCR_BOUNDARY_PUNCTUATION,
                repairs.OCR_ADMIN_MARKS,
                repairs.OCR_BULLET_COLON,
                repairs.OCR_UNDERLINED_COMMA,
                repairs.OCR_CONTACT_FIELDS,
                repairs.OCR_LAYER_FIGURES,
                repairs.OCR_CONTACT_SEPARATORS,
                repairs.OCR_DETACHED_HEH,
                repairs.OCR_LATIN_PARENTHESES,
                repairs.OCR_PAIRED_QUOTES,
                repairs.OCR_SLANTED_QUOTES,
                repairs.OCR_REPEATED_HEADING,
                repairs.OCR_HEADING_LETTERS,
                repairs.OCR_HEADER_GRAPHIC,
                repairs.OCR_SMALL_HEADING,
                repairs.OCR_CELL_FINAL_NUN,
                repairs.OCR_STAMP_BORDER,
                repairs.OCR_SCAN_WORD_BOUNDARIES,
                repairs.OCR_RTL_NUMBER_COMMAS,
                repairs.OCR_RAISED_NUMBER,
                repairs.OCR_PERCENTAGE_RANGE_STOP,
                repairs.OCR_FALLING_LIST_NUMBERS,
                repairs.OCR_NUMERIC_ALTERNATIVES,
                repairs.OCR_PRINTED_DOT_LEADERS,
                repairs.PDF_INLINE_BRACKETS,
                repairs.PDF_CELL_SIGN_ORDER,
                repairs.PDF_CELL_AMOUNT_ORDER,
            ):
                continue  # their integration tests supply glyph, layout, or OCR evidence
            repair = getattr(repairs, rule.rule_id)
            if rule == repairs.PDF_BIDI_PUNCTUATION:
                evidence = {i: right for i, (left, right) in enumerate(zip(before, after, strict=True)) if left != right}
                self.assertEqual(repair(before), (before, {}))
                self.assertEqual(repair(before, evidence)[0], after)
            else:
                self.assertEqual(repair(before)[0], after)

    def test_a_letter_code_and_a_range_drawn_from_the_right(self) -> None:
        for text, fixed in {"14-11 A": "A 11–14", "14–11 A": "A 11–14", "A 14-11": "A 11–14", "A\u200f 14-11": "A 11–14",
                            "38-26 C-D": "C-D 26–38"}.items():
            with self.subTest(text):
                self.assertEqual(repairs.ocr_range_order(text), (fixed, {(text, fixed): 1}))
                self.assertEqual(repairs.ocr_range_order(fixed), (fixed, {}))
        for text in ("A 11–14", "11-14 A", "1234-5 B", "B 1234-5", "11-11 A", "71 P", "14-11 kg", "14-11", "A-14-11", "דגם A 14-11", "A 14-11 ס\"מ", ""):
            with self.subTest(text):
                self.assertEqual(repairs.ocr_range_order(text), (text, {}))

    def test_a_range_is_turned_only_in_cells_of_an_rtl_table_read_by_ocr(self) -> None:
        def table(source="ocr", direction="rtl"):
            whole = [{"start": 0, "end": 5, "text": "14-11", "bbox": [10, 10, 40, 20]}]
            apart = [{"start": 0, "end": 2, "text": "38", "bbox": [10, 30, 20, 40]}, {"start": 3, "end": 5, "text": "26", "bbox": [22, 30, 32, 40]}]
            cells = [[Cell("14-11 A", number_boxes=whole), Cell("ענף דמיוני")], [Cell("38-26 C-D", number_boxes=apart), Cell("ענף אחר")]]
            return Block("table", "", cells=cells, source=source, direction=direction)

        doc = SimpleNamespace(blocks=[table(), table(source="text_layer"), table(direction="ltr")])
        repairs.repair_ocr_range_order(doc)
        first, *others = doc.blocks
        self.assertEqual([row[0].text for row in first.cells], ["A 11–14", "C-D 26–38"])
        self.assertEqual([(b["start"], b["end"], b["text"]) for b in first.cells[0][0].number_boxes], [(2, 7, "11–14")])
        self.assertEqual([(b["start"], b["end"], b["text"], b["bbox"][0]) for b in first.cells[1][0].number_boxes], [(4, 6, "26", 22), (7, 9, "38", 10)])
        self.assertEqual({(r["from"], r["to"]) for r in first.repairs}, {("14-11 A", "A 11–14"), ("38-26 C-D", "C-D 26–38")})
        for block in others:
            self.assertEqual((block.cells[0][0].text, block.repairs), ("14-11 A", []))

    def test_bullet_rule_needs_its_evidence(self) -> None:
        self.assertEqual(repairs.symbol_font_bullet("ש")[0], "ש")  # not at line start
        self.assertEqual(repairs.symbol_font_bullet("סעיף")[0], "סעיף")  # no space after it
        self.assertEqual(repairs.symbol_font_bullet("")[0], "•")

    def test_hebrew_comma_spacing_is_local_to_each_line(self) -> None:
        raw = "(העציץ פרח)\t,שוב באביב ,\r\nהחלון נסגר ,אבל הדלת פתוחה"
        repaired, changes = repairs.hebrew_comma_spacing(raw)
        self.assertEqual(repaired, "(העציץ פרח), שוב באביב,\r\nהחלון נסגר, אבל הדלת פתוחה")
        self.assertEqual(sum(changes.values()), 3)
        self.assertEqual(repairs.hebrew_comma_spacing(repaired), (repaired, {}))

    def test_hebrew_comma_spacing_preserves_numbers_and_latin_runs(self) -> None:
        text = "מחיר 12 ,345 ו־8,900\nעוד 67 , 890\nרשימה (map , compass) פתוחה\nסוף Chapter IX ,\nMaps ,Compasses"
        self.assertEqual(repairs.hebrew_comma_spacing(text), (text, {}))

    def test_hebrew_comma_spacing_keeps_the_space_after_a_comma(self) -> None:
        raw = "נעצר (לרגע) ,  והמשיך\nנגמר\n ,ואז התחיל"
        repaired, changes = repairs.hebrew_comma_spacing(raw)
        self.assertEqual(repaired, "נעצר (לרגע),  והמשיך\nנגמר\n, ואז התחיל")
        self.assertEqual(changes[" ,", ","], 1)


class SwitchTest(unittest.TestCase):
    def test_kept_pdf_text_preserves_three_literal_periods(self) -> None:
        raw = "בשביל... ליד העץ"
        body = make_pdf([PdfPage(lines=lines_block([raw]))])
        doc = heocr.extract(body, ocr=False)
        self.assertEqual(doc.pages[0].route, "text_layer")
        self.assertEqual(pdf_lines(doc), [raw])
        self.assertEqual(doc.blocks[0].repairs, [])

    def test_hebrew_comma_spacing_in_kept_pdf_lines(self) -> None:
        raw = "ננעל השער , ונותר הפעמון"
        body = make_pdf([PdfPage(lines=lines_block([raw]))])
        off = heocr.extract(body, ocr=False, repairs=False)
        on = heocr.extract(body, ocr=False)
        self.assertEqual(on.pages[0].route, "text_layer")
        self.assertEqual(pdf_lines(off), [raw])
        self.assertEqual(pdf_lines(on), ["ננעל השער, ונותר הפעמון"])
        self.assertEqual(on.blocks[0].text, on.blocks[0].lines[0].text)
        self.assertEqual(on.blocks[0].repairs[0]["rule"], "hebrew_comma_spacing")
        self.assertEqual(heocr.validate(on.to_dict()), [])

    def test_pdf_bullets_on_and_off(self) -> None:
        body = make_pdf([PdfPage(lines=lines_block(BULLETED))])
        on = heocr.extract(body)
        self.assertEqual([(b.label, b.text) for b in on.blocks], [("•", "סעיף ראשון"), ("•", "סעיף שני"), ("•", "סעיף שלישי")])
        self.assertEqual(on.text.splitlines(), ["• סעיף ראשון", "• סעיף שני", "• סעיף שלישי"])
        self.assertEqual(
            on.blocks[0].repairs,
            [
                {"rule": "symbol_font_bullet", "from": "U+F0A7", "to": "•", "count": 1},
                {"rule": "symbol_font_bullet", "from": "U+F0B7", "to": "•", "count": 2},
            ],
        )
        off = heocr.extract(body, repairs=False)
        self.assertEqual(pdf_lines(off), BULLETED)  # the extracted text, byte for byte
        self.assertEqual([b.repairs for b in off.blocks], [[]])
        self.assertFalse(off.to_dict()["options"]["repairs"])
        self.assertTrue(on.to_dict()["options"]["repairs"])

    def test_docx_bullet_label_on_and_off(self) -> None:
        on = heocr.extract(bullet_docx()).blocks[0]
        self.assertEqual((on.label, on.repairs[0]["from"]), ("•", "U+F0B7"))
        self.assertIn("bullet_symbol_mapped", on.flags)
        off = heocr.extract(bullet_docx(), repairs=False).blocks[0]
        self.assertEqual((off.label, off.repairs), ("", []))

    def test_cli_no_repairs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "doc.pdf"
            path.write_bytes(make_pdf([PdfPage(lines=lines_block(BULLETED[:1]))]))
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                self.assertEqual(main([str(path), "-q", "-f", "json", "--no-repairs"]), 0)
        payload = json.loads(out.getvalue())
        self.assertFalse(payload["options"]["repairs"])
        self.assertEqual(payload["blocks"][0]["text"], BULLETED[0])

    def test_invalid_options_are_rejected(self) -> None:
        payload = heocr.extract(bullet_docx()).to_dict()
        payload["options"] = {"repairs": "yes"}
        self.assertTrue(any("options" in e for e in heocr.validate(payload)))


if __name__ == "__main__":
    unittest.main()
