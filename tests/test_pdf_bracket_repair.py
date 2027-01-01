"""Invented PDF regressions for the bracket decisions in issue #131."""

import unittest
from unittest.mock import patch

import heocr
from heocr import repairs
from heocr.contract import Block, Document, Line
from heocr.pdf.reader import _repair_latin_wraps, _repair_rtl_brackets, _repair_turned_pairs, _repair_witnessed_punctuation, read_t1
from heocr.pdf.tables import CellRepairs
from heocr.pdf.lines import build_lines
from tests.synth.pdf import PdfPage, TextLine, lines_block, make_pdf
from tests.test_pdf_lines import WORD_SPACE, visual


class PdfBracketRepairTest(unittest.TestCase):
    def test_two_printed_brackets_across_lines_of_a_hebrew_reference(self):
        for end in ("בישיבה מיום 10/12/2030 ) לראשונה.", "בישיבה האחרונה ) לראשונה."):
            expected = ["בפרק 17 נפתח הגן לקהל ( לפי החלטת הוועד", end]
            source = make_pdf([PdfPage(lines=lines_block(expected, leading=14))])

            def observe(page, atoms):
                marks = sorted((a for a in atoms if a.text in "()"), key=lambda a: a.y0)
                for atom, mark in zip(marks, "()"):
                    atom.pdf_punctuation = mark

            with self.subTest(end=end), patch("heocr.pdf.punctuation.observe", side_effect=observe):
                raw = heocr.extract(source, ocr=False, repairs=False)
                self.assertEqual(raw.text.splitlines(), [s.translate(str.maketrans("()", ")(")) for s in expected])
                doc = heocr.extract(source, ocr=False)
                self.assertEqual(doc.text.splitlines(), expected)
                self.assertEqual([line.text for line in doc.blocks[0].lines], expected)
                self.assertEqual(sum(r["count"] for r in doc.blocks[0].repairs if r["rule"] == "pdf_bidi_punctuation"), 2)
                self._assert_idempotent(doc)

    def test_no_wrap_inference_from_one_glyph_or_unrelated_brackets(self):
        for first, second, mark in (
            ("בסעיף 42 )לפי הספר", "החדש( הוסבר הכל.", None),
            ("בסעיף 42 )לפי הספר", "החדש( הוסבר הכל.", "("),
            ("בסעיף 42 (לפי הספר", "החדש) הוסבר הכל.", ")"),
            ("בסעיף 42 )לפי הספר", "החדש( הוסבר הכל (שוב).", ")"),
            ("בסעיף 42 )לפי הספר", "Volume 3( הוסבר הכל.", ")"),
            ("א) סעיף ראשון", "ב) סעיף שני", ")"),
        ):
            with self.subTest(first=first, second=second, mark=mark):
                opening, closing = (next(i for i, c in enumerate(s) if c in "()") for s in (first, second))
                a = Line(first, [20, 12, 120, 24], _pdf_brackets={opening: "("})
                b = Line(second, [20, 26, 120, 38], _pdf_brackets={closing: mark} if mark else {})
                block = Block("text", first + "\n" + second, source="text_layer", lines=[a, b], direction="rtl")
                _repair_witnessed_punctuation(Document("0" * 64, 0, "pdf", "signature", blocks=[block]))
                self.assertEqual((a.text, b.text, block.repairs), (first, second, []))

    def test_wrapped_note_under_a_list_label_stays_in_its_column(self):
        for left, top, expected in ((110, 25, True), (245, 25, False), (110, 85, False)):
            with self.subTest(left=left, top=top):
                a = Line("7. בדקנו )לפי הערת", [20, 12, 200, 24], _pdf_brackets={9: "("})
                b = Line("המחבר) את המפה.", [left, top, left + 65, top + 12], _pdf_punctuation={5: ")"})
                block = Block("text", a.text + "\n" + b.text, source="text_layer", lines=[a, b], direction="rtl")
                _repair_witnessed_punctuation(Document("0" * 64, 0, "pdf", "signature", blocks=[block]))
                self.assertEqual(a.text, "7. בדקנו (לפי הערת" if expected else "7. בדקנו )לפי הערת")

    def test_mixed_cell_uses_witnesses_only_when_the_brackets_balance(self):
        atoms = visual(")FM", WORD_SPACE, "-", WORD_SPACE, "תורעה)")
        atoms[0].pdf_punctuation = ")"
        atoms[-1].pdf_punctuation = "("
        ledger = CellRepairs()
        self.assertEqual(ledger.text(atoms, True), "(הערות - FM)")
        self.assertEqual(ledger.punctuation[(")", "(")], 1)
        self.assertEqual(CellRepairs(on=False).text(atoms, True), ")הערות - FM)")
        atoms[0].pdf_punctuation = "("
        self.assertEqual(CellRepairs().text(atoms, True), ")הערות - FM)")

    def test_witnessed_brackets_in_a_list_of_latin_references(self):
        # The line is built again to match its glyphs to its text: in the order of the list, not as it is shown.
        atoms = visual("Elm", WORD_SPACE, "Oak", WORD_SPACE, ";", 0.3, ")2010(")
        for atom in atoms:
            if atom.text in "()":
                atom.pdf_punctuation = atom.text
        self.assertEqual(CellRepairs().text(atoms, True), "(2010); Elm Oak")
        doc = Document("0" * 64, 0, "pdf", "signature")
        read_t1(doc, 0, build_lines(atoms, rtl=True))
        _repair_witnessed_punctuation(doc)
        self.assertEqual(doc.blocks[0].text, "(2010); Elm Oak")

    def test_slash_reference_can_cross_aligned_single_line_blocks(self):
        first = "לפי הכתוב )/ABC"
        second = "DEF( נוספה הערה"

        def block(text, bbox):
            return Block("text", text, source="text_layer", page=0, direction="rtl", bbox=bbox,
                         lines=[Line(text, bbox)])

        for next_bbox, expected in (([100, 111, 200, 123], ["לפי הכתוב (ABC/", "DEF) נוספה הערה"]),
                                    ([100, 131, 200, 143], [first, second]),
                                    ([220, 111, 320, 123], [first, second])):
            with self.subTest(next_bbox=next_bbox):
                blocks = [block(first, [100, 100, 200, 112]), block(second, next_bbox)]
                doc = Document("0" * 64, 0, "pdf", "signature", blocks=blocks)
                _repair_latin_wraps(doc)
                self.assertEqual([item.text for item in blocks], expected)
                self.assertEqual([item.lines[0].text for item in blocks], expected)

    def test_short_pdf_repairs_complete_inline_pairs_without_document_votes(self):
        expected = ["לפי השלט הישן (1746) התחיל המופע ליד הנהר.",
                    "הזמנו מקום (שורה 47) עבור הקבוצה הירוקה."]
        source = make_pdf([PdfPage(lines=lines_block(expected))])
        off = heocr.extract(source, ocr=False, repairs=False)
        self.assertEqual(off.text.splitlines(), [line.translate(str.maketrans("()", ")(")) for line in expected])
        doc = heocr.extract(source, ocr=False)
        self.assertEqual(doc.text.splitlines(), expected)
        self.assertIn("brackets_mirrored", doc.blocks[0].flags)
        self._assert_idempotent(doc)

    def test_document_mirroring_keeps_a_year_and_its_latin_parenthetical(self):
        # Three Hebrew-only votes trigger the document pass. Keep this mixed
        # line in the same paragraph as another pair that needs that pass.
        expected = [
            "הכניסה (מצד הגן) פתוחה.",
            "הציוד (ליד השער) מוכן.",
            "נפגשנו בשנת 2018 (Garden Workshop), ליד הנהר.",
            "המופע (באולם הקטן) נמשך.",
        ]
        mixed = expected[2].translate(str.maketrans("()", "﹙﹚"))
        data = make_pdf([PdfPage(lines=lines_block(expected[:2])),
                         PdfPage(lines=lines_block([mixed, expected[3]]), remap={"﹙": ")", "﹚": ")"})])
        doc = heocr.extract(data, ocr=False)
        self.assertEqual(doc.text.splitlines(), expected)
        mixed_block = doc.blocks[-1]
        self.assertEqual(sum(change["count"] for change in mixed_block.repairs), 2)
        self._assert_idempotent(doc)

    def test_document_mirroring_keeps_a_pair_the_line_settled(self):
        # PDFium gives both brackets of the line with Latin words one name, and the line puts them right from their place. The
        # document pass, which the other lines ask for, must not turn them again.
        expected = [
            "הכניסה (מצד הגן) פתוחה.",
            "הציוד (ליד השער) מוכן.",
            "הספסל (מתחת לעץ) נצבע.",
            "השביל (מאחורי הבית) נסלל.",
            'המונח "deep garden" (גינה עמוקה) חדש.',
            "המופע (באולם הקטן) נמשך.",
        ]

        def witness(page, atoms):  # what the glyphs say of that pair in Chrome's and LibreOffice's PDFs
            row = sorted({atom.y0 for atom in atoms if atom.text in "()"})[4]
            pair = sorted((atom for atom in atoms if atom.text in "()" and atom.y0 == row), key=lambda atom: -atom.x0)
            for atom, mark in zip(pair, "()", strict=True):
                atom.pdf_punctuation = mark

        data = make_pdf([PdfPage(lines=lines_block(expected))])
        for seen in (None, witness):
            with self.subTest(witnessed=bool(seen)), patch("heocr.pdf.punctuation.observe", side_effect=seen):
                doc = heocr.extract(data, ocr=False)
                self.assertEqual(doc.text.splitlines(), expected)
                self._assert_idempotent(doc)

    def test_settled_pairs_do_not_outvote_the_document(self):
        expected = [
            "הכניסה (מצד הגן) פתוחה.",
            "הציוד (ליד השער) מוכן.",
            "הספסל (מתחת לעץ) נצבע.",
            "השביל (מאחורי הבית) נסלל.",
            'המונח "deep garden" (גינה עמוקה) חדש.',
            'המונח "stone path" (שביל אבן) ישן.',
        ]
        # On a page of its own, a bracket whose pair is not on the line: only the document tells how the layer names it.
        alone = "הנמצאת ליד השער) חלקה ויפה."

        def witness(page, atoms):
            brackets = [atom for atom in atoms if atom.text in "()"]
            for row in sorted({atom.y0 for atom in brackets})[4:]:
                for atom, mark in zip(sorted((a for a in brackets if a.y0 == row), key=lambda a: -a.x0), "()"):
                    atom.pdf_punctuation = mark

        # With a table on the page, its lines are built again after their glyphs have been seen.
        table = [(200, y, 400, y) for y in (300, 330, 360)] + [(x, 300, x, 360) for x in (200, 300, 400)]
        cells = [TextLine(word, right, y) for word, right, y in (("שם", 390, 340), ("גיל", 290, 340), ("דנה", 390, 310), ("7", 290, 310))]
        data = make_pdf([PdfPage(lines=[*lines_block(expected), *cells], rules=table), PdfPage(lines=lines_block([alone]))])
        with patch("heocr.pdf.punctuation.observe", side_effect=witness):
            doc = heocr.extract(data, ocr=False)
        self.assertEqual([line for block in doc.blocks if block.kind == "text" for line in block.text.splitlines()], [*expected, alone])

    def test_a_later_reading_of_the_letters_leaves_the_built_line_its_vote(self):
        atoms = visual("(", "הקומע", WORD_SPACE, "הניג", "(", WORD_SPACE, "הז")
        before = build_lines(atoms).lines[0]
        self.assertEqual((before.text, before.settled_seen), ("זה (גינה עמוקה)", False))
        for atom, mark in zip((atoms[0], atoms[-3]), ")("):
            self.assertEqual(atom.text, "(")
            atom.pdf_punctuation = mark
        after = build_lines(atoms).lines[0]
        self.assertEqual((after.text, after.settled_seen), ("זה (גינה עמוקה)", True))
        self.assertFalse(before.settled_seen)

    def test_directly_witnessed_brackets_are_repaired_by_their_own_pass(self):
        expected = ["הכניסה (מצד הגן) פתוחה.",
                    "הציוד (ליד השער) מוכן.",
                    "המופע (באולם הקטן) נמשך."]

        def witness_last_line(page, atoms):
            bottom = max(atom.y0 for atom in atoms)
            marks = sorted((atom for atom in atoms if atom.y0 == bottom), key=lambda atom: atom.x0)
            for atom, mark in zip(marks, ")("):
                atom.pdf_punctuation = mark

        source = make_pdf([PdfPage(lines=lines_block(expected))])
        with patch("heocr.pdf.punctuation.observe", side_effect=witness_last_line):
            doc = heocr.extract(source, ocr=False)
        self.assertEqual(doc.text.splitlines(), expected)
        changes = [change for block in doc.blocks for change in block.repairs]
        self.assertEqual(sum(change["count"] for change in changes if change["rule"] == "pdf_bidi_punctuation"), 2)
        self.assertEqual(sum(change["count"] for change in changes if change["rule"] == "rtl_bracket_order"), 4)
        self._assert_idempotent(doc)

    def test_a_logically_mapped_wrap_stays_as_read(self):
        expected = ["בשלט מופיע (הסבר ארוך", "למבקרים שמגיעים מחר) והוא נשאר."]
        data = make_pdf([PdfPage(lines=lines_block(expected), remap={"(": ")", ")": "("})])
        doc = heocr.extract(data, ocr=False)
        self.assertEqual(doc.text.splitlines(), expected)
        self.assertFalse(any(block.repairs for block in doc.blocks))

    def test_a_pair_the_document_left_turned_is_told_by_the_space_around_it(self):
        for turned, read in (("סך הכל )באלפי טון( בשנה", "סך הכל (באלפי טון) בשנה"), (")ב( גודל הדלת", "(ב) גודל הדלת"),
                             ("כתב העת לגינון 12 )1998(; ראו", "כתב העת לגינון 12 (1998); ראו"),
                             ("הסכם )להלן: \"המסמך\"(.", "הסכם (להלן: \"המסמך\")."),
                             ("הדלת )שנצבעה\nבכחול( נסגרה", "הדלת (שנצבעה\nבכחול) נסגרה"),
                             (")7( )להלן: ארון(", "(7) (להלן: ארון)")):
            with self.subTest(turned=turned):
                fixed, changes = repairs.turned_bracket_pair(turned)
                self.assertEqual(fixed, read)
                self.assertEqual(sum(changes.values()), 2 * turned.count("("))
                self.assertEqual(repairs.turned_bracket_pair(fixed), (fixed, {}))
        # One bracket closed and another opened, or no telling which way a bracket stands.
        for text in ("סוף ההערה) ראו גם (ההמשך", "גינה\") ועוד (\"עציץ\"", "( ארון ) ( שולחן )", "f)x(", "רחוב 7) בית (8",
                     "דלת ) , חלון( ועוד", ")ב", "(א) ארון",
                     ")1998. על הדלת ראו: גינה ועציץ\n2001(. ארון"):
            with self.subTest(text=text):
                self.assertEqual(repairs.turned_bracket_pair(text), (text, {}))

    def test_a_bracket_seen_on_the_page_stays_as_it_is_drawn(self):
        text = "דלת )כחולה( ועציץ )ירוק( בגינה"
        self.assertEqual(repairs.turned_bracket_pair(text, {4})[0], "דלת )כחולה( ועציץ (ירוק) בגינה")
        self.assertEqual(repairs.turned_bracket_pair(text, {10, 18})[0], text)

    def test_brackets_of_two_fonts_in_one_document(self):
        lines = [f"הדלת (מספר {n}) נצבעה היום." for n in range(2, 7)]
        doc = heocr.extract(make_pdf([PdfPage(lines=lines_block([*lines, "החלון )הצפוני( נשאר פתוח."]))]), ocr=False)
        self.assertEqual(doc.text.splitlines(), [*lines, "החלון (הצפוני) נשאר פתוח."])
        self.assertEqual([(c["rule"], c["count"]) for b in doc.blocks for c in b.repairs if c["rule"] == "turned_bracket_pair"],
                         [("turned_bracket_pair", 1)] * 2)

    def _assert_idempotent(self, doc):
        before = doc.to_dict()
        _repair_rtl_brackets(doc)
        _repair_latin_wraps(doc)
        _repair_witnessed_punctuation(doc)
        _repair_turned_pairs(doc)
        self.assertEqual(doc.to_dict(), before)
