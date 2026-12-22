"""All text and page geometry in these tests are invented."""

from io import BytesIO
import unittest
from unittest.mock import patch

from PIL import Image

import heocr
from heocr.cli import _parser
from heocr.contract import Block, Document, Line, Page
from heocr.pdf.note_order import apply


def block(x, y, width, *texts, height=10):
    lines = []
    for i, text in enumerate(texts):
        top = y + i * (height + 3)
        lines.append(Line(text, [x, top, x + width, top + height]))
    return Block("text", text="\n".join(texts), lines=lines, bbox=[x, y, x + width, lines[-1].bbox[3]],
                 page=0, source="ocr", ocr={"status": "unverified"})


def document(blocks):
    return Document("a" * 64, 0, "png", "image", pages=[Page(0, 600, 800, "T5", "ocr")], blocks=blocks)


def article(call="ראו במפה,7 שבסוף הפרק"):
    return [
        block(80, 90, 440, call, "שביל מוביל אל המעיין"),
        block(80, 132, 440, "המשך הפרק הראשון"),
        block(130, 200, 390, "פרק חדש", height=16),
        block(80, 246, 440, "הגבעה ירוקה", "מעבר לה גדלים עצים"),
        block(80, 690, 440, "7 המעיין קרוב", "לצומת השבילים", height=7),
    ]


def margin():
    return [
        block(210, 100, 330, *["בחורשה פורחים רקפות וכלניות"] * 7),
        block(40, 50, 125, "מה רואים בטיול"),
        block(40, 110, 110, "פריחה", "באביב", height=14),
        block(40, 145, 110, "נוף", "בחורף", height=14),
        block(210, 220, 330, "חזרה לשביל", "וסיום הטיול"),
    ]


class NoteOrderTest(unittest.TestCase):
    def test_single_call_moves_whole_note_after_section_including_continuation(self):
        for call in ("ראו במפה,7 שבסוף הפרק", "הנתיב מסומן [7]"):
            doc = document(article(call))
            doc.blocks.append(block(80, 711, 300, "המשכו של ההסבר", height=7))
            before = list(doc.blocks)
            apply(doc)
            self.assertEqual(doc.blocks, before[:2] + before[4:] + before[2:4])
            self.assertCountEqual(map(id, before), map(id, doc.blocks))
            self.assertEqual(doc.pages[0].flags, ["ocr_footnote_order"])
            apply(doc)
            self.assertEqual(doc.pages[0].flags, ["ocr_footnote_order"])

    def test_a_call_after_a_pointed_word_is_found(self):
        # The pointed pass adds marks before the notes are ordered: a pointed word ends in its last mark, not its letter.
        # Words that end in a mark: a furtive patah under the last letter, a final kaf with sheva.
        for call in ("רְאוּ אֶת הַמִּזְבֵּחַ,7 שֶׁבְּסוֹף הַפֶּרֶק", "רְאוּ אֶת הַמִּזְבֵּחַ7 שֶׁבְּסוֹף הַפֶּרֶק", "כָּךְ אָמַר הַמֶּלֶךְ.7"):
            with self.subTest(call=call):
                doc = document(article(call))
                before = list(doc.blocks)
                apply(doc)
                self.assertEqual(doc.blocks, before[:2] + before[4:] + before[2:4])
                self.assertEqual(doc.pages[0].flags, ["ocr_footnote_order"])

    def test_ambiguous_numbers_and_unrelated_footer_stay_in_place(self):
        for call in ("המרחק 7 קילומטרים", "המסלול,7 ומפה,7", "מחירו,7.50", "סעיף [70]"):
            self.unchanged(document(article(call)))
        for replacement in (block(80, 695, 400, "7 משפט", "8 משפט אחר", height=7),
                            block(80, 700, 400, "7 משפט", "המשך", height=11),
                            block(80, 300, 400, "7 משפט", "המשך", height=7)):
            self.unchanged(document([*article()[:-1], replacement]))
        for title in (block(80, 200, 400, "עוד פסקה"), block(80, 145, 350, "ללא רווח", height=16)):
            blocks = article()
            blocks[2] = title
            self.unchanged(document(blocks))

    def test_display_column_on_either_side_and_at_different_scales(self):
        for mirror, scale in ((False, .5), (True, 3)):
            doc = document(margin())
            page = doc.pages[0]
            page.width *= scale
            page.height *= scale
            for b in doc.blocks:
                for box in [b.bbox, *(line.bbox for line in b.lines)]:
                    x, y, right, bottom = box
                    if mirror:
                        x, right = 600 - right, 600 - x
                    box[:] = [n * scale for n in (x, y, right, bottom)]
            before = list(doc.blocks)
            apply(doc)
            self.assertEqual(doc.blocks, [*before[1:4], before[0], before[4]])
            self.assertEqual(page.flags, ["ocr_sidebar_order"])
            self.unchanged(doc)

    def test_column_continuations_tables_forms_and_turned_pages_are_untouched(self):
        for change in ("same-size", "wide", "no-gutter", "table", "turned", "form", "native", "mixed"):
            with self.subTest(change):
                doc = document(margin())
                if change == "same-size":
                    doc.blocks[2:4] = [block(40, 110, 110, *(["טור רגיל"] * 5))]
                elif change == "wide":
                    doc.blocks[1] = block(40, 50, 450, "כותרת משותפת")
                elif change == "no-gutter":
                    doc.blocks[0].bbox[0] = 152
                elif change == "table":
                    doc.blocks.append(Block("table", page=0))
                elif change == "turned":
                    doc.pages[0].signals["ocr_page_turn_degrees"] = 90
                elif change == "form":
                    doc.blocks[0].flags.append("ocr_form_entry")
                elif change == "native":
                    doc.pages[0].route = "text_layer"
                else:
                    doc.blocks[0].source = "text_layer"
                self.unchanged(doc)

    def unchanged(self, doc):
        before = [id(b) for b in doc.blocks], [list(p.flags) for p in doc.pages]
        apply(doc)
        self.assertEqual(before, ([id(b) for b in doc.blocks], [p.flags for p in doc.pages]))

    def test_default_and_opt_out_keep_pages_separate(self):
        self.assertTrue(_parser().parse_args([]).ocr_note_order)
        self.assertFalse(_parser().parse_args(["--no-ocr-note-order"]).ocr_note_order)
        self.assertTrue(_parser().parse_args(["--ocr-note-order"]).ocr_note_order)

        def reader(_, doc):
            doc.pages = [Page(i, 600, 800, "T5", "ocr") for i in range(2)]
            doc.blocks = article()
            for b in margin():
                b.page = 1
                doc.blocks.append(b)

        source = BytesIO()
        Image.new("L", (600, 800), 255).save(source, format="PNG")
        with patch("heocr.api._readers", return_value={"png": reader}):
            options = dict(ocr_model="heb", check_numbers=False, join_paragraphs=False, document_roles=False)
            baseline = heocr.extract(source.getvalue(), ocr_note_order=False, **options)
            candidate = heocr.extract(source.getvalue(), **options)
            explicit = heocr.extract(source.getvalue(), ocr_note_order=True, **options)
        self.assertEqual(candidate.text, explicit.text)
        self.assertEqual(candidate.options, explicit.options)
        self.assertEqual([p.flags for p in baseline.pages], [[], []])
        self.assertNotIn("note_order", baseline.options["ocr"])
        self.assertTrue(candidate.options["ocr"]["note_order"])
        self.assertEqual([p.flags for p in candidate.pages], [["ocr_footnote_order"], ["ocr_sidebar_order"]])
        self.assertEqual([b.page for b in candidate.blocks], [0] * 5 + [1] * 5)
        self.assertCountEqual(baseline.text.splitlines(), candidate.text.splitlines())
        self.assertNotEqual(baseline.text, candidate.text)
