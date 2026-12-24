"""D4e: PPTX decks, slide by slide. Synthetic decks only."""

import io
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from PIL import Image, ImageDraw

import heocr
from heocr import pptx
from tests.synth.pptx import Deck, Slide, chart, chart_space, group, para, picture, shape, smartart, table

FAKE_TESSERACT = [sys.executable, str(Path(__file__).parent / "synth" / "fake_tesseract.py")]


def extract(deck: Deck, **kwargs) -> heocr.Document:
    doc = heocr.extract(deck.build(), **kwargs)
    assert heocr.validate(doc.to_dict()) == [], heocr.validate(doc.to_dict())
    return doc


def body(doc, slide=None):
    return [b.text for b in doc.blocks if b.role == "body" and b.kind != "table" and (slide is None or b.slide == slide)]


class SlideTest(unittest.TestCase):
    def test_slides_in_order_with_their_numbers(self) -> None:
        deck = Deck(slides=[Slide([shape([para("ראשונה")], (50, 50, 300, 40))]), Slide([shape([para("שנייה")], (50, 50, 300, 40))])], order=[2, 1])
        doc = extract(deck)
        self.assertEqual(doc.format, "pptx")
        self.assertEqual([(b.text, b.slide) for b in doc.blocks], [("שנייה", 1), ("ראשונה", 2)])  # the slide list decides
        self.assertEqual({b.source for b in doc.blocks}, {"office_xml"})
        self.assertEqual({b.tool for b in doc.blocks}, {"heocr.pptx"})
        self.assertIn("\f", doc.text)
        self.assertIn("<!-- slide 2 -->", doc.markdown)

    def test_every_slide_is_in_the_page_inventory_including_a_blank_one(self) -> None:
        deck = Deck(slides=[Slide([shape([para("Operations briefing", rtl=False)], (50, 50, 300, 40))]), Slide([])])
        doc = extract(deck)
        self.assertEqual(doc.page_count, 2)
        self.assertEqual(doc.to_dict()["document"]["page_count"], 2)
        self.assertEqual(
            [(p.index, p.width, p.height, p.page_class, p.route, p.coverage["status"]) for p in doc.pages],
            [(0, 720.0, 540.0, "T1", "office_xml", "read"), (1, 720.0, 540.0, "empty", "office_xml", "nothing_to_read")],
        )
        self.assertEqual(doc.pages[0].coverage["chars_read"], len("Operationsbriefing"))
        self.assertEqual(doc.pages[1].coverage["chars_read"], 0)

    def test_reading_order_rows_right_to_left_in_an_rtl_deck(self) -> None:
        shapes = [
            shape([para("שמאל למטה")], (50, 300, 200, 40)),
            shape([para("ימין למעלה")], (500, 100, 200, 40)),
            shape([para("שמאל למעלה")], (50, 110, 200, 40)),
            shape([para("ימין למטה")], (500, 290, 200, 60)),
            shape([para("כותרת השקף")], (50, 400, 600, 40), ph="title"),  # the title comes first, wherever it is
        ]
        doc = extract(Deck(slides=[Slide(shapes)]))
        self.assertEqual(body(doc), ["כותרת השקף", "ימין למעלה", "שמאל למעלה", "ימין למטה", "שמאל למטה"])
        self.assertEqual(doc.blocks[0].kind, "heading")
        self.assertIn("deck_rtl", doc.flags)

    def test_paragraphs_without_letters_have_no_say_in_the_deck_direction(self) -> None:
        cards = [shape([para("שמאל")], (50, 100, 200, 40)), shape([para("ימין")], (500, 100, 200, 40))]
        for text in ("", " ", "25%"):
            filler = [shape([para(text, rtl=False)] * 5, (50, 300 + 60 * n, 600, 40)) for n in range(3)]
            with self.subTest(text=text):
                doc = extract(Deck(slides=[Slide(cards + filler)]))
                self.assertEqual(body(doc)[:2], ["ימין", "שמאל"])
                self.assertIn("deck_rtl", doc.flags)

    def test_lines_of_code_do_not_turn_a_hebrew_deck_around(self) -> None:
        def lesson(hebrew: bool) -> Slide:
            code = shape([para(line, rtl=False) for line in ("def total(items):", "count = 0", "for item in items:", "return count")], (50, 100, 250, 200))
            return Slide([code, shape([para("הפונקציה סופרת פריטים" if hebrew else "Counting items")], (400, 100, 250, 200))])

        hebrew = extract(Deck(slides=[lesson(True), lesson(False), lesson(False)]))
        self.assertIn("deck_rtl", hebrew.flags)
        self.assertEqual(body(hebrew, 1)[0], "הפונקציה סופרת פריטים")
        # Hebrew on one slide of four does not make an English deck a Hebrew one.
        english = extract(Deck(slides=[lesson(True), lesson(False), lesson(False), lesson(False)]))
        self.assertIn("deck_ltr", english.flags)
        self.assertEqual(body(english, 1)[0], "def total(items):")

    def test_hebrew_words_inside_english_lines_leave_the_deck_left_to_right(self) -> None:
        for rtl in (False, None):
            with self.subTest(rtl=rtl):
                slide = Slide([shape([para("Left", rtl=rtl)], (50, 100, 200, 40)), shape([para("Cell (תא)", rtl=rtl)], (500, 100, 200, 40))])
                doc = extract(Deck(slides=[slide, slide]))
                self.assertEqual(body(doc, 1), ["Left", "Cell (תא)"])

    def test_boxes_numbered_one_to_n_follow_their_numbers(self) -> None:
        def steps(*rows: list[str]) -> Slide:
            boxes = [shape([para(text)], (50 + 220 * x, 100 + 100 * y, 200, 40)) for y, row in enumerate(rows) for x, text in enumerate(row)]
            return Slide([*boxes, shape([para("סוף")], (500, 400, 150, 40)), shape([para("API")], (50, 400, 150, 40))])

        cases = {
            "from the left": (steps(["1. איסוף", "2. ניקוי", "3. בדיקה"]), True, ["1. איסוף", "2. ניקוי", "3. בדיקה", "API", "סוף"]),
            "the word step": (steps(["שלב 1", "שלב 2"], ["Step 3", "Step 4"]), True, ["שלב 1", "שלב 2", "Step 3", "Step 4", "API", "סוף"]),
            "from the right in an LTR deck": (steps(["03", "02", "01"]), False, ["01", "02", "03", "סוף", "API"]),
            "two numbers are not enough": (steps(["1. איסוף", "2. ניקוי"]), True, ["2. ניקוי", "1. איסוף", "סוף", "API"]),
            "figures are not steps": (steps(["3", "7", "9"]), True, ["9", "7", "3", "סוף", "API"]),
            "rows that disagree": (steps(["1", "2"], ["4", "3"]), True, ["2", "1", "3", "4", "סוף", "API"]),
        }
        for name, (slide, rtl, expected) in cases.items():
            with self.subTest(name):
                english = Slide([shape([para("Text", rtl=False)], (50, 50, 300, 40))])
                doc = extract(Deck(slides=[slide] + ([] if rtl else [english] * 9), rtl=rtl))
                self.assertIn("deck_rtl" if rtl else "deck_ltr", doc.flags)
                self.assertEqual(body(doc, 1), expected)

    def test_numbers_standing_over_one_another_do_not_change_the_direction(self) -> None:
        stack = [shape([para(f"{n}. שלב")], (300 + 5 * n, 100 + 20 * n, 200, 60)) for n in (1, 2, 3)]
        doc = extract(Deck(slides=[Slide([*stack, shape([para("ימין")], (560, 120, 100, 60)), shape([para("Left")], (50, 120, 100, 60))])], rtl=True))
        self.assertEqual((body(doc)[0], body(doc)[-1]), ("ימין", "Left"))

    def test_an_arrow_between_two_boxes_gives_their_row_its_direction(self) -> None:
        def arrow(x: int, y: int, width: int = 60, *, prst: str = "rightArrow", turn: str = "") -> str:
            line = '<a:ln><a:tailEnd type="triangle"/></a:ln>' if prst == "line" else ""
            return (f'<p:sp><p:nvSpPr><p:cNvPr id="900" name="arrow"/><p:cNvSpPr/><p:nvPr/></p:nvSpPr><p:spPr><a:xfrm {turn}><a:off x="{x * 12700}" y="{y * 12700}"/>'
                    f'<a:ext cx="{width * 12700}" cy="{0 if prst == "line" else 254000}"/></a:xfrm><a:prstGeom prst="{prst}"/>{line}</p:spPr></p:sp>')

        boxes = [shape([para("קלט API")], (50, 100, 200, 60)), shape([para("פלט API")], (400, 100, 200, 60)),
                 shape([para("שמאל")], (50, 300, 200, 60)), shape([para("ימין")], (400, 300, 200, 60))]
        right_first, left_first = ["פלט API", "קלט API"], ["קלט API", "פלט API"]
        cases = {
            "between the boxes": ([arrow(290, 120)], left_first),
            "a line with an arrowhead": ([arrow(290, 130, prst="line")], left_first),
            "the line turned around": ([arrow(290, 130, prst="line", turn='rot="10800000"')], right_first),
            "the arrow mirrored": ([arrow(290, 120, turn='flipH="1"')], right_first),
            "a time line above the boxes": ([arrow(50, 80, 550, prst="line")], right_first),
            "an arrow beside the boxes": ([arrow(620, 120)], right_first),
            "arrows both ways": ([arrow(290, 105), arrow(290, 135, prst="leftArrow")], right_first),
        }
        for name, (arrows, first_row) in cases.items():
            with self.subTest(name):
                doc = extract(Deck(slides=[Slide(boxes + arrows)], rtl=True))
                self.assertEqual(body(doc), [*first_row, "ימין", "שמאל"])

    def test_a_hebrew_footer_on_every_slide_does_not_turn_an_english_deck_around(self) -> None:
        slides = [Slide([shape([para(right, rtl=False)], (500, 100, 200, 40)), shape([para("Left", rtl=False)], (50, 100, 200, 40)),
                         shape([para("משרד האוצר")] * 3, (50, 500, 300, 20), ph="ftr")]) for right in ("Right", "Right", "ימין", "Right")]
        doc = extract(Deck(slides=slides))
        self.assertIn("deck_ltr", doc.flags)
        self.assertEqual(body(doc, 3), ["Left", "ימין"])

    def test_a_slide_in_one_direction_reads_that_way_and_a_mixed_one_follows_the_deck(self) -> None:
        def row(left: str, right: str, footer: str) -> Slide:
            return Slide([shape([para(left, rtl=None)], (50, 100, 200, 40)), shape([para(right, rtl=None)], (500, 100, 200, 40)),
                          shape([para(footer, rtl=None)], (50, 500, 300, 20), ph="ftr")])

        slides = [row("Plan", "Build", "משרד"), row("שמאל", "ימין", "Office"), row("Plan", "בנייה", "משרד"), row("1", "2", "משרד")]
        for rtl in (True, False):
            with self.subTest(rtl=rtl):
                doc = extract(Deck(slides=slides, rtl=rtl) if rtl else Deck(slides=slides + [row("One", "Two", "")] * 5))
                self.assertIn("deck_rtl" if rtl else "deck_ltr", doc.flags)
                read = [[b.text for b in doc.blocks if b.slide == n and b.role == "body"] for n in range(1, 5)]
                mixed = [["בנייה", "Plan"], ["2", "1"]] if rtl else [["Plan", "בנייה"], ["1", "2"]]
                self.assertEqual(read, [["Plan", "Build"], ["ימין", "שמאל"], *mixed])

    def test_an_ltr_deck_reads_left_to_right(self) -> None:
        shapes = [shape([para("Right", rtl=False)], (500, 100, 200, 40)), shape([para("Left", rtl=False)], (50, 100, 200, 40))]
        doc = extract(Deck(slides=[Slide(shapes)]))
        self.assertEqual(body(doc), ["Left", "Right"])
        self.assertEqual([b.direction for b in doc.blocks], ["ltr", "ltr"])
        self.assertIn("deck_ltr", doc.flags)

    def test_placeholders_take_their_layout_position(self) -> None:
        layout = [shape([], (50, 300, 600, 100), ph="body", idx=1), shape([], (50, 50, 600, 60), ph="title")]
        shapes = [shape([para("נקודה ראשונה")], ph="body", idx=1), shape([para("טקסט עליון")], (50, 150, 600, 40))]
        doc = extract(Deck(slides=[Slide(shapes)], layout_shapes=layout))
        self.assertEqual(body(doc), ["טקסט עליון", "נקודה ראשונה"])

    def test_groups_are_ordered_inside_with_mapped_coordinates(self) -> None:
        inner = [shape([para("ב")], (0, 0, 100, 50)), shape([para("א")], (200, 0, 100, 50))]  # child space: א on the right
        shapes = [group(inner, (300, 100, 300, 50), (0, 0, 300, 50)), shape([para("ג")], (50, 100, 200, 50))]
        self.assertEqual(body(extract(Deck(slides=[Slide(shapes)]))), ["א", "ב", "ג"])

    def test_paragraphs_bullets_numbering_and_breaks(self) -> None:
        paras = [
            para("פתיח"),
            para("ראשון", autonum="arabicPeriod"), para("שני", autonum="arabicPeriod"),
            para("משנה", autonum="hebrew2Minus", lvl=1), para("שלישי", autonum="arabicPeriod"),
            para("נקודה", bullet="•"), para("שורה\nשנייה"), para("סמל", bullet=""),
            para("מ-3", autonum="arabicParenBoth", start=3),
        ]
        doc = extract(Deck(slides=[Slide([shape(paras, (50, 50, 600, 400))])]))
        self.assertEqual([(b.label, b.text) for b in doc.blocks], [
            (None, "פתיח"), ("1.", "ראשון"), ("2.", "שני"), ("א-", "משנה"), ("3.", "שלישי"),
            ("•", "נקודה"), (None, "שורה\nשנייה"), ("•", "סמל"), ("(3)", "מ-3"),
        ])
        self.assertIn("bullet_symbol_mapped", doc.blocks[7].flags)

    def test_a_shallower_unnumbered_paragraph_restarts_deeper_numbering(self) -> None:
        paras = [
            para("סעיף א", autonum="arabicPeriod", lvl=1), para("סעיף ב", autonum="arabicPeriod", lvl=1),
            para("חלק שני"), para("סעיף ג", autonum="arabicPeriod", lvl=1),
        ]
        doc = extract(Deck(slides=[Slide([shape(paras, (50, 50, 600, 400))])]))
        self.assertEqual([(b.label, b.text) for b in doc.blocks], [
            ("1.", "סעיף א"), ("2.", "סעיף ב"), (None, "חלק שני"), ("1.", "סעיף ג"),
        ])

    def test_footer_placeholders_are_footers(self) -> None:
        shapes = [shape([para("תוכן")], (50, 50, 600, 40)), shape([para("משרד האוצר")], (50, 500, 300, 20), ph="ftr"), shape([para("4", rtl=None)], (600, 500, 50, 20), ph="sldNum")]
        doc = extract(Deck(slides=[Slide(shapes)]))
        self.assertEqual([b.text for b in doc.blocks if b.role == "footer"], ["4", "משרד האוצר"])
        self.assertEqual(body(doc), ["תוכן"])


class TableTest(unittest.TestCase):
    def test_slide_tables_with_spans(self) -> None:
        rows = [
            [("כותרת", {"gridSpan": 2}), ("", {"hMerge": 1}), "סכום"],
            [("קבוצה", {"rowSpan": 2}), "א", "100"],
            [("", {"vMerge": 1}), "ב", "200"],
        ]
        doc = extract(Deck(slides=[Slide([table(rows)])]))
        (t,) = [b for b in doc.blocks if b.kind == "table"]
        self.assertEqual(t.slide, 1)
        self.assertEqual(t.direction, "rtl")
        self.assertEqual([[(c.text, c.colspan, c.rowspan, c.flags) for c in r] for r in t.cells], [
            [("כותרת", 2, 1, []), ("סכום", 1, 1, [])],
            [("קבוצה", 1, 2, []), ("א", 1, 1, []), ("100", 1, 1, [])],
            [("", 1, 1, ["merged_above"]), ("ב", 1, 1, []), ("200", 1, 1, [])],
        ])


class AroundTheSlideTest(unittest.TestCase):
    def test_speaker_notes_are_notes(self) -> None:
        deck = Deck(slides=[Slide([shape([para("שקף")], (50, 50, 300, 40))], notes=[para("להזכיר את המועד"), para("ולהדגיש את הסכום")])])
        doc = extract(deck)
        self.assertEqual([(b.text, b.slide) for b in doc.blocks if b.role == "notes"], [("להזכיר את המועד", 1), ("ולהדגיש את הסכום", 1)])
        body_text, _, rest = doc.text.partition("--- Speaker notes ---")
        self.assertNotIn("להזכיר", body_text)
        self.assertIn("להזכיר", rest)
        self.assertNotIn("7", rest)  # the notes page's slide number is not a note

    def test_hidden_slides_are_left_out_and_hidden_shapes_are_read_and_flagged(self) -> None:
        deck = Deck(slides=[Slide([shape([para("גלוי")], (50, 50, 300, 40)), shape([para("מוסתר")], (50, 150, 300, 40), hidden=True)]), Slide([shape([para("שקף מוסתר")], (50, 50, 300, 40))], hidden=True)])
        doc = extract(deck)
        flags = {b.text: b.flags for b in doc.blocks}
        self.assertEqual(flags, {"גלוי": [], "מוסתר": ["hidden_shape"]})
        self.assertEqual([(u.reason, u.detail[:8]) for u in doc.unread], [("hidden_slide_not_read", "slide 2:")])
        self.assertIn("hidden_slides_not_read", doc.flags)
        self.assertNotIn("hidden_slides_read", doc.flags)
        self.assertEqual(doc.page_count, 2)
        self.assertEqual([(p.route, p.coverage["status"], p.flags) for p in doc.pages], [("office_xml", "read", []), ("none", "unread", ["hidden_slide"])])
        self.assertEqual(heocr.validate(doc.to_dict()), [])

    def test_hidden_slides_are_read_and_flagged_on_request(self) -> None:
        deck = Deck(slides=[Slide([shape([para("גלוי")], (50, 50, 300, 40))]), Slide([shape([para("שקף מוסתר")], (50, 50, 300, 40))], hidden=True)])
        doc = extract(deck, pptx_hidden_slides=True)
        self.assertEqual({b.text: b.flags for b in doc.blocks}, {"גלוי": [], "שקף מוסתר": ["hidden_slide"]})
        self.assertIn("hidden_slides_read", doc.flags)
        self.assertEqual(doc.unread, [])

    def test_smartart_text_charts_and_missing_pictures(self) -> None:
        deck = Deck(slides=[Slide([smartart(), chart((400, 50, 200, 200)), picture("rIdX")], smartart=["שלב ראשון", "שלב שני"])])
        doc = extract(deck)
        self.assertEqual([b.text for b in doc.blocks if "from_smartart" in b.flags], ["שלב ראשון", "שלב שני"])
        self.assertEqual(sorted(u.reason for u in doc.unread), ["chart_not_read", "image_not_read"])

    def test_smartart_text_on_connector_and_assistant_points_is_read_but_layout_points_are_not(self) -> None:
        deck = Deck(slides=[Slide([smartart()], smartart=["שלב ראשון", ("sibTrans", "בין השלבים"), ("asst", "עוזר"), ("pres", "פריסה")])])
        doc = extract(deck)
        self.assertEqual([b.text for b in doc.blocks if "from_smartart" in b.flags], ["שלב ראשון", "בין השלבים", "עוזר"])

    def test_pictures_are_read_by_ocr(self) -> None:
        image = Image.new("L", (600, 200), 255)
        ImageDraw.Draw(image).rectangle([20, 20, 580, 60], fill=0)
        png = io.BytesIO()
        image.save(png, format="PNG", dpi=(200, 200))
        deck = Deck(slides=[Slide([shape([para("לפני")], (50, 50, 300, 40)), picture("rIdP", (50, 200, 300, 100))], images={"rIdP": png.getvalue()})])
        with tempfile.TemporaryDirectory() as tmp:
            tessdata = Path(tmp) / "tessdata"
            tessdata.mkdir()
            (tessdata / "heb.traineddata").write_bytes(b"fake heb model")
            with mock.patch.dict(os.environ, {"FAKE_TESSDATA": str(tessdata)}):
                os.environ.pop("TESSDATA_PREFIX", None)
                doc = extract(deck, tesseract=FAKE_TESSERACT)
        self.assertEqual(body(doc), ["לפני", "שלום עולם\nשורה", "פסקה"])
        self.assertEqual({b.slide for b in doc.blocks}, {1})
        self.assertEqual(doc.blocks[1].source, "ocr")

    def test_slide_limit_and_a_broken_deck(self) -> None:
        deck = Deck(slides=[Slide([shape([para(f"שקף {n}")], (50, 50, 300, 40))]) for n in range(1, 6)])
        doc = extract(deck, max_pages=2)
        self.assertEqual(body(doc), ["שקף 1", "שקף 2"])
        self.assertEqual((doc.page_count, len(doc.pages)), (5, 2))
        self.assertEqual([u.reason for u in doc.unread], ["page_limit"])
        broken = heocr.extract(Deck(slides=[Slide(["<p:sp>"])]).build())
        self.assertEqual([u.reason for u in broken.unread], ["pptx_unreadable"])

    def test_direction_marks_are_repaired(self) -> None:
        doc = extract(Deck(slides=[Slide([shape([para("בסעיף ‏2.2")], (50, 50, 300, 40))])]))
        self.assertEqual(doc.blocks[0].text, "בסעיף 2.2")
        self.assertEqual(doc.blocks[0].repairs, [{"rule": "direction_marks", "from": "U+200F", "to": "", "count": 1}])


class LimitsTest(unittest.TestCase):
    def test_deep_nested_groups_keep_their_text_and_never_crash(self) -> None:
        for depth in (50, pptx.MAX_GROUP_DEPTH + 5, 600, 5000):
            with self.subTest(depth=depth):
                nested = shape([para("טקסט עמוק")], (0, 0, 100, 40))
                for _ in range(depth):
                    nested = group([nested], (300, 100, 300, 50), (0, 0, 300, 50))
                after = shape([para("אחרי הקבוצה")], (50, 300, 300, 40))
                doc = extract(Deck(slides=[Slide([nested, after])]))
                self.assertEqual(body(doc), ["טקסט עמוק", "אחרי הקבוצה"])
                self.assertEqual("group_depth_flattened" in doc.flags, depth >= pptx.MAX_GROUP_DEPTH)

    def test_nested_groups_compose_one_transform(self) -> None:
        # Each level maps child x 0..100 onto 100..150 (scale 0.5, shift 100): three levels give 175..187.5.
        inner = shape([para("א")], (0, 0, 100, 40))
        for _ in range(3):
            inner = group([inner], (100, 0, 50, 20), (0, 0, 100, 40))
        built = Deck(slides=[Slide([inner])]).build()
        doc = heocr.contract.Document(sha256="0" * 64, size=len(built), format="pptx", format_evidence="test")
        deck = pptx._Deck(built, doc)
        root = deck.xml(deck.slides[0])
        item = deck.items(deck.slides[0], root.find(pptx.P + "cSld/" + pptx.P + "spTree"))[0]
        while item.kind == "grp":
            item = item.children[0]
        emu = 12700
        self.assertEqual([round(v / emu, 3) for v in item.box], [175.0, 0.0, 187.5, 5.0])

    def test_huge_spans_are_capped(self) -> None:
        rows = [[("רחב", {"gridSpan": 2000000000, "rowSpan": 2000000000}), "א"], ["ב", "ג"]]
        doc = extract(Deck(slides=[Slide([table(rows)])]))
        (t,) = [b for b in doc.blocks if b.kind == "table"]
        cell = t.cells[0][0]
        self.assertEqual((cell.colspan, cell.rowspan), (heocr.contract.MAX_SPAN, 2))
        self.assertIn("span_capped", cell.flags)
        self.assertLess(len(doc.markdown), 20_000)


class ContractTest(unittest.TestCase):
    def test_slide_must_be_a_positive_integer(self) -> None:
        doc = extract(Deck(slides=[Slide([shape([para("א")], (50, 50, 300, 40))])]))
        payload = doc.to_dict()
        payload["blocks"][0]["slide"] = 0
        self.assertTrue(any("slide" in e for e in heocr.validate(payload)))

    def test_reading_order_is_a_pure_function(self) -> None:
        items = [pptx._Item(None, (0, 0, 10, 10), "sp"), pptx._Item(None, (20, 2, 30, 12), "sp"), pptx._Item(None, None, "sp")]
        self.assertEqual([i.box for i in pptx.reading_order(items, rtl=True)], [(20, 2, 30, 12), (0, 0, 10, 10), None])


@unittest.skipUnless(os.environ.get("HEOCR_TEST_SOFFICE") and shutil.which("soffice"), "opt-in; needs LibreOffice")
class LibreOfficePptxTest(unittest.TestCase):
    """A synthetic deck saved again by real LibreOffice reads back the same."""

    def test_libreoffice_roundtrip(self) -> None:
        deck = Deck(rtl=True, slides=[
            Slide([shape([para("כותרת המצגת")], (50, 30, 600, 50), ph="title"), shape([para("נקודה ראשונה", bullet="•"), para("נקודה שנייה", bullet="•")], (50, 120, 600, 120))], notes=[para("הערת דובר")]),
            Slide([table([["שם", "סכום"], ["ספק", "100"]])]),
        ])
        expected = extract(deck)
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "in" / "deck.pptx"
            source.parent.mkdir()
            source.write_bytes(deck.build())
            subprocess.run(["soffice", f"-env:UserInstallation=file://{tmp}/profile", "--headless", "--convert-to", "pptx", "--outdir", tmp, str(source)], check=True, capture_output=True, timeout=180)
            doc = heocr.extract(Path(tmp) / "deck.pptx")
        self.assertEqual(body(doc), body(expected))
        self.assertEqual([[c.text for c in r] for b in doc.blocks if b.kind == "table" for r in b.cells], [["שם", "סכום"], ["ספק", "100"]])
        self.assertEqual([b.text for b in doc.blocks if b.role == "notes"], ["הערת דובר"])


if __name__ == "__main__":
    unittest.main()


class ChartTextTest(unittest.TestCase):
    def test_chart_titles_categories_and_values_are_read(self) -> None:
        xml = chart_space("מכירות לפי רבעון", ["רבעון א", "רבעון ב"], {"2024": ["10", "12.5"], "2025": ["11", "14"]}, axis="רבעונים")
        doc = heocr.extract(Deck(slides=[Slide([chart()], chart_xml=xml)]).build(), ocr=False)
        self.assertEqual(sorted(u.reason for u in doc.unread), [])
        self.assertEqual([b.text for b in doc.blocks if b.kind == "text"], ["מכירות לפי רבעון", "רבעונים"])
        table = next(b for b in doc.blocks if b.kind == "table")
        self.assertEqual([[c.text for c in row] for row in table.cells],
                         [["", "2024", "2025"], ["רבעון א", "10", "11"], ["רבעון ב", "12.5", "14"]])
        self.assertIn("רבעון ב", doc.text)
        self.assertEqual(heocr.validate(doc.to_dict()), [])

    def test_chart_without_a_readable_part_stays_unread(self) -> None:
        doc = heocr.extract(Deck(slides=[Slide([chart()])]).build(), ocr=False)
        self.assertEqual([u.reason for u in doc.unread], ["chart_not_read"])

    def test_literal_series_names_and_multi_level_categories_are_read(self) -> None:
        def pts(values):
            return f'<c:ptCount val="{len(values)}"/>' + "".join(f'<c:pt idx="{i}"><c:v>{v}</c:v></c:pt>' for i, v in enumerate(values))

        categories = (
            '<c:cat><c:multiLvlStrRef><c:multiLvlStrCache><c:ptCount val="3"/>'
            "<c:lvl>" + "".join(f'<c:pt idx="{i}"><c:v>{v}</c:v></c:pt>' for i, v in enumerate(["צפון", "דרום", "מרכז"])) + "</c:lvl>"
            '<c:lvl><c:pt idx="0"><c:v>2024</c:v></c:pt><c:pt idx="2"><c:v>2025</c:v></c:pt></c:lvl>'
            "</c:multiLvlStrCache></c:multiLvlStrRef></c:cat>"
        )
        series = (
            f'<c:ser><c:idx val="0"/><c:tx><c:v>הכנסות</c:v></c:tx>{categories}'
            f'<c:val><c:numRef><c:numCache>{pts(["5", "7", "9"])}</c:numCache></c:numRef></c:val></c:ser>'
        )
        xml = (
            '<c:chartSpace xmlns:c="http://schemas.openxmlformats.org/drawingml/2006/chart" '
            'xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main"><c:chart>'
            f"<c:plotArea><c:barChart>{series}</c:barChart></c:plotArea></c:chart></c:chartSpace>"
        )
        doc = heocr.extract(Deck(slides=[Slide([chart()], chart_xml=xml)]).build(), ocr=False)
        table = next(b for b in doc.blocks if b.kind == "table")
        self.assertEqual([[c.text for c in row] for row in table.cells],
                         [["", "הכנסות"], ["2024 צפון", "5"], ["2024 דרום", "7"], ["2025 מרכז", "9"]])
