"""Invented runs of scanned book pages, including the pages that must stay as read."""
from __future__ import annotations

import unittest

from heocr.contract import Block, Document, Line, Page
from heocr.pdf.document_roles import apply


def book(titles, *, source="ocr", footer=False, top=90, left=180):
    doc = Document("0" * 64, 0, "pdf", "pdf")
    for i, title in enumerate(titles):
        doc.pages.append(Page(i, 600, 900, "T5", "ocr"))
        y = 900 - top if footer else top + (i % 3 - 1) * 15
        lines = [Line("זהו משפט מן הסיפור שלפנינו.", [50, t, 550, t + 16])
                 for t in range(160, 760, 24)]
        lines.insert(len(lines) if footer else 0, Line(title, [left, y, left + 240, y + 15]))
        doc.blocks.append(Block("text", "\n".join(line.text for line in lines), source=source, page=i,
                                bbox=[50, lines[0].bbox[1], 550, lines[-1].bbox[3]], lines=lines))
    return doc


def furniture(doc):
    return [(b.page, b.role, b.text) for b in doc.blocks if b.role != "body"]


class RunningPrint(unittest.TestCase):
    def test_flipping_number_and_uneven_margin(self):
        titles = [f"ספר העצים {n}" if n % 2 else f"{n} ספר העצים" for n in range(51, 57)]
        doc = book(titles)
        text = doc.text
        before = [line for b in doc.blocks for line in b.lines]
        apply(doc)
        self.assertEqual(furniture(doc), [(i, "header", t) for i, t in enumerate(titles)])
        self.assertEqual([line for b in doc.blocks for line in b.lines], before)
        self.assertEqual(doc.text, text)
        self.assertIn(titles[0], doc.markdown)

    def test_even_and_odd_titles(self):
        titles = ["הקיץ בכפר", "הציפורים"] * 4
        doc = book(titles)
        apply(doc)
        self.assertEqual(furniture(doc), [(i, "header", t) for i, t in enumerate(titles)])

    def test_lone_title_and_bad_number_survive_in_body(self):
        titles = ["ספר השדה 31", "ספר השדה 32", "מבוא קצר 33", "ספר השדה 34", "ספר השדה 58"]
        doc = book(titles)
        apply(doc)
        self.assertEqual([i for i, _, _ in furniture(doc)], [0, 1, 3])
        for i in (2, 4):
            self.assertTrue(any(b.page == i and b.role == "body" and titles[i] in b.text for b in doc.blocks))

    def test_reverse_folios_keep_their_ink(self):
        titles = ["— 95 —", "— 94 —", "— 93 —", "— 92 —"]
        doc = book(titles, footer=True)
        apply(doc)
        self.assertEqual(furniture(doc), [(i, "footer", t) for i, t in enumerate(titles)])

    def test_no_run_or_no_isolation(self):
        for titles in (["רוח הים"] * 2, ["7", "7", "7"], ["12", "15", "19"],
                       ["א", "ב", "ג"], ["אור 12", "קול 13", "גשם 14"]):
            doc = book(titles)
            apply(doc)
            self.assertEqual(furniture(doc), [])
        for kw in (dict(source="text_layer"), dict(top=155), dict(left=12)):
            doc = book(["17", "18", "19", "20"], **kw)
            apply(doc)
            self.assertEqual(furniture(doc), [])

    def test_phone_and_marked_notes(self):
        for phone in (False, True):
            doc = book(["מכתבים מן הדרך"] * 5)
            if phone:
                doc._ocr_settings = {"capture_type": "phone"}
            else:
                for b in doc.blocks:
                    b.note_id = "end"
            apply(doc)
            self.assertEqual(furniture(doc), [])

    def test_chapter_numbers_and_non_counting_dates(self):
        for titles in (["פרק 7", "פרק 8", "פרק 9"], ["חודש מאי 1909", "חודש מאי 1910", "חודש מאי 1911"]):
            doc = book(titles)
            apply(doc)
            self.assertEqual(furniture(doc), [])

    def test_table_on_the_same_row(self):
        doc = book(["שירי הארץ"] * 5)
        for page in doc.pages:
            doc.blocks.append(Block("table", "", page=page.index, source="ocr", bbox=[10, 60, 170, 136]))
        apply(doc)
        self.assertEqual(furniture(doc), [])

    def test_translation_and_unrelated_one_off_titles(self):
        titles = ["Our orchard 16", "17 המטע שלנו", "18 Our orchard", "מכתב 19", "Our orchard 20"]
        doc = book(titles)
        apply(doc)
        self.assertEqual([i for i, _, _ in furniture(doc)], [0, 2, 4])

    def test_deep_footer_needs_flanking_dashes(self):
        for wrapped in (False, True):
            titles = [f"– {n} –" if wrapped else str(n) for n in range(51, 55)]
            doc = book(titles, footer=True, top=158)
            for block in doc.blocks:
                block.lines[12:-1] = []
                block.text = "\n".join(line.text for line in block.lines)
            apply(doc)
            self.assertEqual(len(furniture(doc)), len(titles) if wrapped else 0)
