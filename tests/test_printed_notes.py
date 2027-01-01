"""Printed, unlinked calls in a native PDF. All examples are invented."""

from io import BytesIO
import unittest
from unittest.mock import patch
from xml.etree import ElementTree
from zipfile import ZipFile

import heocr
from tests.synth.pdf import PdfPage, TextLine, _advance, make_pdf


def _page(calls=("8", "9"), labels=("8", "9"), *, extra="", first="בתחנה", lift=5, last="זו הערה שנייה."):
    lines = []
    for i, (word, call) in enumerate(zip((first, "הספרייה"), calls)):
        text = "עם בוקר נפגשנו ליד " + word
        y = 670 - i * 20
        x = 545 - sum(map(_advance, text)) * 12 / 1000
        lines.extend([TextLine(text, 545, y, 12), TextLine(call, x, y + lift, 7),
                      TextLine(", משם המשכנו אל הגן.", x - len(call) * 3.5, y, 12)])
    lines.append(TextLine("ובאותו היום יצאנו לדרך הארוכה " + extra, 545, 630, 12))
    lines.extend([TextLine(labels[0] + " הערה מן המהדורה", 545, 245, 9),
                  TextLine("הראשונה של הספר.", 545, 232, 9),
                  TextLine(labels[1] + " " + last, 545, 219, 9)])
    return PdfPage(lines=lines, rules=[(420, 260, 545, 260)])


class PrintedNotesTest(unittest.TestCase):
    def read(self, *pages, **kwargs):
        data = make_pdf(list(pages))
        with patch("heocr.pdf.printed_notes.attach"):
            before = heocr.extract(data, ocr=False, **kwargs)
        doc = heocr.extract(data, ocr=False, **kwargs)
        self.assertEqual(heocr.validate(doc.to_dict()), [])
        self.assertEqual(doc.text, before.text)
        return doc, before

    def test_inside_the_sentence(self):
        doc, before = self.read(_page())
        refs = [(b.text[:r["offset"]][-4:], b.text[r["offset"]], r["id"]) for b in doc.blocks for r in b.note_refs or ()]
        self.assertEqual(refs, [("תחנה", ",", "pdf-1-8"), ("רייה", ",", "pdf-1-9")])
        self.assertIn("בתחנה8", before.text)
        self.assertIn("בתחנה[^pdf-1-8],", doc.markdown)
        self.assertEqual(doc.markdown.count("הראשונה של הספר"), 1)
        with ZipFile(BytesIO(doc.to_docx())) as archive:
            main = ElementTree.fromstring(archive.read("word/document.xml"))
            foot = ElementTree.fromstring(archive.read("word/footnotes.xml"))
            self.assertEqual(len(main.findall(".//{*}footnoteReference")), 2)
            self.assertEqual(len(foot.findall(".//{*}footnoteRef")), 2)
            self.assertNotIn("זו הערה", "".join(main.itertext()))
            self.assertEqual("".join(foot.itertext()).count("זו הערה"), 1)

    def test_ambiguous_page_is_unchanged(self):
        for options in (dict(calls=("8", "8")), dict(calls=("9", "8")), dict(extra="נשארו 9 בקבוקים"),
                        dict(first="1910"), dict(lift=0), dict(last="וכאן נמשכת ההערה"),
                        dict(labels=("8", "10"), calls=("8", "10"))):
            with self.subTest(options):
                doc, before = self.read(_page(**options))
                self.assertEqual(doc.to_dict(), before.to_dict())

    def test_zone_switch(self):
        doc, before = self.read(_page(), footnote_zones=False)
        self.assertEqual(doc.to_dict(), before.to_dict())
        self.assertFalse(any(b.note_refs for b in doc.blocks))

    def test_raised_number_inside_a_formula_or_date_is_not_a_call(self):
        for word in ("x", "סמ", "קילומטר", "תאריך 12.4.2020"):
            with self.subTest(word):
                doc, before = self.read(_page(first=word))
                self.assertEqual(doc.to_dict(), before.to_dict())

    def test_after_a_full_stop(self):
        doc, _ = self.read(_page(first="בתחנה."))
        self.assertIn("בתחנה.[^pdf-1-8]", doc.markdown)

    def test_list_items_are_not_prose(self):
        from heocr.pdf.printed_notes import attach

        def list_item(doc, evidence, links):
            next(b for b in doc.blocks if b.role == "body").kind = "list_item"
            attach(doc, evidence, links)

        with patch("heocr.pdf.printed_notes.attach", list_item):
            doc = heocr.extract(make_pdf([_page()]), ocr=False)
        self.assertFalse(any(b.note_refs for b in doc.blocks))

    def test_a_note_continues_on_the_next_page(self):
        next_page = PdfPage(lines=[TextLine("שורה ארוכה מגוף העמוד הבא בספר", 545, 670, 12),
                                   TextLine("כאן ממשיכה ההערה בעמוד הבא.", 545, 245, 9)],
                            rules=[(420, 260, 545, 260)])
        doc, before = self.read(_page(), next_page)
        self.assertEqual(doc.to_dict(), before.to_dict())
        self.assertFalse(any(b.note_refs for b in doc.blocks))

    def test_a_prior_reference_wins(self):
        from heocr.pdf.printed_notes import attach

        def explicit(doc, evidence, links):
            block = next(b for b in doc.blocks if b.role == "body")
            block.note_refs = [{"kind": "footnote", "id": "prior", "offset": 0}]
            attach(doc, evidence, links)

        with patch("heocr.pdf.printed_notes.attach", explicit):
            doc = heocr.extract(make_pdf([_page()]), ocr=False)
        self.assertEqual([r["id"] for b in doc.blocks for r in b.note_refs or ()], ["prior"])
        self.assertFalse(any(b.note_id for b in doc.blocks))


    def test_one_way_link_blocks_the_page(self):
        from heocr.pdf.footnote_links import _Link

        with patch("heocr.pdf.footnote_links._links", return_value=[_Link((1, 2, 3, 4), (8, 10), "8")]):
            doc, before = self.read(_page())
        self.assertEqual(doc.to_dict(), before.to_dict())

    def test_reciprocal_links_disambiguate_chapter_numbers(self):
        from heocr.pdf.footnote_links import _Link

        page = _page(extra="פרק 8")
        links = []
        for i, (label, y) in enumerate((("8", 245), ("9", 219))):
            glyph = page.lines[3 * i + 1]
            x, top = glyph.x - 2, page.height - glyph.y
            dest = 542, page.height - y - 3
            links.extend([_Link((x - 2, top - 5, x + 2, top + 3), dest, label),
                          _Link((540, dest[1] - 3, 545, dest[1] + 3), (x, top), label)])
        with patch("heocr.pdf.footnote_links._links", return_value=links):
            doc, _ = self.read(page)
        self.assertEqual(sum(len(b.note_refs or ()) for b in doc.blocks), 2)
        links[-1] = _Link(links[-1].box, (42, 82), "9")
        with patch("heocr.pdf.footnote_links._links", return_value=links):
            doc, before = self.read(page)
        self.assertEqual(doc.to_dict(), before.to_dict())

    def test_two_labels_in_one_note_block(self):
        from dataclasses import replace
        from heocr.pdf.printed_notes import attach

        def shared(doc, evidence, links):
            notes = [b for b in doc.blocks if b.role == "footnote"]
            self.assertEqual(len(notes), 2)
            i = doc.blocks.index(notes[0])
            lines = notes[0].lines + notes[1].lines
            doc.blocks[i:i + 2] = [replace(notes[0], lines=lines, text="\n".join(line.text for line in lines))]
            attach(doc, evidence, links)

        with patch("heocr.pdf.printed_notes.attach", shared):
            doc = heocr.extract(make_pdf([_page()]), ocr=False)
        self.assertEqual([b.note_id for b in doc.blocks if b.role == "footnote"], ["pdf-1-8", "pdf-1-9"])
        self.assertIn("[^pdf-1-9]: זו הערה שנייה.", doc.markdown)
