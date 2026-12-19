import unittest

import heocr
from tests.synth.pdf import PdfPage, TextLine, make_pdf


def _report(*, reciprocal=True, target=(71, 77), note_label="1"):
    links = [((106.1, 720, 111.9, 732), target)]
    if reciprocal:
        links.append(((70.1, 65, 75.9, 77), (107, 732)))
    text = [TextLine("Opening prose", 70, 744, rtl=False),
            TextLine("Anchor1", 70, 720, rtl=False),
            TextLine("Closing prose", 70, 696, rtl=False),
            TextLine(f"{note_label} Invented note", 70, 65, rtl=False)]
    return make_pdf([PdfPage(lines=text, links=links)])


class PdfFootnoteLinksTest(unittest.TestCase):
    def test_links_exact_anchor_and_preserves_plain_reading(self):
        data = _report()
        ordinary = heocr.extract(data, ocr=False)
        result = heocr.extract(data, ocr=False, document_roles=True)
        note = next(b for b in result.blocks if b.role == "footnote")
        anchor = next(b for b in result.blocks if b.note_refs)
        self.assertEqual(note.text, "Invented note")
        self.assertEqual(anchor.text, "Anchor")
        self.assertEqual(anchor.note_refs, [{"kind": "footnote", "id": note.note_id, "offset": 6}])
        self.assertEqual(result.text, ordinary.text)
        self.assertEqual(heocr.validate(result.to_dict()), [])

    def test_keeps_ambiguous_and_unmatched_markers(self):
        for options in ({"reciprocal": False}, {"target": (100, 77)}, {"note_label": "2"}):
            with self.subTest(options=options):
                result = heocr.extract(_report(**options), ocr=False, document_roles=True)
                note = next(b for b in result.blocks if b.role == "footnote")
                self.assertIsNone(note.note_id)
                self.assertTrue(all(not b.note_refs for b in result.blocks))
                self.assertIn("Anchor1", result.text)


class PdfEndnoteLinksTest(unittest.TestCase):
    def _endnote_pdf(self, *, reciprocal=True):
        links = [((106.1, 720, 111.9, 732), (71, 410))]
        if reciprocal:
            links.append(((70.1, 400, 75.9, 412), (107, 732)))
        text = [TextLine("Opening prose", 70, 744, rtl=False),
                TextLine("Anchori", 70, 720, rtl=False),
                TextLine("Closing prose", 70, 696, rtl=False),
                TextLine("i Invented end note", 70, 400, rtl=False)]
        return make_pdf([PdfPage(lines=text, links=links)])

    def test_roman_marker_with_reciprocal_links_makes_an_endnote(self):
        result = heocr.extract(self._endnote_pdf(), ocr=False, document_roles=True)
        note = next(b for b in result.blocks if b.role == "endnote")
        anchor = next(b for b in result.blocks if b.note_refs)
        self.assertEqual(note.text, "Invented end note")
        self.assertEqual(anchor.text, "Anchor")
        self.assertEqual(anchor.note_refs, [{"kind": "endnote", "id": note.note_id, "offset": 6}])
        self.assertEqual(heocr.validate(result.to_dict()), [])

    def test_without_a_reciprocal_link_the_line_stays_body_text(self):
        result = heocr.extract(self._endnote_pdf(reciprocal=False), ocr=False, document_roles=True)
        self.assertFalse(any(b.role == "endnote" or b.note_refs for b in result.blocks))
