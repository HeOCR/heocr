"""An isolated short line needs heavier print than the prose it introduces."""

import unittest
from unittest.mock import Mock, patch

import heocr
from heocr.contract import Block, Document, Line, Page
from heocr.models import LINE_READER
from heocr.ocr.crnn import LineReading
from heocr.ocr.tesseract import OcrResult
from tests.synth.bold_openings import BODY, TITLE, scan


def extract(**options):
    data, rows = scan(**options)
    engine = Mock(lang="heocr_modern_measured", route=None, version="fixture", psm=3)
    engine.recognize.return_value = OcrResult(rows)
    reader = Mock(sha256=LINE_READER.sha256, alphabet=tuple(" ".join(s.text for s in rows)),
                  version="fixture", settles_words=False)
    reader.read_many.return_value = [LineReading(row.text) for row in rows]
    with (patch("heocr.pdf.reader.engine_for", return_value=engine),
          patch("heocr.ocr.crnn.line_reader_for", return_value=reader),
          patch("heocr.pdf.reader._taken_by_camera", return_value=False),
          patch("heocr.pdf.reader.short_for_ink", return_value=(False, 0))):
        return heocr.extract(data, check_numbers=False, join_paragraphs=False,
                             ocr_try_turns=False, ocr_recover_lines=False)


class BoldOpeningTest(unittest.TestCase):
    def test_keep_body_size_heading_apart(self):
        for separate, underline in ((False, True), (True, False)):
            with self.subTest(separate=separate):
                doc = extract(separate=separate, underline=underline)
                self.assertEqual(doc.text, "\n".join([TITLE, *BODY]) + "\n")
                self.assertEqual([b.kind for b in doc.blocks], ["heading", "text"])
                heading, prose = doc.blocks
                self.assertEqual((heading.text, heading.level, heading.role), (TITLE, 1, "body"))
                self.assertEqual(prose.text.splitlines(), BODY)
                self.assertEqual(heading.bbox, heading.lines[0].bbox)
                self.assertEqual(heading.ocr["layout_words"], len(TITLE.split()))
                self.assertEqual(prose.ocr["layout_words"], sum(len(t.split()) for t in BODY))
                self.assertIn("ocr_bold_heading", heading.flags)
                self.assertIn("ocr_bold_heading", doc.pages[0].flags)
                self.assertEqual(doc.pages[0].signals["ocr_bold_headings"], 1)
                self.assertIn("# " + TITLE + "\n\n", doc.markdown)
                self.assertEqual(heocr.validate(doc.to_dict()), [])

    def test_numbered_section_requires_indent_and_underline(self):
        title = "ב. מסלולי הליכה ביער"
        doc = extract(title=title, indent=48)
        self.assertEqual([b.kind for b in doc.blocks], ["heading", "text"])
        self.assertEqual(doc.blocks[0].text, title)
        self.assertEqual(doc.text, "\n".join([title, *BODY]) + "\n")
        for opts in (dict(indent=48, underline=False), dict(indent=0)):
            with self.subTest(opts=opts):
                self.assertEqual([b.kind for b in extract(title=title, **opts).blocks], ["text"])

    def test_heading_in_a_shared_block_keeps_line_metadata(self):
        from heocr.ocr.bold_openings import mark

        for unsafe in (False, True):
            lines = [Line(text, [20, i * 20, 220, i * 20 + 10], _words=((text, score),))
                     for i, (text, score) in enumerate(zip([BODY[0], TITLE, BODY[1]], [80, 90, 85]))]
            lines[1]._bold_heading = True
            block = Block("text", "\n".join(l.text for l in lines), lines=lines, source="ocr", page=0,
                          ocr={"status": "unverified", "engine": "crnn", "layout_words": 3},
                          checks={"numbers": 1} if unsafe else None)
            doc = Document("0" * 64, 0, "pdf", "", blocks=[block], pages=[Page(0, 400, 600, "T5", "ocr")])
            before = doc.text
            mark(doc)
            self.assertEqual(doc.text, before)
            if unsafe:
                self.assertEqual(doc.blocks, [block])
                self.assertNotIn("ocr_bold_heading", doc.pages[0].flags)
            else:
                self.assertEqual([b.kind for b in doc.blocks], ["text", "heading", "text"])
                self.assertEqual([b.ocr["layout_confidence"] for b in doc.blocks], [80, 90, 85])
                self.assertEqual([b.lines[0] for b in doc.blocks], lines)

    def test_underline_alone_list_fields_and_emphasis(self):
        for opts in (dict(bold=False), dict(title="2. בחירת שביל הליכה", underline=False),
                     dict(title="אזור מגורים", blank=True), dict(title="2. בחירת שביל הליכה"),
                     dict(title="שם המבקש", blank=True), dict(title="כתובת למשלוח דואר:", blank=True),
                     dict(title="נטייל מחר בבוקר", partial=True), dict(title="עוברים ליד הנחל.")):
            with self.subTest(opts=opts):
                doc = extract(**opts)
                self.assertEqual([b.kind for b in doc.blocks], ["text"])
                self.assertNotIn("ocr_bold_heading", doc.pages[0].flags)
                self.assertNotIn("ocr_bold_headings", doc.pages[0].signals)
