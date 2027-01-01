"""Editable Word slots on native forms. Only generated sources are used."""

import io
import unittest
import zipfile
from xml.etree import ElementTree as ET

from heocr import extract
from tests.synth.empty_choices import LABELS, ROWS, choices, symbols


def word(doc):
    with zipfile.ZipFile(io.BytesIO(doc.to_docx())) as archive:
        body = ET.fromstring(archive.read("word/document.xml"))
    return " ".join("".join(t.text or "" for t in p.iterfind(".//{*}t")) for p in body.iterfind(".//{*}p"))


class EmptyChoices(unittest.TestCase):
    def test_side_and_scope(self):
        for left in (False, True):
            with self.subTest(left=left):
                doc = extract(choices(left=left), ocr=False)
                before = doc.to_dict()
                self.assertNotIn("☐", doc.text)
                editable = word(doc)
                self.assertEqual(editable.count("☐"), 2, editable)
                for label in LABELS:
                    self.assertIn(label + " ☐" if left else "☐ " + label, editable)
                self.assertEqual(doc.to_dict(), before)
                self.assertEqual(word(doc), editable)

    def test_symbol_shape_matters(self):
        for hollow in (False, True):
            doc = extract(symbols(hollow), ocr=False)
            self.assertEqual(doc.text.count("•"), 2, doc.text)
            self.assertEqual(word(doc).count("☐"), 2 if hollow else 0)

    def test_changed_block_has_no_slot(self):
        doc = extract(choices(), ocr=False)
        for block in doc.blocks:
            block.text = "תוכן חדש"
        self.assertNotIn("☐", word(doc))

    def test_marks_are_never_called_empty(self):
        for paint in ("490 652 m 498 660 l 490 660 m 498 652 l S", "0.9 g 494 656 1 1 re f"):
            with self.subTest(paint=paint):
                text = word(extract(choices(extra=[paint]), ocr=False))
                self.assertNotIn("☐ " + LABELS[0], text)
                self.assertIn("☐ " + LABELS[1], text)

    def test_no_new_fields(self):
        for source in (
            choices(title="דוח פעילות"), choices(title="חשבונית מס"), choices(title="פרק שלישי"),
            choices(annotation=True), choices(omit=ROWS, grid=True), choices(omit=ROWS, extra=["310 610 m 505 610 l S"]),
            choices(omit=ROWS[:1]), choices(extra=["504 650 12 12 re S", "504 618 12 12 re S"]),
        ):
            self.assertNotIn("☐", word(extract(source, ocr=False)))
