import io
import unittest
from zipfile import ZipFile

from defusedxml.ElementTree import fromstring

import heocr
from tests.synth.pdf_forms import acro_form, annotated, filled_page, layers_and_attachment


def read(body):
    doc = heocr.extract(body, ocr=False, convert=False)
    doc.to_dict()
    return doc


def views(doc):
    with ZipFile(io.BytesIO(doc.to_docx())) as archive:
        root = fromstring(archive.read("word/document.xml"))
    return doc.text, doc.markdown, " ".join(t.text or "" for t in root.iterfind(".//{*}t"))


class VisiblePdfTest(unittest.TestCase):
    def test_painted_value_once_and_beside_label(self):
        for kind in ("Tx", "FreeText", "Stamp", "Ch", "Sig"):
            for flattened in (False, True):
                with self.subTest(kind=kind, flattened=flattened):
                    doc = read(annotated(kind=kind, flattened=flattened))
                    for text in views(doc):
                        self.assertEqual(text.count("Reed"), 1, text)
                        self.assertLess(text.index("Applicant"), text.index("Reed"))
                        self.assertLess(text.index("Reed"), text.index("Request"))

    def test_stored_value_is_not_a_substitute_for_print(self):
        doc = read(annotated(stored="Pine"))
        self.assertEqual(doc.form_fields[0]["value"], "Pine")
        self.assertEqual(doc.form_fields[0]["drawn_value"], "Reed")
        self.assertIn("pdf_field_appearance_differs", [u.reason for u in doc.unread])
        for text in views(doc):
            self.assertNotIn("Pine", text)
            self.assertIn("Reed", text)
        hidden = read(annotated(hidden=True))
        self.assertEqual(hidden.form_fields[0]["value"], "Reed")
        self.assertNotIn("Reed", hidden.text)

    def test_generated_appearance_and_drawn_signature(self):
        doc = read(annotated(appearance=False))
        self.assertEqual(doc.form_fields[0]["value"], "Reed")
        self.assertTrue("Reed" in doc.text or any(u.reason == "pdf_appearance_unread" for u in doc.unread))
        signed = read(annotated(kind="Sig", painted="Pine 2030-12-04"))
        for text in views(signed):
            self.assertIn("Pine 2030-12-04", text)

    def test_non_body_comments(self):
        for kind in ("Text", "Highlight", "FreeText"):
            doc = read(annotated(kind=kind, hidden=True))
            self.assertNotIn("Reed", doc.text)
            self.assertNotIn("private comment", doc.text)
            self.assertEqual([u.detail for u in doc.unread if u.reason == "pdf_comments"],
                             ["Comments outside page text: 1"])

    def test_button_appearance_and_selected_radio(self):
        for stale in (True, False):
            doc = read(acro_form(stale_check=stale))
            self.assertIs(doc.form_fields[1]["value"], True)
            for text in views(doc):
                self.assertEqual(text.count("☒"), 1 if stale else 2)
                self.assertEqual(text.count("☐"), 2 if stale else 1)

    def test_only_enabled_layer_and_attachment_name(self):
        doc = read(layers_and_attachment())
        self.assertIn("pdf_hidden_layer", doc.flags)
        self.assertEqual([u.detail for u in doc.unread if u.reason == "pdf_attachment"], ["Attached file: Example.txt"])
        for text in views(doc):
            self.assertIn("Public", text)
            self.assertNotIn("Secret", text)
            self.assertNotIn("Data", text)

    def test_answers_stay_inside_the_table(self):
        doc = read(filled_page())
        rows = [["Visitor 1", "Name Reed", "East"], ["Visitor 2", "Name Pine", "South"],
                ["Visitor 3", "Name Ash", "West"]]
        table, = [b for b in doc.blocks if b.cells]
        self.assertEqual([[c.text for c in row] for row in table.cells], rows)
        for row in rows:
            for text in (doc.text, doc.markdown):
                self.assertIn(" | ".join(row), text)
        for text in views(doc):
            for _, name, region in rows:
                self.assertEqual(text.count(name), 1, text)
                self.assertEqual(text.count(region), 1, text)
        for data, path, row_tag, cell_tag in (
            (doc.to_docx(), "word/document.xml", "tr", "tc"),
            (doc.to_xlsx(), "xl/worksheets/sheet1.xml", "row", "c"),
        ):
            with ZipFile(io.BytesIO(data)) as archive:
                root = fromstring(archive.read(path))
            actual = [["".join(t.text or "" for t in c.iterfind(".//{*}t")) for c in r.findall("{*}"+cell_tag)]
                      for r in root.iterfind(".//{*}"+row_tag)]
            self.assertEqual(actual, rows)
