"""Native Word fixtures for separating table list markers from paragraph text."""

from io import BytesIO
import unittest
from zipfile import ZipFile

from heocr import extract, validate

W = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
CONTENT_TYPES = "http://schemas.openxmlformats.org/package/2006/content-types"
REL = "http://schemas.openxmlformats.org/package/2006/relationships"
OFFICE_REL = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"


def word_table() -> bytes:
    paragraph = (
        '<w:p><w:pPr><w:numPr><w:ilvl w:val="0"/><w:numId w:val="1"/>'
        '</w:numPr></w:pPr><w:r><w:t>א😀</w:t></w:r></w:p>'
    )
    out = BytesIO()
    with ZipFile(out, "w") as archive:
        archive.writestr("[Content_Types].xml", f'<Types xmlns="{CONTENT_TYPES}">'
                         '<Override PartName="/word/document.xml" '
                         'ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>'
                         '</Types>')
        archive.writestr("_rels/.rels", f'<Relationships xmlns="{REL}"><Relationship Id="r1" '
                         f'Type="{OFFICE_REL}/officeDocument" Target="word/document.xml"/></Relationships>')
        archive.writestr("word/_rels/document.xml.rels", f'<Relationships xmlns="{REL}"><Relationship Id="r1" '
                         f'Type="{OFFICE_REL}/numbering" Target="numbering.xml"/></Relationships>')
        archive.writestr("word/numbering.xml", f'<w:numbering xmlns:w="{W}">'
                         '<w:abstractNum w:abstractNumId="0"><w:lvl w:ilvl="0"><w:start w:val="1"/>'
                         '<w:numFmt w:val="decimal"/><w:lvlText w:val="%1."/></w:lvl></w:abstractNum>'
                         '<w:num w:numId="1"><w:abstractNumId w:val="0"/></w:num></w:numbering>')
        archive.writestr("word/document.xml", f'<w:document xmlns:w="{W}"><w:body><w:tbl><w:tr><w:tc>'
                         f'{paragraph}<w:tbl><w:tr><w:tc>{paragraph}</w:tc></w:tr></w:tbl>'
                         '<w:p><w:r><w:t>3. typed</w:t></w:r></w:p>'
                         '</w:tc><w:tc><w:p><w:r><w:t>4. typed</w:t></w:r></w:p></w:tc>'
                         '</w:tr></w:tbl></w:body></w:document>')
    return out.getvalue()


class OfficeCellListLabelTests(unittest.TestCase):
    def test_word_label_offsets_follow_nested_cells_and_unicode(self):
        record = extract(word_table(), ocr=False).to_dict()
        self.assertEqual(validate(record), [])
        cell, typed = record["blocks"][0]["cells"][0]
        self.assertEqual(cell["text"], "1. א😀\n2. א😀\n3. typed")
        self.assertEqual(cell["list_label_spans"], [{"start": 0, "end": 3}, {"start": 6, "end": 9}])
        self.assertEqual(typed, {"text": "4. typed"})
        cell["list_label_spans"][1]["start"] = 2
        self.assertTrue(any("list_label_spans" in error for error in validate(record)))
