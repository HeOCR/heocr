import unittest

import heocr
from tests.synth.docx import Docx, para, run


def simple(instruction, value):
    return f'<w:fldSimple w:instr="{instruction}">{value}</w:fldSimple>'


def complex_field(*, end=True):
    # The instruction is split across runs. The result and its end tag share a run.
    return (
        '<w:r><w:fldChar w:fldCharType="begin"/><w:instrText> NUM</w:instrText></w:r>'
        '<w:r><w:instrText>PAGES </w:instrText><w:fldChar w:fldCharType="separate"/></w:r>'
        '<w:r><w:t>IV</w:t>'
        + ('<w:fldChar w:fldCharType="end"/>' if end else '')
        + '</w:r>'
    )


class CachedFieldsTest(unittest.TestCase):
    def test_exports_visible_simple_and_complex_values_in_order(self):
        docx = Docx()
        docx.body = [para("עמוד ", simple(" PAGE ", run("2")), " מתוך ", complex_field(), " בגיליון")]
        source = docx.build()
        before = heocr.extract(source, ocr=False, docx_fields=False)
        after = heocr.extract(source, ocr=False, docx_fields=True)
        self.assertEqual(after.blocks[0].fields, [
            {"kind": "PAGE", "value": "2"}, {"kind": "NUMPAGES", "value": "IV"},
        ])
        self.assertEqual(before.text, after.text)
        self.assertEqual(before.markdown, after.markdown)
        self.assertEqual(heocr.validate(after.to_dict()), [])
        self.assertNotIn("fields", before.to_dict()["blocks"][0])

    def test_unsupported_hidden_incomplete_and_nested_are_byte_identical(self):
        docx = Docx()
        docx.body = [
            para("גלוי ", simple("PAGEREF REF", run("1"))),
            para("גלוי ", simple("PAGE", run("2", hidden=True))),
            para("גלוי ", simple("PAGE", simple("NUMPAGES", run("3")))),
            para("גלוי ", complex_field(end=False)),
        ]
        source = docx.build()
        self.assertEqual(heocr.extract(source, ocr=False, docx_fields=True).to_json(),
                         heocr.extract(source, ocr=False).to_json())

    def test_schema_rejects_nonpagination_field_and_blank_cache(self):
        source = Docx()
        source.body = [para(simple("PAGE", run("2")))]
        record = heocr.extract(source.build(), ocr=False, docx_fields=True).to_dict()
        record["blocks"][0]["fields"] = [{"kind": "PAGE", "value": " "}]
        self.assertTrue(heocr.validate(record))
        record["blocks"][0]["fields"] = [{"kind": "INCLUDETEXT", "value": "2"}]
        self.assertTrue(heocr.validate(record))
