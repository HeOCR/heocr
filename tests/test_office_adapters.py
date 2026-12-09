"""Invented native output fixtures. No reader binaries or real documents are needed."""

import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from heocr.contract import validate
from heocr.office_adapters import adapt


BODY = "בדיקת שקד AB-42 ‏-12.50"
CELL = "תא ירח"
NOTE = "הערה בדויה"
SHEET = "גיליון בדוי"
DIGEST = hashlib.sha256(b"invented Office input").hexdigest()


def docling_export(fmt):
    def ref(collection, index):
        return {"$ref": f"#/{collection}/{index}"}

    table = {
        "label": "table",
        "data": {"table_cells": [
            {"text": CELL, "start_row_offset_idx": 0, "end_row_offset_idx": 2,
             "start_col_offset_idx": 1, "end_col_offset_idx": 3},
            {"text": "0", "start_row_offset_idx": 1, "end_row_offset_idx": 2,
             "start_col_offset_idx": 0, "end_col_offset_idx": 1},
        ]},
    }
    body = dict(label="section_header", level=2, text=BODY)
    ancillary = dict(label="text", text=NOTE, content_layer="notes" if fmt == "pptx" else "furniture")
    content = [ref("texts", 0), ref("tables", 0), ref("texts", 1)]
    if fmt == "pptx":
        for item in (table, body, ancillary):
            item["prov"] = [{"page_no": 2}]
    if fmt == "xlsx":
        content = [dict(label="sheet", name=SHEET, children=content)]
    return {"body": {"children": content}, "texts": [body, ancillary], "tables": [table],
            "furniture": {"children": [dict(name="page header", text="כותרת עמוד בדויה")]},
            "origin": {"filename": "/tmp/do-not-copy.docx"}}


def markitdown_export(fmt):
    table = f"| כותרת | סכום |\n| --- | --- |\n| {CELL} | -12.50 |\n"
    if fmt == "pptx":
        return f"<!-- Slide number: 1 -->\n\n{BODY}\n\n{table}\n### Notes:\n\n{NOTE}\n\n<!-- Slide number: 2 -->\n\nסוף"
    heading = SHEET if fmt == "xlsx" else "כותרת בדויה"
    return f"## {heading}\n\n{BODY}\n\n- פריט ראשון\n\n{table}"


def unstructured_export(fmt):
    return [
        {"type": "Title", "text": BODY, "metadata": {"page_number": 2, "filename": "/tmp/do-not-copy.pptx"}},
        {"type": "Table", "text": CELL, "metadata": {"page_number": 2, "page_name": SHEET,
         "text_as_html": f"<table><tr><td rowspan='2'>{CELL}</td><td>17</td></tr><tr><td>0</td></tr></table>"}},
        {"type": "Footer", "text": NOTE},
    ]


def pandoc_export():
    def node(tag, value):
        return {"t": tag, "c": value}

    attr = ["", [], []]
    body = node("Para", [node("Str", BODY), node("Note", [node("Para", [node("Str", NOTE)])])])
    cell = [attr, {"t": "AlignDefault"}, 1, 2, [node("Plain", [node("Str", CELL)])]]
    table = node("Table", [attr, [None, []], [], [attr, []], [[attr, 0, [], [[attr, [cell]]]]], [attr, []]])
    return {"pandoc-api-version": [1, 23, 1], "meta": {}, "blocks": [body, table]}


class OfficeAdaptersTests(unittest.TestCase):
    @staticmethod
    def adapt(reader, raw, fmt, **options):
        return adapt(reader, raw, format=fmt, sha256=DIGEST, size=21, reader_version="invented", **options)

    def test_all_supported_native_outputs_produce_valid_ordered_records(self):
        for reader, export, formats in (
            ("docling", docling_export, ("docx", "pptx", "xlsx")),
            ("markitdown", markitdown_export, ("docx", "pptx", "xlsx")),
            ("unstructured", unstructured_export, ("docx", "pptx", "xlsx")),
            ("pandoc", lambda fmt: pandoc_export(), ("docx",)),
        ):
            for fmt in formats:
                with self.subTest(reader=reader, format=fmt):
                    record = self.adapt(reader, export(fmt), fmt)
                    self.assertEqual(record["schema"], "heocr_document.v1")
                    self.assertEqual(validate(record), [])
                    self.assertEqual(record["document"]["sha256"], DIGEST)
                    self.assertEqual(record["document"]["bytes"], 21)
                    self.assertEqual(record["document"]["format"], fmt)
                    self.assertEqual(record["producer"]["components"][reader], "invented")
                    self.assertEqual(record["pages"], [])
                    blocks = record["blocks"]
                    self.assertEqual([block["id"] for block in blocks], [f"b{i}" for i in range(len(blocks))])
                    self.assertTrue(all(block["tool"] == reader for block in blocks))
                    body = next(i for i, block in enumerate(blocks) if block.get("text") == BODY)
                    table = next(i for i, block in enumerate(blocks) if block["kind"] == "table")
                    self.assertLess(body, table)
                    self.assertIn(CELL, [cell["text"] for row in blocks[table]["cells"] for cell in row])
                    self.assertNotIn("/tmp/", json.dumps(record))
                    if fmt == "pptx":
                        self.assertGreater(blocks[table]["slide"], 0)
                    if fmt == "xlsx":
                        self.assertEqual(blocks[table]["checks"]["office_sheet"], SHEET)

    def test_ancillary_roles_and_spans(self):
        docling = self.adapt("docling", docling_export("pptx"), "pptx")["blocks"]
        self.assertEqual([b["role"] for b in docling], ["body", "body", "notes", "header"])
        cells = docling[1]["cells"]
        self.assertEqual(cells[0][0]["flags"], ["external_cell_not_emitted"])
        self.assertEqual(cells[0][1], {"text": CELL, "rowspan": 2, "colspan": 2})
        self.assertEqual(cells[1][1], {"text": "", "colspan": 2, "flags": ["merged_above"]})
        markdown = self.adapt("markitdown", markitdown_export("pptx"), "pptx")["blocks"]
        self.assertEqual([(b["role"], b["slide"]) for b in markdown],
                         [("body", 1), ("body", 1), ("notes", 1), ("body", 2)])
        self.assertNotIn("Notes:", [b.get("text") for b in markdown])
        unstructured = self.adapt("unstructured", unstructured_export("xlsx"), "xlsx")["blocks"]
        self.assertEqual(unstructured[2]["role"], "footer")
        self.assertEqual(unstructured[1]["cells"][1], [{"text": "", "flags": ["merged_above"]}, {"text": "0"}])
        pandoc = self.adapt("pandoc", pandoc_export(), "docx")["blocks"]
        self.assertEqual(pandoc[0]["note_refs"], [{"kind": "footnote", "id": "1", "offset": len(BODY)}])
        self.assertEqual(pandoc[2]["note_id"], "1")
        self.assertEqual(pandoc[2]["role"], "footnote")
        self.assertEqual(pandoc[1]["cells"], [[{"text": CELL, "colspan": 2}]])

    def test_empty_partial_unsupported_and_unstructured_unparsed_table(self):
        record = self.adapt("unstructured", [], "docx", partial=True)
        self.assertEqual([u["reason"] for u in record["unread"]], ["external_reader_partial", "external_reader_empty"])
        item = self.adapt("unstructured", [{"type": "Table", "text": CELL}], "docx")["blocks"][0]
        self.assertEqual(item["text"], CELL)
        self.assertIn("external_table_cells_unavailable", item["flags"])
        with self.assertRaisesRegex(ValueError, "unsupported Office adapter"):
            self.adapt("pandoc", pandoc_export(), "xlsx")

    def test_cyclic_docling_reference_is_refused(self):
        raw = {"body": {"children": [{"$ref": "#/body"}]}}
        with self.assertRaisesRegex(ValueError, "cyclic Docling reference"):
            self.adapt("docling", raw, "docx")

    def test_one_batch_command_emits_all_records(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            outputs = {"docling": ("docx", docling_export("docx")),
                       "markitdown": ("pptx", markitdown_export("pptx")),
                       "unstructured": ("xlsx", unstructured_export("xlsx")),
                       "pandoc": ("docx", pandoc_export())}
            rows = []
            for reader, (fmt, output) in outputs.items():
                (root / reader).write_text(output if isinstance(output, str) else json.dumps(output), encoding="utf-8")
                rows.append({"reader": reader, "format": fmt, "reader_version": "invented", "sha256": DIGEST,
                             "bytes": 21, "output": reader})
            manifest = root / "manifest.jsonl"
            manifest.write_text("\n".join(map(json.dumps, rows)) + "\n", encoding="utf-8")
            result = subprocess.check_output([sys.executable, "-X", "utf8", "-m", "heocr.office_adapters", str(manifest)])
            for record, reader in zip(map(json.loads, result.splitlines()), outputs, strict=True):
                self.assertEqual(record["blocks"][0]["tool"], reader)
                self.assertEqual(validate(record), [])
