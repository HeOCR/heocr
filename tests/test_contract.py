import copy
import json
import unittest

import heocr
from heocr.contract import SCHEMA_ID, Block, Cell, ContractError, Document, Line, Page, Unread, json_schema, validate


def _doc() -> Document:
    doc = Document(sha256="a" * 64, size=10, format="pdf", format_evidence="%PDF- header", page_count=1)
    doc.pages.append(Page(index=0, width=595, height=842, page_class="T1", route="text_layer"))
    doc.blocks.append(
        Block(
            kind="text",
            text="שלום עולם",
            page=0,
            bbox=[10, 10, 100, 20],
            source="text_layer",
            tool="heocr.pdf",
            lines=[Line("שלום עולם", [10, 10, 100, 20])],
        )
    )
    doc.blocks.append(
        Block(kind="table", cells=[[Cell("א"), Cell("ב\nג", colspan=2)]], source="office_xml", direction="rtl")
    )
    return doc


class ContractTest(unittest.TestCase):
    def test_header_rows_count_must_fit_a_table(self) -> None:
        payload = _doc().to_dict()
        payload["blocks"][1]["header_rows"] = 1
        self.assertEqual(validate(payload), [])
        for invalid in (False, True, 0, 2, "1"):
            with self.subTest(invalid=invalid):
                payload["blocks"][1]["header_rows"] = invalid
                self.assertTrue(any("header_rows" in e for e in validate(payload)))
        del payload["blocks"][1]["header_rows"]
        payload["blocks"][0]["header_rows"] = 1
        self.assertTrue(any("header_rows" in e for e in validate(payload)))

    def test_round_trip_is_valid(self) -> None:
        payload = json.loads(_doc().to_json())
        self.assertEqual(payload["schema"], SCHEMA_ID)
        self.assertEqual(validate(payload), [])
        self.assertEqual(payload["blocks"][0]["id"], "b0")
        self.assertEqual(payload["blocks"][1]["cells"][0][1], {"text": "ב\nג", "colspan": 2})
        self.assertEqual(payload["producer"]["version"], heocr.__version__)

    def test_rejects_file_names_and_paths_in_provenance(self) -> None:
        payload = _doc().to_dict()
        bad = copy.deepcopy(payload)
        bad["document"]["filename"] = "tender.pdf"
        self.assertTrue(any("filename" in e for e in validate(bad)))
        bad = copy.deepcopy(payload)
        bad["blocks"][0]["tool"] = "/Users/someone/heocr"
        self.assertTrue(any("filesystem path" in e for e in validate(bad)))
        bad = copy.deepcopy(payload)
        bad["unread"] = [{"scope": "document", "reason": "x", "detail": "C:\\docs\\a.pdf"}]
        self.assertTrue(any("filesystem path" in e for e in validate(bad)))

    def test_content_may_mention_paths(self) -> None:
        doc = _doc()
        doc.blocks[0].text = "ראו /home/user/readme"
        self.assertEqual(validate(doc.to_dict()), [])

    def test_number_readings_are_content_not_paths(self) -> None:
        # A reading of a digit run may start with a slash. It is OCR text, so the path guard skips it;
        # it used to refuse the whole record (ContractError in to_dict). The readings here are invented.
        doc = _doc()
        doc.blocks[0].checks = {
            "number_readings": [
                {"first": "/2.", "second": "12", "model": "eng", "replaced": [["/2.", "12"]]},
                {"first": "// 4 56", "second": "1/4 56", "model": "eng", "used": False},
            ]
        }
        payload = doc.to_dict()
        self.assertEqual(payload["blocks"][0]["checks"]["number_readings"][0]["first"], "/2.")
        self.assertEqual(validate(payload), [])

    def test_unconfirmed_figures_are_content_not_paths(self) -> None:
        payload = _doc().to_dict()
        payload["blocks"][0]["checks"] = {"figures_unconfirmed": [{"line": 3, "text": "/2."}]}
        self.assertEqual(validate(payload), [])

    # What a repaired character, a cached field or a font map may hold; all invented.
    PATH_LIKE_CONTENT = ("/", "//", "/2", "\\", "\\\\", "~", "~/", "C:", "C:/", "C:\\", "file:", "https://example.org/home/a", "/tmp/")

    def test_repaired_characters_are_content_not_paths(self) -> None:
        # One digit put right to "/" refused the record of the whole file.
        for value in self.PATH_LIKE_CONTENT:
            for source, target in ((value, "8"), ("8", value)):
                with self.subTest(source=source, target=target):
                    doc = _doc()
                    repair = {"rule": "font_digit_glyphs", "from": source, "to": target, "count": 1}
                    doc.blocks[0].repairs = [repair]
                    doc.blocks[1].repairs = [repair]
                    payload = doc.to_dict()
                    self.assertEqual(payload["blocks"][0]["repairs"], [repair])
                    self.assertEqual(validate(json.loads(doc.to_json())), [])

    def test_field_values_and_font_maps_are_content_not_paths(self) -> None:
        for value in self.PATH_LIKE_CONTENT:
            with self.subTest(value=value):
                doc = _doc()
                doc.blocks[0].fields = [{"kind": "PAGE", "value": value}]
                doc.font_maps = [{"rule": "font_private_use_by_ocr", "font": value, "map": {"U+E001": value}}]
                payload = doc.to_dict()
                self.assertEqual(payload["font_maps"][0]["map"], {"U+E001": value})
                self.assertEqual(payload["blocks"][0]["fields"][0]["value"], value)

    def test_other_keys_beside_that_content_are_still_guarded(self) -> None:
        for path in ("/Users/someone/run", "/tmp/x", "~/run", "C:\\run", "C:/run", "\\\\host\\run", "file:///run", "model in /home/someone/run"):
            with self.subTest(path=path):
                payload = _doc().to_dict()
                payload["blocks"][0]["repairs"] = [{"rule": path, "from": "8", "to": "/", "count": 1, "model": path}]
                payload["blocks"][0]["fields"] = [{"kind": "PAGE", "value": "1", "source": path}]
                payload["font_maps"] = [{"rule": path, "font": "Invented", "map": {}, "evidence": {"U+E001": path}}]
                payload["producer"]["components"]["model"] = path
                payload["blocks"][0]["tool"] = path
                payload["unread"] = [{"scope": "document", "reason": "x", "detail": path}]
                errors = [e for e in validate(payload) if "filesystem path" in e]
                for where in ("repairs[0].rule", "repairs[0].model", "fields[0].source", "font_maps[0].rule", "font_maps[0].evidence.U+E001",
                              "components.model", "blocks[0].tool", "unread[0].detail"):
                    self.assertTrue(any(where in e for e in errors), (where, errors))

    def test_number_readings_other_keys_are_still_guarded(self) -> None:
        payload = _doc().to_dict()
        payload["blocks"][0]["checks"] = {"number_readings": [{"first": "7", "second": "7", "model": "/tmp/models/x"}],
                                          "note": "/Users/someone/run"}
        errors = validate(payload)
        self.assertTrue(any("number_readings[0].model" in e for e in errors), errors)
        self.assertTrue(any("checks.note" in e for e in errors), errors)

    def test_invalid_enums_and_indexes(self) -> None:
        payload = _doc().to_dict()
        bad = copy.deepcopy(payload)
        bad["pages"][0]["class"] = "T9"
        bad["blocks"][0]["kind"] = "paragraph"
        bad["blocks"][0]["page"] = 3
        bad["blocks"][1]["id"] = "b7"
        errors = validate(bad)
        for needle in ("pages[0].class", "blocks[0].kind", "blocks[0].page", "blocks[1].id"):
            self.assertTrue(any(needle in e for e in errors), needle)

    def test_to_dict_refuses_an_invalid_record(self) -> None:
        doc = _doc()
        doc.blocks[0].role = "sidebar"
        with self.assertRaises(ContractError):
            doc.to_dict()

    def test_unread_is_recorded(self) -> None:
        doc = _doc()
        doc.unread.append(Unread(scope="page", reason="class_T5_no_route", page=0))
        payload = doc.to_dict()
        self.assertEqual(payload["unread"], [{"scope": "page", "reason": "class_T5_no_route", "page": 0}])

    def test_line_unread_scopes_are_additive(self) -> None:
        scopes = ("document", "page", "block", "line", "part_line")
        doc = _doc()
        doc.unread.extend(Unread(scope=scope, reason="invented", page=0, bbox=[10, 10, 20, 20]) for scope in scopes)
        self.assertEqual(tuple(entry["scope"] for entry in doc.to_dict()["unread"]), scopes)
        self.assertEqual(tuple(json_schema()["$defs"]["unread"]["properties"]["scope"]["enum"]), scopes)

    def test_not_an_object(self) -> None:
        self.assertEqual(validate([]), ["record is not an object"])


class ExtractTest(unittest.TestCase):
    def test_unknown_input_is_reported_not_raised(self) -> None:
        doc = heocr.extract(b"just some bytes")
        payload = doc.to_dict()
        self.assertEqual(payload["blocks"], [])
        self.assertEqual(payload["unread"][0]["reason"], "format_not_supported")
        self.assertIn("not_read", payload["flags"])
        self.assertEqual(doc.text, "")


class CellReadingsTest(unittest.TestCase):
    def test_readings_must_name_a_model_and_a_text(self) -> None:
        doc = _doc()
        cell = Cell("100", readings=[{"model": "heb", "text": "00"}, {"model": "eng", "text": "100", "confidence": 95.0}])
        doc.blocks.append(Block(kind="table", cells=[[cell]], page=0, source="ocr", tool="t", ocr={"status": "unverified"}))
        self.assertEqual(heocr.validate(doc.to_dict()), [])
        data = doc.to_dict()
        data["blocks"][-1]["cells"][0][0]["readings"] = [{"text": "00"}]
        self.assertTrue(any("readings" in e for e in heocr.validate(data)))


if __name__ == "__main__":
    unittest.main()
