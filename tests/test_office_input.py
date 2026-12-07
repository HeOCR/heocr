"""Invented native Office files exercised through the public API and CLI."""

import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from zipfile import ZipFile

import heocr
from heocr.cli import main
from tests.synth import docx, pptx, xlsx


def change_parts(data: bytes, edit) -> bytes:
    out = io.BytesIO()
    with ZipFile(io.BytesIO(data)) as source, ZipFile(out, "w") as dest:
        for name in source.namelist():
            dest.writestr(name, edit(name, source.read(name)))
    return out.getvalue()


class OfficeInputTest(unittest.TestCase):
    def read(self, data: bytes, **options):
        doc = heocr.extract(data, convert=False, ocr=False, **options)
        record = doc.to_dict()
        self.assertEqual(heocr.validate(record), [])
        self.assertEqual(doc.unread, [])
        self.assertEqual({block["source"] for block in record["blocks"]}, {"office_xml"})
        return record

    def test_word_bidi_and_footnotes_inside_list_cells(self) -> None:
        rtl_number = '\u200f-12.50'
        body = (
            '<w:dir w:val="rtl"><w:r><w:rPr><w:rtl/></w:rPr><w:t>'
            + rtl_number + '</w:t></w:r><w:bdo w:val="ltr">'
            + '<w:r><w:t xml:space="preserve"> (A7)</w:t></w:r></w:bdo></w:dir>'
        )
        footnote = '<w:r><w:footnoteReference w:id="3"/></w:r>'
        cell_para = docx.para(body, footnote, num_id=1)
        table = docx.table([["", "+7.00"]]).replace(docx.para(), cell_para, 1)
        literal = "http://purl.oclc.org/ooxml/officeDocument/relationships/example"
        data = docx.Docx(
            body=[docx.para("כותרת", outline=0), table, docx.para(literal)],
            footnotes={3: "סכום לדוגמה בלבד"},
            abstracts=[docx.abstract_num(0, [docx.lvl(0, text="%1.")])],
            nums=[docx.num(1, 0)],
        ).build()
        # Strict Word files use different relationship types for numbering and footnotes.
        def strict(_name, part):
            return part.replace(
                b"http://schemas.openxmlformats.org/wordprocessingml/2006/main",
                b"http://purl.oclc.org/ooxml/wordprocessingml/main",
            ).replace(
                b"http://schemas.openxmlformats.org/officeDocument/2006/relationships",
                b"http://purl.oclc.org/ooxml/officeDocument/relationships",
            )
        for source in (data, change_parts(data, strict)):
            for repairs in (True, False):
                with self.subTest(strict=source != data, repairs=repairs):
                    record = self.read(source, repairs=repairs)
                    heading, grid, closing, note = record["blocks"]
                    self.assertEqual((heading["kind"], closing["text"], grid["direction"]), ("heading", literal, "rtl"))
                    first, second = grid["cells"][0]
                    number = "-12.50" if repairs else rtl_number
                    self.assertEqual((first["text"], second["text"]), (f"1. {number} (A7)", "+7.00"))
                    self.assertEqual(
                        [(run["kind"], run["direction"], first["text"][run["start"]:run["end"]]) for run in first["bidi_runs"]],
                        [("embedding", "rtl", f"{number} (A7)"), ("run", "rtl", number), ("override", "ltr", " (A7)")],
                    )
                    self.assertEqual(first["note_refs"], [{"kind": "footnote", "id": "3", "offset": len(first["text"])}])
                    self.assertEqual((note["role"], note["note_id"], note["text"]), ("footnote", "3", "סכום לדוגמה בלבד"))
        first["bidi_runs"][0]["end"] = len(first["text"]) + 1
        first["note_refs"][0]["offset"] = -1
        self.assertTrue(any("bidi_runs" in error for error in heocr.validate(record)))
        self.assertTrue(any("note_refs" in error for error in heocr.validate(record)))

    def test_slide_layout_lists_bidi_order_tables_and_notes(self) -> None:
        inherited = pptx.shape([], (380, 95, 300, 85), ph="body", idx=7).replace(
            "<a:bodyPr/>",
            '<a:bodyPr/><a:lstStyle><a:lvl1pPr rtl="1">'
            '<a:buAutoNum type="arabicPeriod" startAt="4"/><a:defRPr><a:rtl/></a:defRPr>'
            '</a:lvl1pPr></a:lstStyle>',
        )
        first = '<a:p><a:r><a:t>\u200fעלות -2.25</a:t></a:r><a:r><a:rPr><a:rtl val="0"/></a:rPr><a:t> (B2)</a:t></a:r></a:p>'
        second = '<a:p><a:r><a:t>סעיף הבא</a:t></a:r></a:p>'
        unlabeled = '<a:p><a:pPr><a:buNone/></a:pPr><a:r><a:t>בלי תווית</a:t></a:r></a:p>'
        data = pptx.Deck(rtl=True, layout_shapes=[inherited], slides=[pptx.Slide([
            pptx.shape([pptx.para("משמאל")], (50, 100, 240, 75)),
            pptx.shape([first, second, unlabeled], ph="body", idx=7),
            pptx.table([["+3.50", "-2.25"]]),
        ], notes=[pptx.para("הערה לשקף")])]).build()
        record = self.read(data)
        right, next_item, no_label, left, table, notes = record["blocks"]
        self.assertEqual((right["text"], right["label"], right["direction"]), ("עלות -2.25 (B2)", "4.", "rtl"))
        self.assertEqual((next_item["text"], next_item["label"], no_label["kind"], left["text"]), ("סעיף הבא", "5.", "text", "משמאל"))
        self.assertEqual(
            [(run["direction"], right["text"][run["start"]:run["end"]]) for run in right["bidi_runs"]],
            [("rtl", "עלות -2.25"), ("ltr", " (B2)")],
        )
        self.assertEqual(([cell["text"] for cell in table["cells"][0]], table["direction"]), (["+3.50", "-2.25"], "rtl"))
        self.assertEqual((notes["role"], notes["slide"], notes["text"]), ("notes", 1, "הערה לשקף"))

    def test_workbook_cli_logical_cells_choose_their_own_direction(self) -> None:
        book = xlsx.Workbook(xfs=[0, 164, 164, 164], num_fmts={164: "+0.00;-0.00;0.00"}, sheets=[xlsx.Sheet(
            "נתונים", rtl=True, rows=[xlsx.row(1, [
                xlsx.c("A1", "-412.75", s=1),
                xlsx.c("B1", "2.25", s=2, f="10-7.75"),
                xlsx.c("C1", inline="מזהה (AB-12)", s=3),
                xlsx.c("D1", 0, s=3),
            ])], comments={"B1": "ערך מחושב"},
        )]).build()
        def replace_styles(name, data):
            if name != "xl/styles.xml":
                return data
            return data.replace(
                b'<cellXfs><xf numFmtId="0"/><xf numFmtId="164"/><xf numFmtId="164"/><xf numFmtId="164"/></cellXfs>',
                b'<cellStyleXfs><xf><alignment readingOrder="2"/></xf></cellStyleXfs>'
                b'<cellXfs><xf numFmtId="0"/><xf numFmtId="164" xfId="0"/>'
                b'<xf numFmtId="164" xfId="0" applyAlignment="1"><alignment readingOrder="1"/></xf>'
                b'<xf numFmtId="164" xfId="0" applyAlignment="1"><alignment readingOrder="0"/></xf></cellXfs>',
            )
        data = change_parts(book, replace_styles)
        record = self.read(data)
        heading, table, comment = record["blocks"]
        self.assertEqual((heading["text"], table["direction"], comment["note_id"]), ("נתונים", "rtl", "נתונים!B1"))
        self.assertEqual(
            [(cell["text"], cell.get("direction")) for cell in table["cells"][0]],
            [("-412.75", "rtl"), ("+2.25", "ltr"), ("מזהה (AB-12)", None), ("0.00", None)],
        )
        with TemporaryDirectory() as tmp:
            path, output = Path(tmp) / "input.xlsx", Path(tmp) / "record.json"
            path.write_bytes(data)
            self.assertEqual(main([str(path), "--no-convert", "--no-ocr", "-o", str(output)]), 0)
            self.assertEqual(json.loads(output.read_text(encoding="utf-8"))["blocks"], record["blocks"])

        # A legacy drawing can contain other objects as well as the graphic for a comment.
        mixed = change_parts(data, lambda name, part: part.replace(
            b"</xml>", b'<v:shape><x:ClientData ObjectType="Button"/></v:shape></xml>',
        ) if name.endswith(".vml") else part)
        doc = heocr.extract(mixed, convert=False, ocr=False)
        self.assertEqual([item.reason for item in doc.unread], ["xlsx_drawing_not_read"])
        self.assertEqual([block.text for block in doc.blocks if block.role == "comment"], ["ערך מחושב"])
