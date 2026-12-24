import io
import json
import unittest
import zipfile

import heocr
from tests.synth.docx import Docx, abstract_num, lvl, num, para, run, style, table

FIELD = (
    '<w:r><w:fldChar w:fldCharType="begin"/></w:r>'
    '<w:r><w:instrText xml:space="preserve"> PAGEREF _Toc1 \\h </w:instrText></w:r>'
    '<w:r><w:fldChar w:fldCharType="separate"/></w:r>'
    "<w:r><w:t>7</w:t></w:r>"
    '<w:r><w:fldChar w:fldCharType="end"/></w:r>'
)
WHITE = '<w:r><w:rPr><w:color w:val="FFFFFF"/></w:rPr><w:t>ריק</w:t></w:r>'
TEXTBOX = (
    "<w:r><mc:AlternateContent><mc:Choice Requires=\"wps\"><w:drawing><wp:anchor><a:graphic><a:graphicData>"
    "<wps:wsp><wps:txbx><w:txbxContent>" + para("תוכן תיבה") + "</w:txbxContent></wps:txbx></wps:wsp>"
    "</a:graphicData></a:graphic></wp:anchor></w:drawing></mc:Choice>"
    "<mc:Fallback><w:pict><v:shape><v:textbox><w:txbxContent>" + para("תוכן תיבה") + "</w:txbxContent></v:textbox></v:shape></w:pict></mc:Fallback>"
    "</mc:AlternateContent></w:r>"
)
IMAGE = '<w:r><w:drawing><wp:inline><a:graphic><a:graphicData><a:blip r:embed="rId99"/></a:graphicData></a:graphic></wp:inline></w:drawing></w:r>'


def tender() -> bytes:
    d = Docx()
    d.styles = [
        style("Normal", "Normal"),
        style("Heading1", "heading 1", based_on="Normal", outline=0, num_id=1),
        style("Heading2", "heading 2", based_on="Normal", outline=1, num_id=1, ilvl=1),
        style("Appendix", "Appendix Title", based_on="Normal", outline=0),
        style("TOC1", "toc 1", based_on="Normal", outline=0),
        style("Secret", "Secret", kind="character", hidden=True),
        style("ListHeb", "List Hebrew", based_on="Normal", num_id=2),
    ]
    d.styles[0] = d.styles[0].replace('w:type="paragraph"', 'w:type="paragraph" w:default="1"')
    d.abstracts = [
        abstract_num(0, [lvl(0, pstyle="Heading1"), lvl(1, pstyle="Heading2"), lvl(2)]),
        abstract_num(1, [lvl(0, "hebrew1", "%1.")]),
    ]
    d.nums = [num(1, 0), num(2, 1)]
    d.body = [
        para("תוכן עניינים", FIELD, style="TOC1"),
        para("הגדרות", style="Heading1"),
        # The volunteer's case: a hidden paragraph whose text is a literal "2." (not a list item).
        para(run("2.", hidden=True)),
        para("המציע", style="Heading2"),
        para("סעיף משנה", num_id=1, ilvl=2),
        para("תנאי סף", style="Heading1"),
        para("ניסיון", style="Heading2"),
        para("פריט ראשון", style="ListHeb"),
        para("פריט שני", style="ListHeb"),
        para("טקסט ", run("סמוי", rstyle="Secret"), "גלוי", run(" מחוק", deleted=True)),
        para(WHITE),
        para("שורה", "\n", "שנייה"),
        para("לפני ", TEXTBOX, "אחרי"),
        para(IMAGE),
        table(
            [
                ["שם", ("סכום", {"span": 2})],
                [("ספק\n\nראשי", {"vmerge": "restart"}), "100 ₪", "שורה\nשבורה"],
                [("", {"vmerge": "continue"}), "200 ₪", "ג"],
            ]
        ),
        para("1.", outline=0),
        para("נספח א'", style="Appendix"),
    ]
    d.footnotes = {1: "הערת שוליים"}
    d.endnotes = {2: "הערת סיום"}
    d.comments = {0: "הערת סוקר"}
    d.headers = ["כותרת עליונה"]
    d.footers = ["עמוד"]
    return d.build()


class DocxReaderTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.doc = heocr.extract(tender())
        cls.payload = cls.doc.to_dict()
        cls.body = [b for b in cls.doc.blocks if b.role == "body"]

    def find(self, text: str):
        for block in self.doc.blocks:
            if block.text == text:
                return block
        self.fail(f"no block {text!r}")

    def test_format_and_record(self) -> None:
        self.assertEqual(self.payload["document"]["format"], "docx")
        self.assertEqual(heocr.validate(self.payload), [])
        self.assertIn("defusedxml", self.payload["producer"]["components"])

    def test_only_leading_rows_repeat_as_table_headers(self) -> None:
        rows = ["<w:tblHeader/>", '<w:tblHeader w:val="true"/>',
                '<w:tblHeader w:val="0"/>', "<w:tblHeader/>"]
        authored = [f'<w:tr><w:trPr>{props}</w:trPr><w:tc>{para(f"Row {n}")}</w:tc></w:tr>'
                    for n, props in enumerate(rows, 1)]
        source = Docx()
        source.body = [f'<w:tbl>{"".join(authored)}</w:tbl>', f'<w:tbl>{"".join(authored[2:])}</w:tbl>']
        payload = heocr.extract(source.build(), ocr=False).to_dict()
        first, second = payload["blocks"]
        self.assertEqual(first["header_rows"], 2)
        self.assertEqual([row[0]["text"] for row in first["cells"]], ["Row 1", "Row 2", "Row 3", "Row 4"])
        self.assertNotIn("header_rows", second)
        self.assertEqual(heocr.validate(payload), [])

    def test_heading_numbers_from_styles(self) -> None:
        headings = [(b.label, b.text, b.level) for b in self.body if b.kind == "heading"]
        self.assertEqual(
            headings,
            [("1.", "הגדרות", 1), ("1.1.", "המציע", 2), ("2.", "תנאי סף", 1), ("2.1.", "ניסיון", 2), (None, "נספח א'", 1)],
        )

    def test_list_items(self) -> None:
        self.assertEqual(self.find("סעיף משנה").label, "1.1.1.")
        self.assertEqual(self.find("סעיף משנה").kind, "list_item")
        self.assertEqual([self.find("פריט ראשון").label, self.find("פריט שני").label], ["א.", "ב."])

    def test_list_item_level_is_the_numbering_level(self) -> None:
        # A list item carries its nesting depth (0 = outermost), so a reader can rebuild "1." > "1.1." without parsing the label.
        self.assertEqual(self.find("סעיף משנה").level, 2)
        self.assertEqual([self.find("פריט ראשון").level, self.find("פריט שני").level], [0, 0])

    def test_toc_and_letterless_outline_are_not_headings(self) -> None:
        toc = self.find("תוכן עניינים7")
        self.assertEqual(toc.kind, "text")
        self.assertEqual(self.find("1.").kind, "text")

    def test_hidden_deleted_white_and_field_codes(self) -> None:
        mixed = self.find("טקסט גלוי")
        self.assertIn("hidden_text_dropped", mixed.flags)
        self.assertNotIn("ריק", self.doc.text)
        self.assertNotIn("PAGEREF", self.doc.text)
        self.assertNotIn("מחוק", self.doc.text)
        self.assertIn("hidden_paragraph_dropped", self.doc.flags)
        self.assertIn("white_paragraph_dropped", self.doc.flags)

    def test_line_break_and_text_box_once(self) -> None:
        self.assertEqual(self.find("שורה\nשנייה").direction, "rtl")
        self.assertEqual(self.find("לפני אחרי").kind, "text")
        boxes = [b for b in self.doc.blocks if b.text == "תוכן תיבה"]
        self.assertEqual(len(boxes), 1)
        self.assertEqual(boxes[0].role, "textbox")

    def test_image_is_reported(self) -> None:
        self.assertEqual(sum(b.kind == "figure" for b in self.doc.blocks), 1)
        self.assertIn("image_not_read", [u.reason for u in self.doc.unread])

    def test_table(self) -> None:
        tables = [b for b in self.doc.blocks if b.kind == "table"]
        self.assertEqual(len(tables), 1)
        t = tables[0]
        self.assertEqual(t.direction, "rtl")
        cells = [[(c.text, c.colspan, c.rowspan) for c in row] for row in t.cells]
        self.assertEqual(
            cells,
            [
                [("שם", 1, 1), ("סכום", 2, 1)],
                [("ספק\nראשי", 1, 2), ("100 ₪", 1, 1), ("שורה\nשבורה", 1, 1)],
                [("", 1, 1), ("200 ₪", 1, 1), ("ג", 1, 1)],
            ],
        )
        self.assertIn("merged_above", t.cells[2][0].flags)
        self.assertIn("| שם | סכום |  |\n|---|---|---|\n| ספק<br>ראשי | 100 ₪ | שורה<br>שבורה |", self.doc.markdown)

    def test_notes_headers_footers_kept_apart(self) -> None:
        roles = {b.role: b for b in self.doc.blocks if b.role != "body"}
        self.assertEqual(roles["footnote"].text, "הערת שוליים")
        self.assertEqual(roles["footnote"].note_id, "1")
        self.assertEqual(roles["endnote"].note_id, "2")
        self.assertEqual(roles["comment"].text, "הערת סוקר")
        self.assertEqual(roles["header"].text, "כותרת עליונה")
        self.assertEqual(roles["footer"].text, "עמוד")
        text = self.doc.text
        body_end = text.index("--- Footnotes ---")
        for note in ("הערת שוליים", "הערת סיום", "כותרת עליונה"):
            self.assertGreater(text.index(note), body_end)

    def test_text_view_order(self) -> None:
        text = self.doc.text
        expected = ["1. הגדרות", "1.1. המציע", "1.1.1. סעיף משנה", "2. תנאי סף", "2.1. ניסיון", "א. פריט ראשון", "נספח א'"]
        positions = [text.index(item) for item in expected]
        self.assertEqual(positions, sorted(positions))


class DocxRobustnessTest(unittest.TestCase):
    def test_broken_document_xml_is_reported(self) -> None:
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w") as archive:
            archive.writestr("word/document.xml", "<w:document")
        doc = heocr.extract(buffer.getvalue())
        self.assertEqual(doc.format, "docx")
        self.assertEqual(doc.unread[0].reason, "docx_unreadable")
        self.assertEqual(heocr.validate(doc.to_dict()), [])

    def test_entity_expansion_is_refused(self) -> None:
        bomb = (
            '<?xml version="1.0"?><!DOCTYPE x [<!ENTITY a "aaaaaaaaaa"><!ENTITY b "&a;&a;&a;&a;&a;&a;&a;&a;">]>'
            '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:body><w:p><w:r><w:t>&b;</w:t></w:r></w:p></w:body></w:document>'
        )
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w") as archive:
            archive.writestr("word/document.xml", bomb)
        doc = heocr.extract(buffer.getvalue())
        self.assertEqual(doc.unread[0].reason, "docx_unreadable")
        self.assertEqual(doc.blocks, [])

    def test_num_id_and_ilvl_inherit_separately(self) -> None:
        # Style "3" sets only ilvl 2 and is based on "2", which sets numId 9 and ilvl 1.
        d = Docx()
        d.styles = [
            style("1", "List 1", num_id=9, ilvl=0),
            style("2", "List 2", based_on="1", ilvl=1),
            style("3", "List 3", based_on="2", ilvl=2),
        ]
        d.abstracts = [abstract_num(0, [lvl(0), lvl(1), lvl(2)])]
        d.nums = [num(9, 0)]
        d.body = [
            para("א", style="1"),
            para("ב", style="1"),
            para("ג", style="2"),
            para("ד", style="2"),
            para("ה", style="3"),
            para("ו", style="3"),
            para("ז", style="3"),
        ]
        doc = heocr.extract(d.build())
        self.assertEqual([b.label for b in doc.blocks], ["1.", "2.", "2.1.", "2.2.", "2.2.1.", "2.2.2.", "2.2.3."])

    def test_hidden_numbered_paragraph_still_counts(self) -> None:
        d = Docx()
        d.abstracts = [abstract_num(0, [lvl(0), lvl(1)])]
        d.nums = [num(1, 0)]
        d.body = [
            para(run("1.", hidden=True), num_id=1, ilvl=0),
            para("ראשון", num_id=1, ilvl=1),
            para(run("2.", hidden=True), num_id=1, ilvl=0),
            para("שני", num_id=1, ilvl=1),
        ]
        doc = heocr.extract(d.build())
        self.assertEqual([(b.label, b.text) for b in doc.blocks], [("1.1.", "ראשון"), ("2.1.", "שני")])

    def test_numbered_section_break_paragraph_is_counted_and_flagged(self) -> None:
        d = Docx()
        d.abstracts = [abstract_num(0, [lvl(0)])]
        d.nums = [num(1, 0)]
        section_break = para(num_id=1, ilvl=0).replace("</w:pPr>", "<w:sectPr/></w:pPr>", 1)
        d.body = [para("א", num_id=1, ilvl=0), section_break, para("ב", num_id=1, ilvl=0)]
        doc = heocr.extract(d.build())
        self.assertEqual([b.label for b in doc.blocks], ["1.", "2.", "3."])
        self.assertIn("numbering_on_section_break_paragraph", doc.blocks[1].flags)

    def test_explicit_page_break_puts_the_next_paragraph_on_the_next_page(self) -> None:
        body = Docx(
            body=[para("First inspection"), '<w:p><w:r><w:br w:type="page"/></w:r></w:p>', para("Second inspection")]
        ).build()
        doc = heocr.extract(body)
        self.assertEqual([(b.text, b.page) for b in doc.blocks], [("First inspection", 0), ("Second inspection", 1)])
        self.assertEqual(doc.text, "First inspection\fSecond inspection\n")
        # The Word export keeps the break, and reading it back keeps the pages.
        back = heocr.extract(doc.to_docx())
        self.assertEqual([(b.text, b.page) for b in back.blocks if b.role == "body"],
                         [("First inspection", 0), ("Second inspection", 1)])

    def test_page_break_inside_a_paragraph_and_page_break_before(self) -> None:
        body = Docx(
            body=[
                '<w:p><w:r><w:t>Alpha</w:t><w:br w:type="page"/><w:t>Beta</w:t></w:r></w:p>',
                para("Gamma").replace("<w:pPr>", "<w:pPr><w:pageBreakBefore/>", 1),
            ]
        ).build()
        doc = heocr.extract(body)
        self.assertEqual([(b.text, b.page) for b in doc.blocks], [("Alpha", 0), ("Beta", 1), ("Gamma", 2)])
        self.assertEqual([page["index"] for page in doc.to_dict()["pages"]], [0, 1, 2])

    def test_page_break_at_start_of_second_paragraph_serializes(self) -> None:
        body = Docx(body=[para("ראשון"), para('<w:r><w:br w:type="page"/><w:t>שני</w:t></w:r>')]).build()
        doc = heocr.extract(body)
        record = json.loads(doc.to_json())
        self.assertEqual(heocr.validate(record), [])
        self.assertEqual(record["document"]["page_count"], 2)
        self.assertEqual([p["index"] for p in record["pages"]], [0, 1])
        for page in record["pages"]:
            self.assertEqual(page["route"], "office_xml")
            self.assertIn("explicit_page_breaks", page["flags"])
        self.assertEqual([(b["text"], b["page"]) for b in record["blocks"]], [("ראשון", 0), ("שני", 1)])

    def test_inline_break_before_title_matches_page_break_before(self) -> None:
        title = "פרק שני"
        inline = para('<w:r><w:br w:type="page"/><w:t>פרק שני</w:t></w:r>', outline=1)
        before = para(title, outline=1).replace("<w:pPr>", "<w:pPr><w:pageBreakBefore/>", 1)
        for paragraph in (inline, before):
            with self.subTest(paragraph=paragraph):
                doc = heocr.extract(Docx(body=[para("פתיחה"), paragraph]).build(), ocr=False)
                self.assertEqual([(b.page, b.kind, b.level, b.text) for b in doc.blocks],
                                 [(0, "text", None, "פתיחה"), (1, "heading", 2, title)])
                self.assertEqual(doc.text, "פתיחה\fפרק שני\n")
                self.assertIn("## פרק שני", doc.markdown)

    def test_leading_break_keeps_list_label_with_item_and_preserves_empty_item(self) -> None:
        br = '<w:r><w:br w:type="page"/></w:r>'
        source = Docx(
            abstracts=[abstract_num(0, [lvl(0)])],
            nums=[num(1, 0)],
            body=[para(br, "פריט", num_id=1), para(br, num_id=1), para("סוף", num_id=1)],
        ).build()
        doc = heocr.extract(source, ocr=False)
        self.assertEqual([(b.page, b.kind, b.label, b.text) for b in doc.blocks], [
            (1, "list_item", "1.", "פריט"), (1, "list_item", "2.", ""), (2, "list_item", "3.", "סוף"),
        ])

    def test_heading_after_leading_break_keeps_its_level_and_number_once(self) -> None:
        br = '<w:r><w:br w:type="page"/></w:r>'
        source = Docx(
            styles=[style("Section", "Section", outline=1, num_id=1)],
            abstracts=[abstract_num(0, [lvl(0)])],
            nums=[num(1, 0)],
            body=[para("פתיחה"), para(br, br, "אֲבַן־דרך – א", br, "המשך", style="Section"),
                  para("הכותרת הבאה", style="Section")],
        ).build()
        doc = heocr.extract(source, ocr=False)
        self.assertEqual([(b.page, b.kind, b.level, b.label, b.text) for b in doc.blocks], [
            (0, "text", None, None, "פתיחה"),
            (2, "heading", 2, "1.", "אֲבַן־דרך – א"),
            (3, "text", None, None, "המשך"),
            (3, "heading", 2, "2.", "הכותרת הבאה"),
        ])
        self.assertEqual([p["class"] for p in doc.to_dict()["pages"]], ["T1", "empty", "T1", "T1"])
        self.assertIn(r"## 1\. אֲבַן־דרך – א", doc.markdown)
        back = heocr.extract(doc.to_docx(), ocr=False)
        self.assertEqual([(b.text, b.level) for b in back.blocks if b.kind == "heading"],
                         [("1. אֲבַן־דרך – א", 2), ("2. הכותרת הבאה", 2)])

    def test_page_breaks_do_not_promote_whitespace_toc_or_numeric_outlines(self) -> None:
        br = '<w:r><w:br w:type="page"/></w:r>'
        source = Docx(
            styles=[style("TOC1", "toc 1", outline=0)],
            body=[para("\t", br, "כותרת", outline=0), para(br, "תוכן", style="TOC1"),
                  para(br, "123", outline=0)],
        ).build()
        doc = heocr.extract(source, ocr=False)
        self.assertEqual([(b.text, b.kind, b.page) for b in doc.blocks], [
            ("\t", "text", 0), ("כותרת", "heading", 1), ("תוכן", "text", 2), ("123", "text", 3),
        ])

    def test_heading_after_page_break_keeps_offsets_and_paragraph_metadata(self) -> None:
        br = '<w:r><w:br w:type="page"/></w:r>'
        note = '<w:r><w:footnoteReference w:id="1"/></w:r>'
        page = '<w:fldSimple w:instr="PAGE">' + run("2") + '</w:fldSimple>'
        source = Docx(body=[para(br, "פרק \u200f", page, note, br, "המשך", outline=2)], footnotes={1: "הערה"}).build()
        for repairs in (False, True):
            with self.subTest(repairs=repairs):
                doc = heocr.extract(source, ocr=False, docx_fields=True, repairs=repairs)
                title, continued, _ = doc.blocks
                text = "פרק 2" if repairs else "פרק \u200f2"
                self.assertEqual((title.kind, title.level, title.text, title.page), ("heading", 3, text, 1))
                self.assertEqual(title.note_refs, [{"kind": "footnote", "id": "1", "offset": len(text)}])
                self.assertEqual(title.fields, [{"kind": "PAGE", "value": "2"}])
                self.assertEqual(bool(title.repairs), repairs)
                self.assertIn("has_note_reference", title.flags)
                self.assertEqual(title.bidi_runs[-1]["end"], len(text))
                self.assertEqual((continued.kind, continued.level, continued.note_refs), ("text", None, None))
                self.assertEqual(heocr.validate(doc.to_dict()), [])

    def test_empty_explicit_pages_and_unpaged_stories(self) -> None:
        br = '<w:r><w:br w:type="page"/></w:r>'
        body = Docx(
            body=[para(br, "one", br, br), table([["two"]]), para(br)],
            headers=["header"],
            footnotes={1: "note"},
        ).build()
        record = heocr.extract(body).to_dict()
        self.assertEqual(record["document"]["page_count"], 5)
        self.assertEqual([p["class"] for p in record["pages"]], ["empty", "T1", "empty", "T1", "empty"])
        self.assertEqual([b.get("page") for b in record["blocks"]], [1, 3, None, None])

    def test_no_explicit_break_no_page(self) -> None:
        doc = heocr.extract(Docx(body=[para("First"), para("Second")]).build())
        self.assertEqual([b.page for b in doc.blocks], [None, None])
        record = doc.to_dict()
        self.assertEqual(record["pages"], [])
        self.assertNotIn("page_count", record["document"])

    def test_paragraph_ilvl_overrides_style_field_by_field(self) -> None:
        d = Docx()
        d.styles = [style("L", "List", num_id=9, ilvl=0)]
        d.abstracts = [abstract_num(0, [lvl(0), lvl(1)])]
        d.nums = [num(9, 0)]
        d.body = [para("א", style="L"), para("ב", style="L").replace("<w:pPr>", '<w:pPr><w:numPr><w:ilvl w:val="1"/></w:numPr>', 1)]
        doc = heocr.extract(d.build())
        self.assertEqual([b.label for b in doc.blocks], ["1.", "1.1."])

    def test_fixture_tables_have_a_grid_and_a_closing_paragraph(self) -> None:
        body = Docx(body=[table([["א", ("ב", {"span": 2})]])]).build()
        with zipfile.ZipFile(io.BytesIO(body)) as archive:
            xml = archive.read("word/document.xml").decode()
        self.assertEqual(xml.count("<w:gridCol "), 3)
        self.assertTrue(xml.rstrip().endswith("</w:tbl><w:p><w:pPr><w:bidi/></w:pPr></w:p><w:sectPr></w:sectPr></w:body></w:document>"))
        self.assertEqual(heocr.extract(body).blocks[0].kind, "table")

    def test_grey_written_as_a_shade_of_the_theme_white_is_kept(self) -> None:
        def coloured(text: str, attributes: str) -> str:
            return f'<w:r><w:rPr><w:color {attributes}/></w:rPr><w:t>{text}</w:t></w:r>'

        grey = coloured("מספר נוהל", 'w:val="A6A6A6" w:themeColor="background1" w:themeShade="A6"')
        cell = f"<w:tc>{para(grey)}</w:tc>"
        white = [
            coloured("לבן", 'w:val="FFFFFF" w:themeColor="background1"'),
            coloured("בהיר", 'w:val="FFFFFF" w:themeColor="light1" w:themeShade="FF"'),
        ]
        doc = heocr.extract(Docx(body=[para(grey), f"<w:tbl><w:tr>{cell}</w:tr></w:tbl>", *map(para, white)]).build())
        self.assertEqual([b.text for b in doc.blocks if b.kind == "text"], ["מספר נוהל"])
        self.assertEqual([c.text for b in doc.blocks if b.kind == "table" for row in b.cells for c in row], ["מספר נוהל"])
        self.assertEqual(doc.flags.count("white_paragraph_dropped"), 2)

    def test_white_text_on_a_shaded_paragraph_is_kept(self) -> None:
        shaded = para(WHITE).replace("<w:pPr>", '<w:pPr><w:shd w:val="clear" w:fill="1F3864"/>', 1)
        doc = heocr.extract(Docx(body=[shaded]).build())
        self.assertEqual(doc.text, "ריק\n")

    def test_rows_and_cells_inside_content_controls_and_custom_xml_are_read_in_place(self) -> None:
        def tc(text: str) -> str:
            return f"<w:tc>{para(text)}</w:tc>"

        rows = (
            f"<w:tr>{tc('כותרת א')}{tc('כותרת ב')}</w:tr>"
            f"<w:sdt><w:sdtPr/><w:sdtContent><w:tr>{tc('שורה א1')}{tc('שורה א2')}</w:tr></w:sdtContent></w:sdt>"
            f'<w:customXml w:element="x"><w:tr>{tc("שורה ב1")}{tc("שורה ב2")}</w:tr></w:customXml>'
            f'<w:tr>{tc("שורה ג1")}<w:customXml w:element="y">{tc("שורה ג2")}</w:customXml></w:tr>'
        )
        body = f'<w:tbl><w:tblPr><w:bidiVisual/></w:tblPr><w:tblGrid><w:gridCol/><w:gridCol/></w:tblGrid>{rows}</w:tbl>'
        doc = heocr.extract(Docx(body=[body]).build())
        self.assertEqual(
            [[c.text for c in row] for row in doc.blocks[0].cells],
            [["כותרת א", "כותרת ב"], ["שורה א1", "שורה א2"], ["שורה ב1", "שורה ב2"], ["שורה ג1", "שורה ג2"]],
        )

    @staticmethod
    def box(content: str, fill: str = "") -> str:
        sppr = f'<wps:spPr><a:solidFill><a:srgbClr val="{fill}"/></a:solidFill></wps:spPr>' if fill else ""
        return (
            "<w:r><w:drawing><wp:anchor><a:graphic><a:graphicData>"
            f"<wps:wsp>{sppr}<wps:txbx><w:txbxContent>{content}</w:txbxContent></wps:txbx></wps:wsp>"
            "</a:graphicData></a:graphic></wp:anchor></w:drawing></w:r>"
        )

    def test_text_box_or_image_in_a_paragraph_without_visible_text_is_read(self) -> None:
        hidden_mark = para(self.box(para("תיבה גלויה"))).replace("<w:pPr>", "<w:pPr><w:rPr><w:vanish/></w:rPr>", 1)
        hidden_run = para(run("הערה", hidden=True), self.box(para("תיבה שנייה")))
        hidden_image = para(run("הערה", hidden=True), IMAGE)
        doc = heocr.extract(Docx(body=[hidden_mark, hidden_run, hidden_image, para("אחרי")]).build(), ocr=False)
        self.assertEqual([(b.kind, b.text) for b in doc.blocks],
                         [("text", "תיבה גלויה"), ("text", "תיבה שנייה"), ("figure", ""), ("text", "אחרי")])
        self.assertNotIn("הערה", doc.text)
        # A text box in a hidden run is hidden with it.
        hidden_box = para("גלוי", self.box(para("תיבה סמויה")).replace("<w:r>", "<w:r><w:rPr><w:vanish/></w:rPr>", 1))
        doc = heocr.extract(Docx(body=[hidden_box]).build(), ocr=False)
        self.assertEqual(doc.text, "גלוי\n")

    def test_white_text_in_a_text_box_with_a_dark_fill_is_kept(self) -> None:
        filled = para("מבוא", self.box(para(WHITE), fill="1F3864"))
        unfilled = para("מבוא", self.box(para(WHITE)))
        self.assertEqual([b.text for b in heocr.extract(Docx(body=[filled]).build()).blocks], ["מבוא", "ריק"])
        self.assertEqual([b.text for b in heocr.extract(Docx(body=[unfilled]).build()).blocks], ["מבוא"])

    def test_nested_text_box_is_read_once(self) -> None:
        inner = self.box(para("תיבה פנימית"))
        doc = heocr.extract(Docx(body=[para(self.box(para("תיבה חיצונית", inner)))]).build())
        self.assertEqual([b.text for b in doc.blocks], ["תיבה חיצונית", "תיבה פנימית"])

    def test_minimal_document_without_styles_or_numbering(self) -> None:
        d = Docx(body=[para("שלום עולם")])
        doc = heocr.extract(d.build())
        self.assertEqual(doc.text, "שלום עולם\n")


class SpanLimitTest(unittest.TestCase):
    def test_a_huge_grid_span_is_capped(self) -> None:
        from heocr.contract import MAX_SPAN

        doc = heocr.extract(Docx(body=[table([[("רחב", {"span": 2000000000}), "א"], ["ב", "ג"]])]).build())
        cell = doc.blocks[0].cells[0][0]
        self.assertEqual(cell.colspan, MAX_SPAN)
        self.assertIn("span_capped", cell.flags)
        self.assertLess(len(doc.markdown), 20_000)


if __name__ == "__main__":
    unittest.main()
