"""Editable page layout in Word. All content is invented."""

import unittest

from defusedxml import ElementTree

import heocr
from heocr.contract import Block, Cell, Document
from heocr.docx.writer import parts

W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"


def document(*blocks):
    return Document(sha256="0" * 64, size=1, format="pdf", format_evidence="test", blocks=list(blocks))


def xml(doc, name="document"):
    return ElementTree.fromstring(parts(doc)[f"word/{name}.xml"])


def read(doc):
    return heocr.extract(doc.to_docx(), ocr=False, convert=False)


class WordTables(unittest.TestCase):
    def test_rtl_widths_and_merged_rows(self):
        table = Block("table", direction="rtl", cells=[
            [Cell("שם", bbox=[150, 0, 200, 20]), Cell("כתובת", bbox=[0, 0, 150, 20])],
            [Cell("סיכום", colspan=2, bbox=[0, 20, 200, 40])],
        ])
        root = xml(document(table))
        widths = [int(c.get(W + "w")) for c in root.iter(W + "gridCol")]
        self.assertAlmostEqual(widths[1] / widths[0], 3, delta=.01)
        self.assertEqual([int(c.get(W + "w")) for c in root.iter(W + "tcW")], widths + [sum(widths)])
        self.assertIsNotNone(root.find(".//" + W + "bidiVisual"))
        self.assertEqual(next(root.iter(W + "gridSpan")).get(W + "val"), "2")

    def test_tiny_date_column_gets_room(self):
        doc = document(Block("table", cells=[[Cell("תיאור", bbox=[0, 0, 400, 30]),
                                              Cell("17.09.2031", bbox=[400, 0, 404, 30])]]))
        root = xml(doc)
        self.assertGreater(int(list(root.iter(W + "gridCol"))[1].get(W + "w")), 1300)
        self.assertEqual(len(list(root.iter(W + "noWrap"))), 1)
        self.assertEqual(read(doc).blocks[0].cells[0][1].text, "17.09.2031")

    def test_wide_table_has_its_own_section_and_type(self):
        doc = document(Block("text", "הקדמה", page=0),
                       Block("table", page=1, cells=[[Cell("12,345.67") for _ in range(18)]]),
                       Block("text", "המשך", page=2))
        root = xml(doc)
        self.assertEqual([s.get(W + "orient", "portrait") for s in root.iter(W + "pgSz")],
                         ["portrait", "landscape", "portrait"])
        self.assertFalse(list(root.iter(W + "pageBreakBefore")))
        for size in ("sz", "szCs"):
            self.assertEqual([s.get(W + "val") for s in root.iter(W + size)], ["14"] * 18)
        self.assertEqual([b.kind for b in read(doc).blocks], ["text", "table", "text"])

    def test_landscape_before_shrinking_and_no_empty_last_page(self):
        doc = document(Block("table", cells=[[Cell("231.50") for _ in range(12)]]))
        root = xml(doc)
        self.assertEqual([p.get(W + "orient") for p in root.iter(W + "pgSz")], ["landscape"])
        self.assertFalse(list(root.iter(W + "sz")))


class SpreadsheetWidths(unittest.TestCase):
    def test_word_in_a_narrow_column_and_merged_caption(self):
        table = Block("table", tool="heocr.xlsx", cells=[
            [Cell("הקדמה", bbox=[0, 0, 400, 20]), Cell("הַמִּסְפָּרִים החדשים", bbox=[400, 0, 402, 20])],
            [Cell("השתתפות", colspan=2)],
        ])
        root = xml(document(table))
        widths = [int(c.get(W + "w")) for c in root.iter(W + "gridCol")]
        self.assertGreater(widths[1], 1000)
        self.assertGreater(widths[0], widths[1])
        self.assertEqual(int(list(root.iter(W + "tcW"))[-1].get(W + "w")), sum(widths))
        table.tool = "other"
        self.assertLess(int(list(xml(document(table)).iter(W + "gridCol"))[1].get(W + "w")), 700)

    def test_words_alone_can_turn_the_page(self):
        row = [Cell("השתתפות") for _ in range(8)]
        root = xml(document(Block("table", tool="heocr.xlsx", cells=[row])))
        self.assertEqual(next(root.iter(W + "pgSz")).get(W + "orient"), "landscape")
        self.assertFalse(list(root.iter(W + "sz")))

    def test_unfit_sheet_warns_and_keeps_every_cell(self):
        row = [Cell("21.08.2031")] + [Cell("השתתפות") for _ in range(22)]
        doc = document(Block("table", tool="heocr.xlsx", cells=[row]))
        with self.assertWarnsRegex(UserWarning, "does not fit"):
            root = xml(doc)
        self.assertEqual(next(root.iter(W + "pgSz")).get(W + "orient"), "landscape")
        self.assertEqual(next(root.iter(W + "sz")).get(W + "val"), "14")
        self.assertGreater(int(next(root.iter(W + "gridCol")).get(W + "w")), 850)
        self.assertEqual([t.text for t in root.iter(W + "t")], [c.text for c in row])


class WordMargins(unittest.TestCase):
    def test_fields_keep_source_start_and_do_not_repeat_on_overflow(self):
        doc = document(*(b for i in range(3) for b in (
            Block("text", f"עמוד תוכן {i}", page=i),
            Block("text", f"כותרת {i}", role="header", page=i),
            Block("text", str(37 + i), role="footer", page=i))))
        root = xml(doc)
        self.assertEqual([n.get(W + "start") for n in root.iter(W + "pgNumType")], ["37", "38", "39"])
        self.assertEqual([n.get(W + "type") for n in root.iter(W + "footerReference")], ["first"] * 3)
        self.assertEqual(len(list(root.iter(W + "titlePg"))), 3)
        self.assertEqual(sum(s.count('w:instr=" PAGE "') for s in parts(doc).values()), 3)
        self.assertNotIn("כותרות", parts(doc)["word/document.xml"])
        back = read(doc)
        for role in ("header", "footer"):
            self.assertEqual([b.text for b in back.blocks if b.role == role],
                             [b.text for b in doc.blocks if b.role == role])

    def test_unverified_numbers_are_literal_and_missing_pages_do_not_inherit(self):
        for numbers in (["6"], ["07", "08"], ["5", "8"], ["2", "2"], ["1", None, "3"]):
            with self.subTest(numbers=numbers):
                doc = document(*(Block("text", "גוף", page=i) for i in range(len(numbers))))
                doc.blocks.extend(Block("text", n, role="footer", page=i) for i, n in enumerate(numbers) if n)
                self.assertNotIn("fldSimple", "".join(parts(doc).values()))
                self.assertEqual([b.text for b in read(doc).blocks if b.role == "footer"], [n for n in numbers if n])
                self.assertFalse(list(xml(doc).iter(W + "pageBreakBefore")))

    def test_unassigned_and_orphaned_headers_stay_at_end(self):
        doc = document(Block("text", "גוף", page=0), Block("text", "כללי", role="header"),
                       Block("text", "ללא עמוד", role="footer", page=9))
        self.assertFalse(list(xml(doc).iter(W + "headerReference")))
        self.assertIn("כללי", read(doc).text)
        self.assertIn("ללא עמוד", read(doc).text)

    def test_orphan_number_does_not_force_another_section(self):
        doc = document(Block("text", "גוף", page=0), Block("text", "שם", role="header", page=0),
                       Block("text", "72", role="footer"))
        self.assertEqual(len(list(xml(doc).iter(W + "sectPr"))), 1)
        self.assertFalse(list(xml(doc).iter(W + "pageBreakBefore")))
        self.assertIn("72", read(doc).text)

    def test_landscape_only_gets_its_own_footer(self):
        doc = document(Block("table", cells=[[Cell("דוגמה") for _ in range(14)]], page=0),
                       Block("text", "גוף", page=1), Block("text", "בודד", role="footer", page=0))
        first, second = xml(doc).iter(W + "sectPr")
        self.assertIsNotNone(first.find(W + "footerReference"))
        self.assertIsNone(second.find(W + "titlePg"))
        self.assertEqual(read(doc).text.count("בודד"), 1)


def call(key, at):
    return {"kind": "footnote", "id": key, "offset": at}


class WordNotes(unittest.TestCase):
    def test_offsets_survive_labels_tabs_and_multiline_cells(self):
        doc = document(Block("list_item", "אבג סוף", label="א.", note_refs=[call("7", 3)]),
                       Block("table", cells=[[Cell("א\nב\tג", note_refs=[call("8", 4)])]]),
                       Block("text", " הערה", role="footnote", note_id="7"),
                       Block("text", "המשך", role="footnote", note_id="7"),
                       Block("text", " ביאור", role="footnote", note_id="8"))
        views = doc.to_json(), doc.text, doc.markdown
        back = read(doc)
        self.assertEqual(back.blocks[0].note_refs, [call("7", 6)])
        self.assertEqual(back.blocks[1].cells[0][0].note_refs, [call("8", 4)])
        self.assertEqual([(b.note_id, b.text) for b in back.blocks if b.role == "footnote"],
                         [("7", " הערה"), ("7", "המשך"), ("8", " ביאור")])
        self.assertEqual(views, (doc.to_json(), doc.text, doc.markdown))
        self.assertNotIn("הערה", parts(doc)["word/document.xml"])
        self.assertEqual(doc.to_docx(), doc.to_docx())

    def test_pdf_label_and_custom_star_survive(self):
        doc = document(Block("text", "אבג* עוד", note_refs=[call("star", 3), call("pdf-1-37", 8)]),
                       Block("text", "* כוכב", role="footnote", note_id="star"),
                       Block("text", "טקסט", role="footnote", note_id="pdf-1-37"))
        root = xml(doc)
        self.assertEqual([t.text for t in root.iter(W + "t") if (t.text or "").strip().isdigit()], ["3", "7"])
        self.assertEqual("".join(t.text or "" for t in root.iter(W + "t")).count("*"), 1)
        notes = xml(doc, "footnotes")
        self.assertEqual(len(list(notes.iter(W + "footnoteRef"))), 2)
        self.assertEqual("".join(t.text or "" for t in notes.iter(W + "t")), " כוכבטקסט")
        self.assertEqual([n.get(W + "customMarkFollows") for n in xml(doc).iter(W + "footnoteReference")], ["1", "1"])
        self.assertIn("כוכב", read(doc).text)

    def test_star_before_anchor_and_table_only_note(self):
        doc = document(Block("text", "שם* פריט", note_refs=[call("star", 3), call("tab", 8)]),
                       Block("text", "  * כאן", role="footnote", note_id="star"),
                       Block("table", cells=[[Cell("תא")]], role="footnote", note_id="tab"))
        self.assertEqual("".join(t.text or "" for t in xml(doc).iter(W + "t")).count("*"), 1)
        self.assertEqual(len(list(xml(doc, "footnotes").iter(W + "footnoteRef"))), 2)
        self.assertEqual(len(list(xml(doc, "footnotes").iter(W + "tbl"))), 1)
        self.assertEqual(read(doc).text.count("תא"), 1)

    def test_never_pair_by_digits_or_ambiguous_id(self):
        for refs in (None, [call("2", 4)], [call("1", 4), call("1", 5)], [call("1", 99)],
                     [{"kind": "endnote", "id": "1", "offset": 4}]):
            with self.subTest(refs=refs):
                doc = document(Block("text", "סוף 1", note_refs=refs),
                               Block("text", "* נשאר", role="footnote", note_id="1"))
                self.assertNotIn("word/footnotes.xml", parts(doc))
                self.assertIn("* נשאר", read(doc).text)

    def test_only_the_explicit_endpoints_leave_the_appendix(self):
        doc = document(Block("text", "דבר", note_refs=[call("1", 3)]),
                       Block("text", "הסבר", role="footnote", note_id="1"),
                       Block("text", "* מנותק", role="footnote"),
                       Block("text", "סוף", role="endnote", note_id="1"))
        back = read(doc)
        self.assertEqual([b.text for b in back.blocks if b.role == "footnote"], ["הסבר"])
        self.assertEqual(back.text.count("* מנותק"), 1)
        self.assertEqual(back.text.count("סוף"), 1)
