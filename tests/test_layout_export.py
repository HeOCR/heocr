"""Offline hOCR 1.2 profile checks and ALTO 4.4 layout invariants."""

import contextlib
import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from xml.etree import ElementTree as ET

from heocr import extract
from heocr.cli import main
from heocr.contract import Block, Cell, Document
from tests.synth.layout_export import columns, raster
from tests.synth.pdf import PdfPage, lines_block, make_pdf

A = "{http://www.loc.gov/standards/alto/ns-v4#}"
H = "{http://www.w3.org/1999/xhtml}"


def bbox(node):
    return tuple(map(int, node.attrib["title"].split(";")[0].split()[1:]))


def alto_box(node):
    x, y, w, h = (int(node.attrib[k]) for k in ("HPOS", "VPOS", "WIDTH", "HEIGHT"))
    return x, y, x + w, y + h


class LayoutExportTest(unittest.TestCase):
    def test_hocr_profile(self):
        doc = columns()
        html = ET.fromstring(doc.to_hocr())
        self.assertEqual(html.tag, H + "html")
        self.assertEqual(html.get("dir"), "rtl")
        head = html.find(H + "head")
        for name in ("ocr-system", "ocr-capabilities", "ocr-number-of-pages"):
            self.assertEqual(len(head.findall(f"{H}meta[@name='{name}']")), 1)
        caps = head.find(f"{H}meta[@name='ocr-capabilities']").get("content").split()
        body = html.find(H + "body")
        self.assertEqual({e.get("class") for e in body.iter() if e != body} | {"ocrp_dir", "ocrp_lang"}, set(caps))
        self.assertEqual(len(body), 3)
        self.assertEqual(len(body[1]), 0)
        for i, page in enumerate(body):
            self.assertEqual(page.get("title"), f"bbox 0 0 600 400; ppageno {i}")
        children = {
            None: "ocr_page",
            "ocr_page": "ocr_carea",
            "ocr_carea": "ocr_par",
            "ocr_par": "ocr_line",
            "ocr_line": "ocrx_word",
        }
        ids = set()
        for parent in body.iter():
            for node in parent:
                self.assertEqual(node.get("class"), children[parent.get("class")])
                self.assertNotIn(node.attrib["id"], ids)
                ids.add(node.attrib["id"])
                self.assertRegex(node.get("title"), r"^bbox( \d+){4}(; ppageno \d+)?$")
                if parent is not body:
                    x, y, r, b = bbox(parent)
                    lft, top, right, bottom = bbox(node)
                    self.assertTrue(x <= lft < right <= r and y <= top < bottom <= b)
        lines = body.findall(".//*[@class='ocr_line']")
        self.assertEqual(
            ["".join(line.itertext()) for line in lines],
            ['שָׁלוֹם <עולם> & "שלום"', "מספר ABC 123 כאן", "טור שני", "שורה", "נוספת", "A B"],
        )
        xs = [bbox(word)[0] for word in lines[1]]
        self.assertTrue(xs[0] > xs[2] > xs[1] > xs[3])
        self.assertEqual(lines[-1].get("dir"), "ltr")
        self.assertLess(bbox(lines[-1][0])[0], bbox(lines[-1][1])[0])

    def test_alto_matches_hocr_and_preserves_block_order(self):
        doc = columns()
        xml = ET.fromstring(doc.to_alto())
        self.assertEqual(xml.tag, A + "alto")
        self.assertEqual(xml.findtext(f"{A}Description/{A}MeasurementUnit"), "pixel")
        pages = xml.findall(f"{A}Layout/{A}Page")
        self.assertEqual([p.get("PHYSICAL_IMG_NR") for p in pages], ["1", "2", "3"])
        self.assertEqual(len(pages[1]), 0)
        blocks = xml.findall(".//" + A + "TextBlock")
        self.assertEqual(
            [ref.get("REF") for ref in xml.findall(".//" + A + "ElementRef")], [b.get("ID") for b in blocks]
        )
        self.assertGreater(alto_box(blocks[0])[0], alto_box(blocks[1])[0])
        ids = [n.get("ID") for n in xml.iter() if "ID" in n.attrib]
        self.assertEqual(len(ids), len(set(ids)))
        html = ET.fromstring(doc.to_hocr())
        for tag, cls in (("TextLine", "ocr_line"), ("String", "ocrx_word")):
            nodes = xml.findall(".//" + A + tag)
            peers = html.findall(f".//*[@class='{cls}']")
            self.assertEqual(list(map(alto_box, nodes)), list(map(bbox, peers)))
            if tag == "String":
                self.assertEqual([n.get("CONTENT") for n in nodes], [n.text for n in peers])
            else:
                for line, peer in zip(nodes, peers, strict=True):
                    self.assertEqual(line.get("BASEDIRECTION"), peer.get("dir"))
                    self.assertEqual([n.tag for n in line], [A + "String", A + "SP"] * (len(peer) - 1) + [A + "String"])

    def test_ink_boxes_and_source_identity(self):
        doc, data = raster()
        xml = ET.fromstring(doc.to_alto(data))
        words = xml.findall(".//" + A + "String")
        self.assertEqual(list(map(alto_box, words)), [(66, 10, 141, 46), (11, 9, 33, 48)])
        with self.assertRaisesRegex(ValueError, "match"):
            doc.to_hocr(data + b"changed")

    def test_empty_and_row_fallback(self):
        doc = columns()
        doc.blocks = []
        self.assertIsNone(ET.fromstring(doc.to_alto()).find(A + "ReadingOrder"))
        doc.blocks.append(Block("table", page=0, cells=[[Cell("א"), Cell("ב")], [Cell("ג")]], bbox=[0, 0, 100, 100]))
        lines = ET.fromstring(doc.to_alto()).findall(".//" + A + "TextLine")
        self.assertEqual(list(map(alto_box, lines)), [(0, 0, 200, 100), (0, 100, 200, 200)])

    def test_list_labels_are_kept(self):
        lines = ["פתיחה קצרה של המסמך", "1. סעיף ראשון ברשימה", "2. סעיף שני ברשימה", "3. סעיף שלישי ברשימה"]
        doc = extract(make_pdf([PdfPage(lines_block(lines))]), ocr=False)
        self.assertEqual([b.label for b in doc.blocks], [None, "1.", "2.", "3."])
        hocr = [" ".join("".join(line.itertext()).split()) for line in ET.fromstring(doc.to_hocr()).iter(H + "span")
                if line.get("class") == "ocr_line"]
        alto = [" ".join(word.get("CONTENT") for word in line.iter(A + "String"))
                for line in ET.fromstring(doc.to_alto()).iter(A + "TextLine")]
        self.assertEqual(hocr, lines)
        self.assertEqual(alto, lines)

    def test_a_label_joins_the_first_line_only(self):
        doc = columns()
        doc.blocks = [
            Block("list_item", "אחת\nשתיים", page=0, bbox=[0, 0, 100, 40], label="(א)", flags=["label_suffix_nothing"]),
            Block("list_item", "מבוא 3", page=0, bbox=[0, 50, 100, 70], label="1"),
            Block("list_item", "", page=0, bbox=[0, 80, 100, 100], label="2."),
        ]
        lines = ET.fromstring(doc.to_alto()).findall(".//" + A + "TextLine")
        self.assertEqual([[w.get("CONTENT") for w in line.iter(A + "String")] for line in lines],
                         [["(א)אחת"], ["שתיים"], ["1", "מבוא", "3"], ["2."]])

    def test_no_silent_loss(self):
        with self.assertRaisesRegex(ValueError, "pages"):
            Document("0" * 64, 0, "docx", "").to_hocr()
        doc = columns()
        doc.blocks.append(Block("text", "טקסט", page=0))
        with self.assertRaisesRegex(ValueError, "box"):
            doc.to_alto()
        doc.blocks.pop()
        doc.blocks[0].lines[0].text = "מילה\x00"
        with self.assertRaisesRegex(ValueError, "XML"):
            doc.to_hocr()

    def test_sideways_pdf_uses_the_text_layers_frame(self):
        pdf = make_pdf([PdfPage(lines=lines_block(["שלום עולם היום נצא אל הגן", "דף נוסף לבדיקה"]), rotate=90)])
        doc = extract(pdf, ocr=False)
        page = ET.fromstring(doc.to_alto(pdf)).find(".//" + A + "Page")
        self.assertLess(int(page.get("WIDTH")), int(page.get("HEIGHT")))
        words = page.findall(".//" + A + "String")
        self.assertEqual([word.get("CONTENT") for word in words[:2]], ["שלום", "עולם"])
        self.assertGreater(alto_box(words[0])[0], alto_box(words[1])[0])

    def test_stdin_mixed_language(self):
        pdf = make_pdf([PdfPage(lines=lines_block(["שלום עולם"]))])
        with (
            io.TextIOWrapper(io.BytesIO(pdf)) as stream,
            patch("sys.stdin", stream),
            contextlib.redirect_stderr(io.StringIO()),
            contextlib.redirect_stdout(io.StringIO()) as stdout,
        ):
            self.assertEqual(main(["-", "-f", "hocr", "--ocr-lang", "heb+eng"]), 0)
        html = ET.fromstring(stdout.getvalue())
        self.assertEqual(html.find(".//*[@name='ocr-langs']").get("content"), "he en")
        self.assertEqual(html.find(".//*[@name='ocr-scripts']").get("content"), "Hebr Latn")
        self.assertEqual([w.text for w in html.findall(".//*[@class='ocrx_word']")], ["שלום", "עולם"])

    def test_cli_reports_unpositioned_input(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stderr(io.StringIO()) as stderr:
            source = Path(tmp) / "page.html"
            source.write_text("<html><body><p>טקסט</p></body></html>", encoding="utf-8")
            out = Path(tmp) / "page.hocr"
            self.assertEqual(main([str(source), "-o", str(out)]), 1)
            self.assertIn("coordinates", stderr.getvalue())
            self.assertFalse(out.exists())

    def test_cli_pdf_stdout_suffix_and_batch(self):
        pdf = make_pdf([PdfPage(lines=lines_block([text])) for text in ("שלום עולם", "בוקר טוב")])
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stderr(io.StringIO()):
            root = Path(tmp)
            one, two = root / "one.pdf", root / "two.pdf"
            for path in (one, two):
                path.write_bytes(pdf)
            with contextlib.redirect_stdout(io.StringIO()) as stdout:
                self.assertEqual(main([str(one), "--no-ocr", "--format", "hocr"]), 0)
            self.assertNotIn(str(root), stdout.getvalue())
            lines = ET.fromstring(stdout.getvalue()).findall(".//*[@class='ocr_line']")
            self.assertEqual(["".join(line.itertext()) for line in lines], ["שלום עולם", "בוקר טוב"])
            batch = root / "out"
            self.assertEqual(main([str(one), str(two), "--no-ocr", "--format", "alto", "-o", str(batch)]), 0)
            for name in ("one.alto.xml", "two.alto.xml"):
                self.assertEqual(len(ET.parse(batch / name).findall(".//" + A + "Page")), 2)
            for suffix, tag in ((".hocr", H + "html"), (".alto.xml", A + "alto")):
                out = root / ("page" + suffix)
                self.assertEqual(main([str(one), "--no-ocr", "-o", str(out)]), 0)
                self.assertEqual(ET.parse(out).getroot().tag, tag)
