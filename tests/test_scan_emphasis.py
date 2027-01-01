"""Invented Hebrew labels. The strokes are rectangles, no fonts or OCR binaries needed."""

from io import BytesIO
import unittest
from unittest.mock import patch
from xml.etree import ElementTree as ET
from zipfile import ZipFile

from PIL import Image, ImageDraw

from heocr import extract
from heocr.cli import _parser
from heocr.contract import Block, Document, Line
from heocr.ocr.scan_emphasis import mark
from heocr.ocr.tesseract import OcrLine, OcrWord
from heocr.render import _emphasis


def _page(label, *, thickness=3, rule=None, confidence=90, rows=5, heavy_rest=False):
    image = Image.new("L", (600, 420), "white")
    draw = ImageDraw.Draw(image)
    doc = Document("0" * 64, 0, "png", "invented")
    sources = {}
    for i, text in enumerate([label] + ["היום נדבר יחד על הצעה חדשה"] * rows):
        y = 10 + i * 50
        words = []
        for j, token in enumerate(text.split()):
            x = 510 - j * 85
            width = thickness if i == 0 and (j < 2 or heavy_rest) else 3
            for dx in range(0, 60, 10):
                draw.rectangle((x + dx, y, x + dx + width - 1, y + 27), fill=0)
            if not i and not j and rule:
                draw.rectangle((x, y + rule, x + 59, y + rule + 1), fill=0)
            words.append(OcrWord(token, [x, y, x + 60, y + 28], confidence if not i else 90))
        line = Line(text, [words[-1].bbox[0], y, 570, y + 28])
        sources[id(line)] = OcrLine(text, line.bbox, words=words)
        doc.blocks.append(Block("text", text, source="ocr", page=0, lines=[line], ocr={"status": "unverified"}))
    return image, doc, sources


def _xml(doc):
    with ZipFile(BytesIO(doc.to_docx())) as package:
        return ET.fromstring(package.read("word/document.xml"))


def _marked(label="דנה שמש:", **options):
    image, doc, sources = _page(label, **options)
    mark(image, doc.blocks, sources)
    return doc


class ScanEmphasis(unittest.TestCase):
    def test_switch_is_opt_in(self):
        self.assertFalse(_parser().parse_args(["input.png"]).scan_emphasis)
        self.assertTrue(_parser().parse_args(["--scan-emphasis", "input.png"]).scan_emphasis)
        data = BytesIO()
        Image.new("L", (80, 80), 255).save(data, "PNG")
        plain = extract(data.getvalue(), ocr=False)
        opted = extract(data.getvalue(), ocr=False, scan_emphasis=True)
        self.assertFalse(plain._scan_emphasis)
        self.assertTrue(opted._scan_emphasis)
        self.assertEqual(plain.to_json(), opted.to_json())
        self.assertEqual(plain.to_docx(), opted.to_docx())

    def test_styled_prefix_keeps_body_party_text_and_bidi(self):
        image, doc, sources = _page("דנה שמש (קבוצה):", thickness=5)
        text, record, unstyled = doc.text, doc.to_json(), _xml(doc)
        mark(image, doc.blocks, sources)
        self.assertEqual((doc.text, doc.to_json()), (text, record))
        self.assertIn("**דנה** **שמש** (קבוצה):", doc.markdown)
        tree = _xml(doc)
        self.assertEqual("".join(tree.itertext()), "".join(unstyled.itertext()))
        bold = [r for r in tree.findall(".//{*}r") if r.find("{*}rPr/{*}bCs") is not None]
        self.assertEqual(["".join(r.itertext()) for r in bold], ["דנה", "שמש"])
        for r in bold:
            self.assertIsNotNone(r.find("{*}rPr/{*}rtl"))
            self.assertIsNotNone(r.find("{*}rPr/{*}b"))

    def test_only_detached_rule_under_a_label(self):
        doc = _marked("דנה שמש: ההצעה התקבלה", rule=31)
        self.assertIn("<u>דנה</u> שמש: ההצעה התקבלה", doc.markdown)
        self.assertEqual(len(_xml(doc).findall(".//{*}u")), 1)
        for rule in (None, 26, 39):
            self.assertFalse(_emphasis(_marked(rule=rule).blocks[0]))
        self.assertFalse(_emphasis(_marked("הצעה חדשה", rule=31).blocks[0]))

    def test_skip_weak_or_ambiguous_evidence(self):
        for options in (dict(thickness=3), dict(thickness=5, rows=2), dict(thickness=5, confidence=20),
                        dict(thickness=5, label="הצעה מספר 5:"), dict(thickness=5, label="דנה שמש: יש לי הצעה"),
                        dict(thickness=5, label="דנה שמש (קבוצה):", heavy_rest=True)):
            with self.subTest(options=options):
                self.assertFalse(_emphasis(_marked(**options).blocks[0]))

    def test_replaced_words_and_insertions_get_no_stale_mark(self):
        image, doc, sources = _page("דנה שמש:", thickness=5)
        block = doc.blocks[0]
        line = block.lines[0]
        sources[id(line)].words[0].inserted = True
        mark(image, doc.blocks, sources)
        self.assertFalse(_emphasis(block))
        sources[id(line)].words[0].inserted = False
        mark(image, doc.blocks, sources)
        self.assertTrue(_emphasis(block))
        block.text = "מלה אחרת:"
        self.assertFalse(_emphasis(block))
        line.text = block.text
        self.assertFalse(_emphasis(block))

    def test_repeated_label_after_join_and_note_offsets(self):
        doc = _marked(rule=31)
        block = doc.blocks[0]
        block.lines.insert(0, Line(block.text, [0, 0, 30, 10]))
        block.text += " " + block.text
        self.assertIn("דנה שמש: <u>דנה</u> שמש:", doc.markdown)
        block.note_refs = [{"id": "1", "kind": "footnote", "offset": 2}]
        self.assertFalse(_emphasis(block))
        self.assertIn("[^1]", doc.markdown)

    def test_paragraph_join_moves_the_mark_with_the_word(self):
        doc = _marked(rule=31)
        doc._join_paragraphs = True
        doc.blocks = doc.blocks[:2]
        with patch("heocr.paragraphs._relations", return_value=["join"]):
            self.assertIn("דנה שמש: היום", doc.text)
            self.assertIn("<u>דנה</u> שמש: היום", doc.markdown)
            self.assertEqual(len(_xml(doc).findall(".//{*}u")), 1)

    def test_latin_text_beside_a_label_keeps_its_direction(self):
        doc = _marked("דנה שמש: Campus 7", rule=31)
        latin = [r for r in _xml(doc).findall(".//{*}r") if "Campus" in "".join(r.itertext())]
        self.assertEqual(len(latin), 1)
        self.assertIsNone(latin[0].find("{*}rPr/{*}rtl"))
        self.assertIsNone(latin[0].find("{*}rPr/{*}u"))
