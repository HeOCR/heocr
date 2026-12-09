"""Handwritten one-line images at default settings (0.4.8.4), on invented input and a stand-in reader."""
from io import BytesIO
from unittest import TestCase
from unittest.mock import patch

from PIL import Image

from heocr import extract
from heocr.cli import _parser as build_parser
from heocr.contract import Block, Document, Line, Page, Unread
from heocr.ocr import handwriting_lines


class StandIn:
    def __init__(self, text, confidence=0.9):
        self.text, self.confidence, self.calls = text, confidence, 0

    def read(self, image):
        self.calls += 1
        return self.text, self.confidence


def document(settings=True):
    doc = Document(sha256="0" * 64, size=1, format="png", format_evidence="test")
    doc._ocr_settings = {"model": "heocr_modern_measured"}
    doc._handwriting_lines = settings
    doc.options["ocr"] = {}
    return doc


def printed(doc, text, *, line_crop, score=None):
    page = Page(0, 300.0, 40.0, "scan", "ocr", {"ocr_line_crop": True} if line_crop else {}, {"status": "ocr"}, [])
    doc.pages.append(page)
    if text:
        doc.blocks.append(Block(kind="text", source="ocr", tool="tesseract", page=0, text=text, lines=[Line(text, [0, 0, 300, 40])]))
    else:
        doc.unread.append(Unread(scope="page", reason="ocr_found_no_text", page=0, detail="invented"))
        page.flags.append("ocr_found_no_text")
    if score is not None:
        doc.options["ocr"]["model_route"] = {"domain": "modern-documents", "scores": {"modern-documents": score}}
    return page


def line(width=600, height=60):
    return Image.new("L", (width, height), 250)


class LineReading:
    def __init__(self, text, confidence):
        self.text, self.confidence = text, confidence


class ReconsiderTest(TestCase):
    def run_with(self, doc, reader, image=None, print_line=None):
        printed_line = (print_line, "onnxruntime stand-in") if print_line else None
        with patch.object(handwriting_lines, "_reader", return_value=reader), \
                patch.object(handwriting_lines, "_print_line", return_value=printed_line) as consulted:
            handwriting_lines.reconsider(doc, 0, image or line(), 1.0, 0, 0, 0)
        return consulted

    def test_a_surer_print_line_reading_wins_over_the_handwriting_reading(self):
        # 0.4.9: a printed line the page reader could not read (e.g. pointed print) goes to the print line reader
        doc = document()
        page = printed(doc, "", line_crop=False)
        self.run_with(doc, StandIn("שלום רב לכם", 0.6), print_line=LineReading("ספר טוב מאוד לכם", 0.95))
        self.assertEqual([block.text for block in doc.blocks], ["ספר טוב מאוד לכם"])
        self.assertEqual(doc.blocks[0].tool, "onnxruntime stand-in")
        self.assertIn("print_line_reader", doc.blocks[0].flags)
        self.assertIn("print_line_reader", page.flags)
        self.assertNotIn("handwriting_reader", page.flags)
        self.assertEqual(doc.unread, [])
        self.assertTrue(page.signals["print_line"]["chosen"])
        self.assertFalse(page.signals["handwriting_lines"]["chosen"])

    def test_a_less_sure_print_line_reading_keeps_the_handwriting_reading(self):
        doc = document()
        page = printed(doc, "", line_crop=False)
        self.run_with(doc, StandIn("שלום רב לכם", 0.9), print_line=LineReading("ספר טוב מאוד לכם", 0.5))
        self.assertEqual(doc.blocks[0].tool, handwriting_lines.TOOL)
        self.assertFalse(page.signals["print_line"]["chosen"])
        self.assertTrue(page.signals["handwriting_lines"]["chosen"])

    def test_the_print_line_reader_is_asked_only_when_the_handwriting_reading_would_win(self):
        doc = document()
        printed(doc, "ספר טוב מאוד היום", line_crop=True, score=0.2)
        consulted = self.run_with(doc, StandIn("שלום", 0.9), print_line=LineReading("ספר טוב מאוד לכם", 0.99))
        self.assertEqual(consulted.call_count, 0)
        self.assertEqual(doc.blocks[0].text, "ספר טוב מאוד היום")

    def test_empty_line_image_takes_the_handwriting_reading(self):
        doc = document()
        page = printed(doc, "", line_crop=False)
        self.run_with(doc, StandIn("שלום רב לכם"))
        self.assertEqual([block.text for block in doc.blocks], ["שלום רב לכם"])
        self.assertEqual(doc.blocks[0].tool, handwriting_lines.TOOL)
        self.assertIn("handwriting_reader", doc.blocks[0].flags)
        self.assertEqual(doc.unread, [])
        self.assertNotIn("ocr_found_no_text", page.flags)
        self.assertEqual(page.signals["handwriting_lines"]["reason"], "line_image_no_text")
        self.assertTrue(page.signals["handwriting_lines"]["chosen"])

    def test_empty_square_image_is_not_read_as_a_line(self):
        doc = document()
        printed(doc, "", line_crop=False)
        reader = StandIn("שלום רב")
        self.run_with(doc, reader, line(200, 200))
        self.assertEqual(reader.calls, 0)
        self.assertEqual(doc.unread[0].reason, "ocr_found_no_text")

    def test_well_read_print_line_is_not_read_again(self):
        doc = document()
        printed(doc, "ספר טוב מאוד", line_crop=True, score=0.91)
        reader = StandIn("שלום רב לכם היום")
        self.run_with(doc, reader)
        self.assertEqual(reader.calls, 0)
        self.assertEqual(doc.blocks[0].text, "ספר טוב מאוד")

    def test_weak_print_line_keeps_the_richer_reading(self):
        for written, chosen in (("שלום רב לכם", True), ("שלום רב", True), ("שלו רב", False), ("שלום", False), ("...", False)):
            with self.subTest(written=written):
                doc = document()
                printed(doc, "שלו רב", line_crop=True, score=0.3)
                self.run_with(doc, StandIn(written))
                self.assertEqual(doc.blocks[0].text, written if chosen else "שלו רב")
                self.assertEqual(doc.pages[0].signals["handwriting_lines"]["reason"], "line_crop_weak")

    def test_page_read_with_text_is_kept(self):
        doc = document()
        printed(doc, "ספר", line_crop=False)
        reader = StandIn("שלום רב לכם")
        self.run_with(doc, reader)
        self.assertEqual(reader.calls, 0)

    def test_unavailable_reader_keeps_the_print_reading(self):
        doc = document()
        printed(doc, "", line_crop=False)
        with patch("heocr.models.locate", side_effect=OSError("missing")):
            handwriting_lines.reconsider(doc, 0, line(), 1.0, 0, 0, 0)
        self.assertIn("handwriting_reader_unavailable", doc.flags)
        self.assertEqual(doc.unread[0].reason, "ocr_found_no_text")


def png(image):
    out = BytesIO()
    image.save(out, "PNG")
    return out.getvalue()


class SettingsTest(TestCase):
    def settings(self, **kwargs):
        seen = {}

        def read_image(body, doc):
            seen.update(on=doc._handwriting_lines, settings=dict(doc._ocr_settings or {}), options=dict(doc.options.get("ocr", {})))

        with patch("heocr.images.read_image", side_effect=read_image):
            extract(png(line()), **kwargs)
        return seen

    def test_on_by_default_and_off_on_request(self):
        on = self.settings()
        self.assertTrue(on["on"])
        self.assertNotIn("handwriting_lines", on["settings"])  # the ordinary reading's settings stay as in 0.4.8.3
        off = self.settings(handwriting_lines=False)
        self.assertFalse(off["on"])
        self.assertIs(off["options"].get("handwriting_lines"), False)

    def test_a_named_model_leaves_it_off(self):
        self.assertFalse(self.settings(ocr_model="old-print")["on"])

    def test_command_line_opt_out(self):
        self.assertTrue(build_parser().parse_args(["x.png"]).handwriting_lines)
        self.assertFalse(build_parser().parse_args(["x.png", "--no-handwriting-lines"]).handwriting_lines)
