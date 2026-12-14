"""A partial OCR layer over its scan: light text on a dark bar and a one-word answer are recovered.

Invented pages: an invisible layer holds only a header and a footer line, and the scan under it also shows
a coloured heading bar with white text, a question row and a short answer beside it. The line reader is
mocked, so every read is known; no page here comes from a real document.
"""

import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from PIL import Image, ImageDraw

import heocr
from heocr.ocr.tesseract import OcrLine, OcrResult, Tesseract
from heocr.pdf import regiontext
from tests.synth.pdf import PdfPage, lines_block, make_pdf

FAKE = [sys.executable, str(Path(__file__).parent / "synth" / "fake_tesseract.py")]
K = 150 / 72
LAYER = ["כותרת עליונה של העמוד", "תחתית העמוד ומספרו"]


def strokes(draw, x0, y0, x1, y1, fill, step=9, width=4):
    for x in range(x0, x1, step):
        draw.rectangle([x, y0, x + width, y1], fill=fill)


def scan_with(bar: bool = True, short_word: bool = True, question: bool = True) -> Image.Image:
    """A page scan: strokes under the two layer lines, then rows the layer lacks."""
    probe = heocr.extract(make_pdf([PdfPage(lines=lines_block(LAYER))]), ocr=False)
    scan = Image.new("L", (round(595 * K), round(842 * K)), 255)
    draw = ImageDraw.Draw(scan)
    for line in (l for block in probe.blocks for l in block.lines):
        x0, y0, x1, y1 = line.bbox
        strokes(draw, int(x0 * K) + 2, int(y0 * K) + 2, int(x1 * K) - 2, int(y1 * K) - 2, 0)
    if bar:  # a dark bar with light text inside it
        draw.rectangle([300, 400, 1100, 480], fill=70)
        strokes(draw, 520, 418, 1060, 462, 255)
    if question:  # a plain dark row
        strokes(draw, 200, 600, 1100, 640, 0)
    if short_word:  # three strokes with gaps: about as wide as tall
        strokes(draw, 960, 700, 996, 734, 0, step=12, width=4)
    return scan


def recognizer(texts, seen):
    """A one-line reader: answers the rows by their ink, in the order of ``texts`` (keyed by top edge).

    A row whose answer is None reads as no line at all, as when the reader rejects it."""
    original = Tesseract.recognize

    def recognize(engine, image, *, dpi, psm=None, **options):
        if psm != 7:
            return original(engine, image, dpi=dpi, psm=psm, **options)
        box = image.convert("L").point(lambda v: 255 if v < 150 else 0).getbbox()
        if box is None:
            return OcrResult([])
        # Layer checks read the layer's own lines; only rows from the added ink answer here.
        for key, text in texts.items():
            if key(box, image):
                if text is None:  # the reader finds no line here
                    return OcrResult([])
                seen.append(text)
                return OcrResult([OcrLine(text, list(box), [96])])
        return original(engine, image, dpi=dpi, psm=psm, **options)

    return recognize


def read(scan: Image.Image, answers: dict):
    seen: list[str] = []
    page = PdfPage(lines=lines_block(LAYER), invisible=True, rasters=[(0, 0, 595, 842, scan)])
    with mock.patch.dict(os.environ, {"FAKE_LINE": LAYER[0]}), mock.patch.object(Tesseract, "recognize", recognizer(answers, seen)):
        doc = heocr.extract(make_pdf([page]), tesseract=FAKE, ocr_model="heb")
    return doc, seen


# The line reads are told apart by their crop width (the page is read at 300 dpi): the layer's own short
# lines are narrower than any of these rows.
SHORT = lambda box, image: image.width < 200 and image.height < 200  # noqa: E731
BAR = lambda box, image: 900 < image.width < 1500  # noqa: E731
QUESTION = lambda box, image: image.width >= 1700  # noqa: E731
ROW_ANSWERS = {SHORT: "כן", BAR: "כותרת על פס", QUESTION: "שאלה לדוגמה"}


class LayerScanBarTests(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        tessdata = Path(tmp.name) / "tessdata"
        tessdata.mkdir()
        (tessdata / "heb.traineddata").write_bytes(b"fake heb model")
        patcher = mock.patch.dict(os.environ, {"FAKE_TESSDATA": str(tessdata), "FAKE_LOG": str(Path(tmp.name) / "calls.jsonl")})
        patcher.start()
        self.addCleanup(patcher.stop)
        os.environ.pop("TESSDATA_PREFIX", None)

    def test_light_text_on_a_dark_bar_is_a_band(self) -> None:
        bands = list(regiontext.light_text_bands(scan_with(question=False, short_word=False).convert("L")))
        self.assertEqual(len(bands), 1)
        text, bar = bands[0]
        self.assertTrue(bar[0] <= text[0] and bar[1] <= text[1] and text[2] <= bar[2] and text[3] <= bar[3])
        self.assertGreater(text[2] - text[0], 400)

    def test_a_bar_without_light_text_is_not_a_band(self) -> None:
        image = Image.new("L", (1240, 1754), 255)
        ImageDraw.Draw(image).rectangle([300, 400, 1100, 480], fill=70)
        self.assertEqual(list(regiontext.light_text_bands(image)), [])

    def test_a_mostly_light_box_is_not_a_bar(self) -> None:
        # A bar whose inside is nearly all light is a frame with a small mark, not a heading.
        image = Image.new("L", (1240, 1754), 255)
        draw = ImageDraw.Draw(image)
        draw.rectangle([300, 400, 1100, 480], fill=70)
        draw.rectangle([308, 408, 1092, 472], fill=255)
        strokes(draw, 400, 420, 900, 460, 0)
        self.assertEqual(list(regiontext.light_text_bands(image)), [])

    def test_a_short_word_is_a_band_and_speckle_is_not(self) -> None:
        image = Image.new("L", (1240, 1754), 255)
        draw = ImageDraw.Draw(image)
        strokes(draw, 960, 700, 996, 734, 0, step=12, width=4)
        draw.point([(200, 300), (203, 302), (700, 900)], fill=0)  # speckle
        self.assertEqual(list(regiontext.short_word_bands(image)), [[960, 700, 989, 735]])

    def test_a_solid_mark_is_not_a_short_word(self) -> None:
        image = Image.new("L", (1240, 1754), 255)
        ImageDraw.Draw(image).rectangle([960, 700, 984, 734], fill=0)
        self.assertEqual(list(regiontext.short_word_bands(image)), [])

    def test_the_bar_and_the_short_word_are_read_with_the_question(self) -> None:
        doc, seen = read(scan_with(), ROW_ANSWERS)
        recovered = [block for block in doc.blocks if "layer_scan_row_recovered" in block.flags]
        self.assertEqual(sorted(block.text for block in recovered), sorted(["כן", "כותרת על פס", "שאלה לדוגמה"]))
        self.assertEqual(sorted(seen), sorted(["כן", "כותרת על פס", "שאלה לדוגמה"]))
        self.assertNotIn("redaction_box", doc.pages[0].flags)  # a dark bar with text is no blacked-out field
        self.assertEqual(heocr.validate(doc.to_dict()), [])

    def test_recovered_rows_are_read_top_to_bottom(self) -> None:
        doc, _ = read(scan_with(), ROW_ANSWERS)
        tops = [block.bbox[1] for block in doc.blocks if "layer_scan_row_recovered" in block.flags]
        self.assertEqual(tops, sorted(tops))

    def test_an_unconfirmed_short_word_is_reported_as_an_unconfirmed_line(self) -> None:
        # The line reader rejects the three strokes: their text stays out, and their place is reported as a line.
        with_word, _ = read(scan_with(), {QUESTION: "שאלה לדוגמה", BAR: "כותרת על פס", SHORT: None})
        without_word, _ = read(scan_with(short_word=False), {QUESTION: "שאלה לדוגמה", BAR: "כותרת על פס"})
        added = [entry for entry in with_word.unread if entry.reason == "layer_scan_line_unconfirmed"]
        self.assertEqual([(entry.scope, entry.page) for entry in added], [("line", 0)])
        x0, y0, x1, y1 = added[0].bbox
        # The strokes are at (960, 700)-(996, 734) in a 150 dpi scan; the box is in the page's points.
        self.assertTrue(x0 <= 960 / K + 1 and y0 <= 700 / K + 1 and x1 >= 989 / K - 1 and y1 >= 734 / K - 1)
        self.assertLess(x1 - x0, 40)
        self.assertIn("short word", added[0].detail)
        # It is not counted as lost body ink: the other entries are those of the page without the word.
        self.assertEqual([entry.reason for entry in with_word.unread if entry not in added],
                         [entry.reason for entry in without_word.unread])
        self.assertEqual([block.text for block in with_word.blocks], [block.text for block in without_word.blocks])
        self.assertEqual(with_word.pages[0].coverage["status"], "partial")
        self.assertEqual(heocr.validate(with_word.to_dict()), [])

    def test_an_unconfirmed_bar_is_reported_as_an_unconfirmed_line(self) -> None:
        doc, _ = read(scan_with(), {QUESTION: "שאלה לדוגמה", SHORT: "כן", BAR: None})
        added = [entry for entry in doc.unread if entry.reason == "layer_scan_line_unconfirmed"]
        self.assertEqual(len(added), 1)
        self.assertIn("dark bar", added[0].detail)
        self.assertFalse([block for block in doc.blocks if block.text == "כותרת על פס"])
        # The page is short for its scan's ink, so the rest of the scan is read too (the fake page reading's
        # lines lie elsewhere): the bar stays reported.
        rest = [block for block in doc.blocks if "layer_scan_rest_read" in block.flags]
        self.assertTrue(rest)
        self.assertEqual(doc.pages[0].coverage["status"], "partial")

    def test_an_unconfirmed_bar_that_the_rest_reading_covers_is_not_reported(self) -> None:
        # The reading of the rest of the scan finds a line over the bar the line reader rejected: it was read.
        box = [v * 300 / 72 for v in (240, 196, 520, 226)]  # around the bar's light text, at the reader's 300 dpi
        with tempfile.TemporaryDirectory() as folder:
            tsv = Path(folder) / "page.tsv"
            tsv.write_text("\n".join([
                "level\tpage_num\tblock_num\tpar_num\tline_num\tword_num\tleft\ttop\twidth\theight\tconf\ttext",
                f"1\t1\t0\t0\t0\t0\t0\t0\t{round(595 * 300 / 72)}\t{round(842 * 300 / 72)}\t-1\t",
                f"5\t1\t1\t1\t1\t1\t{round(box[0])}\t{round(box[1])}\t{round(box[2] - box[0])}\t{round(box[3] - box[1])}\t92.0\tכותרת",
            ]) + "\n", encoding="utf-8")
            with mock.patch.dict(os.environ, {"FAKE_TSV": str(tsv)}):
                doc, _ = read(scan_with(), {QUESTION: "שאלה לדוגמה", SHORT: "כן", BAR: None})
        self.assertTrue([block for block in doc.blocks if "layer_scan_rest_read" in block.flags and block.text == "כותרת"])
        self.assertNotIn("layer_scan_line_unconfirmed", [entry.reason for entry in doc.unread])
        self.assertEqual(heocr.validate(doc.to_dict()), [])

    def test_confident_rows_add_no_unconfirmed_line(self) -> None:
        doc, _ = read(scan_with(), ROW_ANSWERS)
        self.assertNotIn("layer_scan_line_unconfirmed", [entry.reason for entry in doc.unread])
        without_extras, _ = read(scan_with(bar=False, short_word=False), {QUESTION: "שאלה לדוגמה"})
        self.assertNotIn("layer_scan_line_unconfirmed", [entry.reason for entry in without_extras.unread])

if __name__ == "__main__":
    unittest.main()
