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
    """A one-line reader: answers the rows by their ink, in the order of ``texts`` (keyed by top edge)."""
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
        self.assertEqual(heocr.validate(doc.to_dict()), [])

    def test_recovered_rows_are_read_top_to_bottom(self) -> None:
        doc, _ = read(scan_with(), ROW_ANSWERS)
        tops = [block.bbox[1] for block in doc.blocks if "layer_scan_row_recovered" in block.flags]
        self.assertEqual(tops, sorted(tops))

    def test_an_unconfirmed_short_word_is_not_reported_as_lost_text(self) -> None:
        # The line reader answers nothing for the three strokes: they were never evidence of text.
        with_word, _ = read(scan_with(), {QUESTION: "שאלה לדוגמה", BAR: "כותרת על פס"})
        without_word, _ = read(scan_with(short_word=False), {QUESTION: "שאלה לדוגמה", BAR: "כותרת על פס"})
        self.assertEqual([entry.reason for entry in with_word.unread], [entry.reason for entry in without_word.unread])
        self.assertFalse([block for block in with_word.blocks if block.text == "כן"])


if __name__ == "__main__":
    unittest.main()
