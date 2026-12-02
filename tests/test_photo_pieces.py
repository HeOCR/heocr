"""A photographed page read piece by piece (heocr.ocr.pieces): made-up probability maps, drawn pages and a scripted reader; no
detector file, no Tesseract, invented text only."""

import math
import tempfile
import unittest
from io import BytesIO
from pathlib import Path
from unittest import mock

import numpy as np
from PIL import Image, ImageDraw

import heocr
from heocr import models
from heocr.ocr import pieces
from heocr.ocr.pieces import Piece
from heocr.ocr.regions import is_photo
from heocr.ocr.tesseract import OcrLine, OcrResult, OcrWord
from heocr.pdf import reader


def shadow(image: Image.Image) -> Image.Image:
    """The page as a camera sees it: lighter on one side."""
    return Image.composite(image, Image.new("L", image.size, 60), Image.linear_gradient("L").resize(image.size).point(lambda v: 130 + v // 2))


class FindTest(unittest.TestCase):
    def test_level_and_tilted_bars_come_back_with_their_place_and_angle(self):
        found = np.zeros((400, 600), np.float32)
        found[50:58, 100:400] = 0.9
        rows, columns = np.mgrid[:400, :600]
        tilt = math.radians(4)
        found[(np.abs((rows - 200) * math.cos(tilt) - (columns - 300) * math.sin(tilt)) <= 4) & (np.abs(columns - 300) < 150)] = 0.9
        found[300:340, 20:22] = 0.9  # thinner than any text
        found[350:358, 100:200] = 0.4  # text by its pixels, not by their average
        level, tilted = sorted(pieces.pieces_in(found, (2.0, 2.0)), key=lambda p: p.centre[1])
        self.assertAlmostEqual(level.centre[0], 499, delta=3)
        self.assertAlmostEqual(level.centre[1], 107, delta=3)
        self.assertAlmostEqual(level.angle, 0, delta=0.005)
        self.assertGreater(level.height, 24)  # grown from the 16 pixels of the bar
        self.assertLess(level.height, 44)
        self.assertAlmostEqual(tilted.angle, tilt, delta=0.01)

    def test_an_empty_map_has_no_pieces(self):
        self.assertEqual(pieces.pieces_in(np.zeros((64, 64), np.float32)), [])

    def test_text_on_its_side_is_not_upright(self):
        self.assertTrue(pieces.upright([Piece((0, 0), 300, 20, 0.0)]))
        self.assertFalse(pieces.upright([Piece((0, 0), 20, 300, 0.0), Piece((50, 0), 20, 300, 0.0), Piece((90, 0), 100, 20, 0.0)]))


class CutTest(unittest.TestCase):
    def test_a_bent_line_is_cut_out_straight_and_alone(self):
        page = Image.new("L", (900, 300), 255)
        draw = ImageDraw.Draw(page)
        found = np.zeros((300, 900), np.float32)
        for x in range(100, 800):
            middle = 150 + 25 * ((x - 450) / 350) ** 2
            for shift in (0, 40):  # a second line 40 pixels below, which a straight rectangle over the first would take in
                draw.line((x, middle + shift - 8, x, middle + shift + 8), fill=0)
            found[int(middle) - 4:int(middle) + 5, x] = 0.9
        (piece,) = pieces.pieces_in(found)
        self.assertLess(piece.height, 36)
        image, back = pieces.cut(page, piece)
        dark = np.asarray(image) < 128
        inked = dark[:, 40:-40]
        self.assertGreater(inked[image.height // 2].mean(), 0.99)  # the line runs along the middle
        self.assertLess(inked[[0, -1]].mean(), 0.05)  # its neighbour is not in the picture
        x, y = back(image.width / 2, image.height / 2)
        self.assertAlmostEqual(x, 450, delta=4)
        self.assertAlmostEqual(y, 150, delta=3)

    def test_outside_the_page_is_paper(self):
        image, _ = pieces.cut(Image.new("L", (100, 100), 10), Piece((5, 5), 60, 20, 0.0), paper=200)
        self.assertEqual(image.getpixel((0, 0)), 200)


def boxes(*rows):
    return [[x0, y, x1, y + 20, name] for y, row in rows for x0, x1, name in row]


class OrderTest(unittest.TestCase):
    def names(self, found, rtl=True):
        return ["".join(str(item) + " " for row in block for item in row).strip() for block in pieces.in_order(found, rtl)]

    def test_columns_of_running_text_are_read_one_after_the_other(self):
        two = boxes(*[(40 * k, [(520, 980, f"r{k}"), (0, 460, f"l{k}")]) for k in range(6)])
        self.assertEqual(" ".join(self.names(two)), "r0 r1 r2 r3 r4 r5 l0 l1 l2 l3 l4 l5")
        self.assertEqual(" ".join(self.names(two, rtl=False)), "l0 l1 l2 l3 l4 l5 r0 r1 r2 r3 r4 r5")

    def columns(self, count, rows=8, width=400, gap=60, lean=0.0):
        """Columns of running text, named from the right: a0 a1 ... b0 b1 ...; ``lean`` moves each row sideways."""
        out = []
        for row in range(rows):
            y = 40 * row
            line = [(x + lean * y, x + lean * y + width - (90 if row == rows - 1 else 0), f"{'abcdef'[count - 1 - k]}{row}")
                    for k in range(count) for x in [k * (width + gap)]]
            out.append((y, line))
        return boxes(*out), " ".join(f"{'abcdef'[k]}{row}" for k in range(count) for row in range(rows))

    def test_three_and_four_columns_are_told_apart(self):
        for count in (2, 3, 4):
            with self.subTest(columns=count):
                found, want = self.columns(count)
                self.assertEqual(" ".join(self.names(found)), want)

    def test_an_open_book_gives_its_right_page_first(self):
        right, _ = self.columns(2)
        left = [[b[0] - 1100, b[1], b[2] - 1100, b[3], b[4].upper()] for b in right]
        heads = boxes((-80, [(300, 500, "head"), (-800, -600, "HEAD")]))
        read = " ".join(self.names(heads + right + left)).split()
        body = [name for name in read if name.lower() != "head"]
        self.assertEqual(body, [f"{c}{k}" for c in "abAB" for k in range(8)])

    def test_columns_that_lean_are_told_apart(self):
        found, want = self.columns(2, rows=20, gap=40, lean=0.12)
        pieces_ = [Piece(((b[0] + b[2]) / 2, (b[1] + b[3]) / 2), b[2] - b[0], 20, 0.0) for b in found]
        lean = pieces.Level(pieces_).lean
        self.assertAlmostEqual(lean, -0.12, delta=0.02)
        self.assertNotEqual(" ".join(self.names(found)), want)
        self.assertEqual(" ".join(item for block in pieces.in_order(found, True, lean) for row in block for item in row), want)

    def test_a_wide_table_is_never_taken_for_columns(self):
        for count, width in ((4, 120), (6, 120), (4, 155)):  # lines are 20 high: no column of text is this narrow
            with self.subTest(columns=count, width=width):
                found, _ = self.columns(count, rows=15, width=width, gap=80)
                want = " ".join(f"{'abcdef'[k]}{row}" for row in range(15) for k in range(count))
                for lean in (0.0, 0.1, -0.1):
                    self.assertEqual(" ".join(item for block in pieces.in_order(found, True, lean) for row in block for item in row), want)

    def test_a_stray_mark_beside_a_column_changes_nothing(self):
        two = boxes((-300, [(-900, -880, "x")]), *[(40 * k, [(520, 980, f"r{k}"), (0, 460, f"l{k}")]) for k in range(6)])
        self.assertEqual(" ".join(self.names(two)), "r0 r1 r2 r3 r4 r5 x l0 l1 l2 l3 l4 l5")

    def test_a_table_is_read_row_by_row(self):
        table = boxes(*[(40 * k, [(800, 980, f"a{k}"), (550, 730, f"b{k}"), (300, 480, f"c{k}"), (0, 180, f"d{k}")]) for k in range(6)])
        self.assertEqual(" ".join(self.names(table)), " ".join(f"{c}{k}" for k in range(6) for c in "abcd"))

    def test_rows_are_found_on_a_page_seen_from_the_side(self):
        # The rows' tilt grows down the page, by more than a row's height from side to side.
        tilted = [Piece((x, y + (0.03 + 0.0001 * y) * x), 180, 20, math.atan(0.03 + 0.0001 * y)) for y in range(0, 600, 40) for x in (100, 500, 900)]
        level = pieces.Level(tilted).boxes
        for row in range(0, len(level), 3):
            middles = [(b[1] + b[3]) / 2 for b in level[row:row + 3]]
            self.assertLess(max(middles) - min(middles), 8)


class PhotoTest(unittest.TestCase):
    def test_a_photo_is_known_by_its_light(self):
        page = Image.new("L", (800, 1100), 250)
        draw = ImageDraw.Draw(page)
        for y in range(100, 1000, 40):
            draw.rectangle((80, y, 720, y + 14), fill=20)
        self.assertFalse(is_photo(page))
        self.assertTrue(is_photo(shadow(page)))


WORDS = ["שורה", "ראשונה", "כאן"]


class Reader:
    """Stands in for Tesseract: reads every cut as its next text."""

    lang, psm, version, route, failures, models = "heb", 3, "tesseract made up", None, 0, {"heb": "0"}
    photo_gray_otsu = False
    hebrew_page = None

    def __init__(self, texts, confidence=95.0, page=None):
        self.texts, self.confidence, self.page = list(texts), confidence, page or OcrResult([])
        self.batches = self.pages = 0

    def recognize_batch(self, images, dpi, *, psm):
        self.batches += 1
        return [self.result(self.texts.pop(0), image.size) for image in images]

    def result(self, text, size):
        words = text.split()
        if not words:
            return OcrResult([])
        step = size[0] / len(words)
        read = [OcrWord(w, [size[0] - step * (k + 1), 0, size[0] - step * k, size[1]], self.confidence) for k, w in enumerate(words)]
        return OcrResult([OcrLine(text, [0, 0, *size], [self.confidence] * len(words), ("1", "1"), read)])

    def recognize(self, image, *args, **kwargs):
        self.pages += 1
        return self.page(image) if callable(self.page) else self.page


class ReaderTest(unittest.TestCase):
    def extract(self, found, engine, *, image=None, kind="PNG", **options):
        image = image or shadow(Image.new("L", (1200, 1600), 250))
        body = BytesIO()
        image.save(body, kind, **({"dpi": (200, 200)} if kind == "PNG" else {}))
        self.detector = mock.Mock()
        self.detector.find.side_effect = found if callable(found) else lambda image: found
        with mock.patch.object(reader, "engine_for", return_value=engine), mock.patch.object(reader, "number_engine_for", return_value=None), \
                mock.patch.object(pieces, "detector_for", return_value=self.detector if found is not None else None):
            doc = heocr.extract(body.getvalue(), check_numbers=False, **options)
        self.assertEqual(heocr.validate(doc.to_dict()), [])
        return doc

    LINES = [Piece((600, 100 + 60 * k), 900, 30, 0.0) for k in range(3)]

    def test_the_pieces_become_the_page(self):
        engine = Reader(["ראשונה אחת", "שנייה שתיים", "שלישית שלוש"])
        doc = self.extract(self.LINES, engine)
        self.assertIn("ocr_photo_pieces", doc.pages[0].flags)
        self.assertEqual(doc.pages[0].signals["ocr_pieces"], 3)
        self.assertEqual([line.text for block in doc.blocks for line in block.lines], ["ראשונה אחת", "שנייה שתיים", "שלישית שלוש"])
        self.assertEqual((engine.batches, engine.pages), (1, 0))
        scale = doc.pages[0].width / 1200
        for got, want in zip(doc.blocks[0].lines[0].bbox, (150, 85, 1050, 115)):
            self.assertAlmostEqual(got, want * scale, delta=0.5)

    def test_cells_come_out_as_a_table_in_rows(self):
        cells = [Piece((x, 200 + 60 * row), 160, 30, 0.02) for row in range(5) for x in (1000, 600, 200)]
        cells = [Piece((p.centre[0], p.centre[1] + 0.02 * p.centre[0]), p.width, p.height, 0.02) for p in cells]
        engine = Reader([f"{name}{row}" for row in range(5) for name in ("שם", "עיר", "סכום")])
        doc = self.extract(cells, engine)
        (table,) = [block for block in doc.blocks if block.kind == "table"]
        self.assertEqual([[cell.text for cell in row] for row in table.cells], [[f"שם{k}", f"עיר{k}", f"סכום{k}"] for k in range(5)])
        self.assertIn("ocr_photo_pieces", table.flags)

    def test_a_scan_a_switched_off_option_and_a_missing_detector_leave_the_page_as_it_was(self):
        clean = Image.new("L", (1200, 1600), 255)
        ImageDraw.Draw(clean).rectangle((200, 200, 900, 230), fill=0)
        for image, found, options in ((clean, self.LINES, {}), (None, self.LINES, {"ocr_photo_pieces": False}), (None, None, {}),
                                      (None, self.LINES, {"ocr_drop_leaders": True})):
            with self.subTest(options=options, found=bool(found)):
                engine = Reader([])
                doc = self.extract(found, engine, image=image, **options)
                self.assertNotIn("ocr_photo_pieces", doc.pages[0].flags)
                self.assertEqual(engine.batches, 0)
        self.assertEqual(self.extract(self.LINES, Reader([]), ocr_photo_pieces=False).options["ocr"]["photo_pieces"], False)

    def test_a_jpeg_without_a_resolution_is_a_photo_even_when_its_paper_is_clean(self):
        clean = Image.new("L", (1200, 1600), 255)
        ImageDraw.Draw(clean).rectangle((200, 200, 900, 230), fill=0)
        doc = self.extract(self.LINES, Reader(["אחת", "שתיים", "שלוש"]), image=clean, kind="JPEG")
        self.assertIn("ocr_photo_pieces", doc.pages[0].flags)

    def test_a_doubtful_reading_gives_way_only_to_a_fuller_one(self):
        words = " ".join(["מילה"] * 5)

        def page(count):
            lines = [OcrLine(words, [150, 85 + 60 * k, 1050, 115 + 60 * k], [90.0] * 5, ("1", "1"),
                             [OcrWord("מילה", [150 + 180 * j, 85 + 60 * k, 320 + 180 * j, 115 + 60 * k], 90.0) for j in range(5)]) for k in range(count)]
            return OcrResult(lines)

        full = self.extract(self.LINES, Reader([words] * 3, confidence=78.0, page=page(6)))
        self.assertNotIn("ocr_photo_pieces", full.pages[0].flags)
        self.assertEqual(len(full.pages), 1)
        thin = self.extract(self.LINES, Reader([words] * 3, confidence=78.0, page=page(2)))
        self.assertIn("ocr_photo_pieces", thin.pages[0].flags)
        self.assertEqual(sum(len(block.lines) for block in thin.blocks), 3)

    def test_noise_is_not_kept(self):
        engine = Reader(["א ב", "ג ד", "ה ו"], confidence=30.0)
        self.assertNotIn("ocr_photo_pieces", self.extract(self.LINES, engine).pages[0].flags)

    def test_a_page_on_its_head_is_turned_first_and_its_boxes_come_back(self):
        upright = Image.new("L", (1200, 1600), 250)
        ImageDraw.Draw(upright).rectangle((100, 100, 300, 160), fill=0)  # dark near the top left when the page stands
        upside = shadow(upright).transpose(Image.Transpose.ROTATE_180)

        def stands(image):
            return np.asarray(image.convert("L"))[110:150, 120:280].mean() < 100

        good = [OcrLine("מילה " * 12, [150, 85, 1050, 115], [95.0] * 12, ("1", "1"), [OcrWord("מילה", [150, 85, 1050, 115], 95.0)] * 12)]
        engine = Reader([], page=lambda image: OcrResult(good if stands(image) else []))
        texts = iter([["א", "ב", "ג"], ["ראשונה אחת", "שנייה שתיים", "שלישית שלוש"]])

        def find(image):
            engine.texts, engine.confidence = next(texts), 95.0 if stands(image) else 20.0
            return self.LINES

        doc = self.extract(find, engine, image=upside)
        self.assertLessEqual({"ocr_photo_pieces", "ocr_page_turned"}, set(doc.pages[0].flags))
        self.assertEqual(doc.pages[0].signals["ocr_page_turn_degrees"], 180)
        self.assertEqual(doc.blocks[0].lines[0].text, "ראשונה אחת")
        scale = doc.pages[0].width / 1200
        for got, want in zip(doc.blocks[0].lines[0].bbox, (150, 1485, 1050, 1515)):
            self.assertAlmostEqual(got, want * scale, delta=0.5)


class DetectorFileTest(unittest.TestCase):
    def test_without_the_file_the_document_says_so_once(self):
        doc = mock.Mock(_ocr_engines={}, components={}, flags=[])
        with tempfile.TemporaryDirectory() as folder, mock.patch.dict("os.environ", {"HEOCR_MODELS": folder}):
            self.assertIsNone(pieces.detector_for(doc))
            self.assertIsNone(pieces.detector_for(doc))
        self.assertEqual(doc.flags, ["photo_detector_unavailable"])

    def test_another_file_is_refused(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "model.onnx"
            path.write_bytes(b"not the detector")
            with self.assertRaises(pieces.Unavailable):
                pieces.Detector(path, models.PHOTO_DETECTOR.sha256)

    def test_the_download_keeps_the_detector_under_its_own_suffix(self):
        data = b"made up detector"
        import hashlib
        from dataclasses import replace

        model = replace(models.PHOTO_DETECTOR, sha256=hashlib.sha256(data).hexdigest(), size=len(data))
        with tempfile.TemporaryDirectory() as folder, mock.patch.dict("os.environ", {"HEOCR_MODELS": folder}), \
                mock.patch.object(models, "PHOTO_DETECTOR", model), \
                mock.patch("heocr.models.urllib.request.urlopen", return_value=BytesIO(data)):
            path = models.download(model.name)
            self.assertEqual((path.name, path.read_bytes()), ("ppocrv5_mobile_det.onnx", data))


if __name__ == "__main__":
    unittest.main()
