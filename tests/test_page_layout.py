"""The optional page layout model: what it says about tables without ruling lines, and the order around them. All text is invented."""

import contextlib
import copy
import io
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np
from PIL import Image

import heocr
from heocr import models
from heocr.cli import main
from heocr.ocr import ordernet, pagelayout
from heocr.ocr.pagelayout import TABLE, PageLayout, Region
from heocr.ocr.tesseract import OcrLine, OcrResult, OcrWord
from heocr.pdf import reader
from tests.synth.letterhead import scan

TEXT, CHART = 22, 3


def line(text, x1, y, width=60, space=10):
    """A line of words that starts at the right edge ``x1``."""
    words = []
    for word in text.split():
        words.append(OcrWord(word, [x1 - width, y, x1, y + 20], 95.0))
        x1 -= width + space
    return OcrLine(text, [words[-1].bbox[0], y, words[0].bbox[2], y + 20], [95.0] * len(words), ("1", "1"), words)


def notices(rows=6):
    """Two columns of short lines, read one row over both columns after the other."""
    return [line(f"{side} מספר {number}", x1, 100 + 40 * k) for k, number in enumerate("אבגדהוזחט"[:rows])
            for side, x1 in (("ימין", 1100), ("שמאל", 500))]


def sides(kind=TEXT):
    return [Region(kind, 0.9, (700, 50, 1150, 900)), Region(kind, 0.9, (100, 50, 550, 900))]


class DecodingTest(unittest.TestCase):
    def matrices(self, order):
        rank = np.argsort(order)
        return (np.where(rank[None] == rank[:, None] + 1, 5.0, -5.0), np.where(rank[:, None] < rank[None], 5.0, -5.0))

    def test_the_order_follows_both_tables(self):
        follows, before = self.matrices([2, 0, 3, 1])
        self.assertEqual(pagelayout._ranks(follows, before), [2, 0, 3, 1])

    def test_groups_without_a_link_stand_by_what_comes_before(self):
        _, before = self.matrices([2, 0, 3, 1])
        self.assertEqual(pagelayout._ranks(np.full((4, 4), -5.0), before), [2, 0, 3, 1])

    def test_the_weakest_edge_of_a_ring_goes(self):
        self.assertEqual(sorted(pagelayout._without_cycles({(0, 1): 3.0, (1, 2): 2.0, (2, 0): 1.0})), [(0, 1), (1, 2)])
        self.assertEqual(sorted(pagelayout._without_cycles({(0, 1): 1.0, (1, 0): 2.0, (2, 1): 9.0})), [(1, 0), (2, 1)])


class Session:
    """Stands in for the model: three boxes, whose places in the tables of order are not their places in the list."""

    def run(self, _, given):
        self.pixels = given["image"]
        asked = [4, 0, 2]
        corners = [(500, 0, 800, 100), (0, 0, 300, 100), (0, 200, 800, 300)]  # as the model sees the page: in the mirror
        found = np.array([[TEXT, 0.9 - 0.1 * k, a, b, c, b, c, d, a, d] for k, (a, b, c, d) in enumerate(corners)], np.float32)
        found = np.concatenate([found, [[TEXT, 0.85, 505, 0, 800, 0, 800, 100, 505, 100], [TABLE, 0.4, 0, 700, 90, 700, 90, 800, 0, 800]]])
        before, follows = np.full((5, 5), -5.0), np.full((5, 5), -5.0)
        for a, b in ((0, 4), (4, 2)):  # the second box, the first, the third
            follows[a, b] = before[a, b] = 5.0
        before[0, 2] = 5.0
        return found, np.array([5]), np.array([*asked, 1, 3])[None], before[None], follows[None]


class RegionsTest(unittest.TestCase):
    def model(self):
        model = PageLayout("none", "x", "y")
        model._session = Session()
        return model

    def test_boxes_are_turned_back_and_keep_their_own_place_in_the_order(self):
        model, page = self.model(), Image.new("L", (1600, 2400), 255)
        page.paste(0, (0, 0, 800, 2400))  # ink on the left half
        regions = model.regions(page)
        self.assertEqual([tuple(map(round, r.box)) for r in regions], [(1000, 0, 1600, 300), (0, 0, 600, 300), (0, 600, 1600, 900)])
        self.assertLess(model._session.pixels[0, :, :, 500:].max(), 0.1)  # and the model sees it on the right

    def test_doubtful_regions_and_doubles_are_left_out(self):
        self.assertEqual({r.kind for r in self.model().regions(Image.new("RGB", (800, 800)))}, {TEXT})

    def test_a_page_read_from_the_left_is_not_turned(self):
        regions = self.model().regions(Image.new("L", (800, 800)), rtl=False)
        self.assertEqual(regions[0].box, (0, 0, 300, 100))


class RefusedTest(unittest.TestCase):
    def test_a_table_goes_only_where_the_model_sees_running_text(self):
        table = SimpleNamespace(lines=notices())
        self.assertTrue(pagelayout.refused(table, sides()))
        self.assertFalse(pagelayout.refused(table, sides(TABLE)))  # two tables beside each other in one
        self.assertFalse(pagelayout.refused(table, []))  # the model saw nothing there: no reason to drop it
        self.assertFalse(pagelayout.refused(table, sides(CHART)))
        self.assertFalse(pagelayout.refused(table, sides() + sides(TABLE)))
        half = [Region(TEXT, 0.9, (700, 50, 1150, 900))]
        self.assertTrue(pagelayout.refused(table, half))
        table.lines += [line("עוד שורה", 500, 600)]
        self.assertFalse(pagelayout.refused(table, half))


class OrderTest(unittest.TestCase):
    def texts(self, lines, regions):
        return [found.text for found in pagelayout.in_order(lines, regions)]

    def test_one_region_after_the_other(self):
        lines = notices(4)
        self.assertEqual(self.texts(lines, sides()), [x.text for x in lines[::2]] + [x.text for x in lines[1::2]])
        self.assertEqual(self.texts(lines, sides()[::-1]), [x.text for x in lines[1::2]] + [x.text for x in lines[::2]])

    def test_a_line_over_both_columns_is_cut(self):
        lines = [OcrLine(f"{a.text} {b.text}", [b.bbox[0], a.bbox[1], a.bbox[2], a.bbox[3]], [95.0] * 6, ("1", "1"), a.words + b.words)
                 for a, b in zip(notices(4)[::2], notices(4)[1::2])]
        self.assertEqual(self.texts(lines, sides()), [x.text for x in notices(4)[::2]] + [x.text for x in notices(4)[1::2]])

    def test_a_word_that_leans_out_of_its_region_does_not_cut_a_line(self):
        lines = notices(4)
        regions = [Region(TEXT, 0.9, (975, 50, 1150, 900)), Region(TEXT, 0.9, (100, 50, 960, 900))]
        self.assertEqual(self.texts(lines, regions)[:4], [x.text for x in lines[::2]])

    def test_text_outside_every_region_goes_to_the_nearest_and_nothing_is_lost(self):
        lines = notices(4) + [line("הערה בתחתית", 480, 950)]
        texts = self.texts(lines, sides())
        self.assertEqual(texts[-1], "הערה בתחתית")
        self.assertEqual(sorted(texts), sorted(x.text for x in lines))

    def test_no_regions_no_order(self):
        self.assertIsNone(pagelayout.in_order(notices(), []))
        self.assertIsNone(pagelayout.in_order(notices()[:2], sides()))


class ReadingTest(unittest.TestCase):
    """A scan of two columns that heocr takes for a table."""

    def read(self, regions, **options):
        lines = notices()
        engine = mock.Mock(version="fixture-ocr", lang="heb", route=None)
        engine.recognize.side_effect = lambda *a, **kw: OcrResult(copy.deepcopy(lines))
        layout = None if regions is None else SimpleNamespace(name="layout", sha256="0" * 64, regions=mock.Mock(return_value=regions))
        with (mock.patch.object(reader, "engine_for", return_value=engine),
              mock.patch.object(ordernet, "available", return_value=False),
              mock.patch.object(pagelayout, "PageLayout", return_value=layout),
              mock.patch.object(models, "locate", side_effect=lambda model: Path("x") if layout and model is models.PAGE_LAYOUT
                                else (_ for _ in ()).throw(models.ModelError("not here")))):
            doc = heocr.extract(scan(lines), check_numbers=False, ocr_try_turns=False, ocr_photo_pieces=False,
                                ocr_line_reader=False, **options)
        self.assertEqual(heocr.validate(doc.to_dict()), [])
        self.asked = bool(layout) and layout.regions.called
        return doc

    def test_the_table_goes_and_the_columns_are_read_one_by_one(self):
        doc = self.read(sides())
        self.assertNotIn("table", [block.kind for block in doc.blocks])
        self.assertIn("ocr_columns_no_table", doc.pages[0].flags)
        self.assertIn("reading_order_page_layout", doc.pages[0].flags)
        self.assertEqual("\n".join(block.text for block in doc.blocks if block.text).split("\n"),
                         [x.text for x in notices()[::2]] + [x.text for x in notices()[1::2]])
        self.assertEqual(doc.components["page_layout:layout"], "sha256:" + "0" * 64)

    def test_a_table_the_model_sees_too_stays_as_it_is(self):
        plain, seen = self.read(None), self.read(sides(TABLE))
        self.assertTrue(self.asked)
        self.assertIn("table", [block.kind for block in plain.blocks])
        content = [[(block.kind, block.text, block.bbox, [[c.text for c in row] for row in block.cells or ()], block.flags)
                    for block in doc.blocks] for doc in (seen, plain)]
        self.assertEqual(*content)
        self.assertEqual(seen.pages[0].flags, plain.pages[0].flags)

    def test_it_can_be_left_out(self):
        doc = self.read(sides(), page_layout=False)
        self.assertFalse(self.asked)
        self.assertIn("table", [block.kind for block in doc.blocks])


class ModelTest(unittest.TestCase):
    def test_the_model_is_a_download_of_its_own(self):
        model = models.PAGE_LAYOUT
        self.assertFalse(model.bundled)
        self.assertNotIn(model.name, models.other_files())  # so --download-model auto leaves it out
        self.assertEqual(models.files_for(model.name), (model.name,))
        body = b"layout"
        small = models.ReleasedModel(model.name, __import__("hashlib").sha256(body).hexdigest(), len(body), model.url, None,
                                     model.licence, suffix=model.suffix)
        with (tempfile.TemporaryDirectory() as folder, mock.patch.dict("os.environ", {"HEOCR_MODELS": folder}),
              mock.patch.object(models, "PAGE_LAYOUT", small), mock.patch("urllib.request.urlopen", return_value=io.BytesIO(body)),
              contextlib.redirect_stderr(io.StringIO())):
            self.assertEqual(main(["--download-model", model.name]), 0)
            self.assertEqual(models.locate(small).read_bytes(), body)

    def test_a_required_model_that_is_missing_stops_the_reading(self):
        page = io.BytesIO()
        Image.new("L", (200, 200), 255).save(page, "PNG")
        with tempfile.TemporaryDirectory() as folder, mock.patch.dict("os.environ", {"HEOCR_MODELS": folder}):
            with self.assertRaisesRegex(ValueError, "page layout model .* pp_doclayout_v4"):
                heocr.extract(page.getvalue(), page_layout=True)
            (Path(folder) / "pp_doclayout_v4.onnx").write_bytes(b"another file")
            with self.assertRaisesRegex(ValueError, "not the released file"):
                heocr.extract(page.getvalue(), page_layout=True)

    def test_the_command_line_can_require_it_or_leave_it_out(self):
        with tempfile.TemporaryDirectory() as folder:
            page = Path(folder) / "page.png"
            Image.new("L", (200, 200), 255).save(page)
            for given, wanted in (([], None), (["--page-layout"], True), (["--no-page-layout"], False)):
                with (self.subTest(given), mock.patch("heocr.cli.extract", side_effect=ValueError("stop")) as extract,
                      contextlib.redirect_stderr(io.StringIO()), contextlib.redirect_stdout(io.StringIO()),
                      contextlib.suppress(ValueError, SystemExit)):
                    main([str(page), *given])
                self.assertIs(extract.call_args.kwargs["page_layout"], wanted)


if __name__ == "__main__":
    unittest.main()
