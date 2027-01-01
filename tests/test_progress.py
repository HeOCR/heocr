"""``heocr.extract(..., progress=show)``: where a reading is, for a program that shows it."""

import json
import os
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from PIL import Image

import heocr
from heocr import handwriting_page
from heocr import progress as told
from heocr.contract import Block, Line
from heocr.ocr import crnn, hardphoto
from heocr.ocr.line_models import read_page_lines as route_page_lines
from heocr.ocr.pieces import Piece
from heocr.pdf import reader
from tests.synth.pdf import PdfPage, lines_block, make_pdf
from tests.test_crnn_cells import RUNTIME, FakeSession, reader_with
from tests.test_hard_photo import Scripted
from tests.test_handwriting_page_turn import InkReader, TurnSegmenter, sideways_page
from tests.test_images import FAKE, encoded, page_image


class Heard(list):
    """Keeps what it is told, and the thread it was told on."""

    def __call__(self, now):
        self.append(now)
        self.thread = threading.get_ident()

    def stages(self, page=0):
        return [now.stage for now in self if now.page == page]


def steps_in_order(test, heard):
    """What a program that shows it can count on."""
    for before, now in zip(heard, heard[1:]):
        test.assertGreaterEqual((now.page, now.step), (before.page, before.step))
        if (now.page, now.step) == (before.page, before.step):
            test.assertEqual((now.stage, now.lines), (before.stage, before.lines))
            test.assertGreater(now.line, before.line)
    for now in heard:
        if now.lines is None:
            test.assertEqual(now.line, 0)
        else:
            test.assertLessEqual(now.line, now.lines)


class ExtractTest(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        (Path(tmp.name) / "heb.traineddata").write_bytes(b"fake heb model")
        patcher = mock.patch.dict(os.environ, {"FAKE_TESSDATA": tmp.name})
        patcher.start()
        self.addCleanup(patcher.stop)
        os.environ.pop("TESSDATA_PREFIX", None)
        self.scan = encoded(page_image(), "PNG", dpi=(150, 150))

    def test_a_scan_tells_its_stages_on_the_callers_thread(self) -> None:
        heard = Heard()
        heocr.extract(self.scan, tesseract=FAKE, progress=heard)
        self.assertEqual(heard[0], heocr.Progress("open"))
        self.assertEqual(heard[1], heocr.Progress("layout", 0, 1, step=1))
        self.assertIn("ocr", heard.stages())
        self.assertEqual(heard[-1].stage, "finish")
        self.assertEqual(heard.thread, threading.get_ident())
        self.assertLessEqual(set(heard.stages()), set(told.STAGES))
        steps_in_order(self, heard)

    def test_every_page_is_told_with_the_number_of_pages(self) -> None:
        for name, body in (
            ("frames", encoded(page_image(), "TIFF", save_all=True, append_images=[page_image(), page_image()], dpi=(150, 150))),
            ("pdf", make_pdf([PdfPage(lines_block(["שלום עולם"])) for _ in range(3)])),
        ):
            with self.subTest(name):
                heard = Heard()
                heocr.extract(body, tesseract=FAKE, progress=heard)
                self.assertEqual([(now.page, now.pages) for now in heard if now.stage == "layout"], [(0, 3), (1, 3), (2, 3)])
                steps_in_order(self, heard)

    def test_only_the_pages_that_are_read_are_counted(self) -> None:
        heard = Heard()
        heocr.extract(make_pdf([PdfPage(lines_block(["שלום"])) for _ in range(3)]), max_pages=2, progress=heard)
        self.assertEqual({now.pages for now in heard if now.stage == "layout"}, {2})

    def test_the_record_is_the_same_with_and_without_it(self) -> None:
        def record(**options):
            return json.dumps(heocr.extract(self.scan, tesseract=FAKE, **options).to_dict(), ensure_ascii=False, sort_keys=True)

        self.assertEqual(record(), record(progress=Heard()))

    def test_false_stops_the_reading_and_nothing_else_does(self) -> None:
        for answer in (None, 0, "", True):
            with self.subTest(answer):
                heocr.extract(self.scan, tesseract=FAKE, progress=lambda now: answer)
        for stage in ("open", "layout", "ocr", "finish"):
            with self.subTest(stage):
                heard = Heard()

                def show(now):
                    heard(now)
                    return now.stage != stage

                with self.assertRaises(heocr.Cancelled):
                    heocr.extract(self.scan, tesseract=FAKE, progress=show)
                self.assertEqual(heard[-1].stage, stage)  # it is not called again
        self.assertFalse(issubclass(heocr.Cancelled, Exception))

    def test_other_turns_of_a_page_are_a_step_of_their_own(self) -> None:
        """A badly read page is tried at other turns after its lines: it must not stay at "line 3 of 3" meanwhile."""
        heard, at_the_turns = Heard(), []
        read = reader._ocr_page_kept

        def read_and_count(doc, *args, **options):
            read(doc, *args, **options)
            told.lines(doc, 3)(3)

        with mock.patch.object(reader, "_ocr_page_kept", read_and_count), \
                mock.patch.object(reader.orientation, "page_stands", return_value=False), \
                mock.patch.object(reader.orientation, "best_turn", side_effect=lambda *_, **__: at_the_turns.append(heard[-1])):
            heocr.extract(self.scan, tesseract=FAKE, progress=heard)
        self.assertEqual([(now.stage, now.lines) for now in at_the_turns], [("ocr", None)])
        self.assertIn(("lines", 3, 3), [(now.stage, now.line, now.lines) for now in heard])
        steps_in_order(self, heard)

    def test_an_error_in_it_is_the_callers(self) -> None:
        def show(now):
            raise ZeroDivisionError

        with self.assertRaises(ZeroDivisionError):
            heocr.extract(self.scan, tesseract=FAKE, progress=show)

    def test_an_error_in_it_stops_the_handwriting_route_too(self) -> None:
        for stage in ("open", "layout", "lines", "finish"):
            with self.subTest(stage=stage):
                def show(now, stage=stage):
                    if now.stage == stage and now.line == (2 if stage == "lines" else 0):
                        raise RuntimeError("the window was closed") from KeyError("window")

                with (mock.patch("heocr.handwriting_page.load_segmenter", return_value=TurnSegmenter()),
                      mock.patch("heocr.handwriting_page.load_line_reader", return_value=InkReader()),
                      self.assertRaisesRegex(RuntimeError, "the window was closed") as caught):
                    heocr.extract(encoded(sideways_page(), "PNG"), handwriting=handwriting_page.HandwritingPageConfig("kraken-blla"), progress=show)
                self.assertIsInstance(caught.exception.__cause__, KeyError)


def page_of(*blocks):
    """Text blocks of so many lines each, and their page."""
    made, top = [], 0
    for count in blocks:
        lines = [Line("שלום עולם", [10, top + 20 * i, 90, top + 20 * i + 12]) for i in range(count)]
        made.append(Block("text", "\n".join(line.text for line in lines), page=0, bbox=[10, top, 90, top + 20 * count], lines=lines,
                          source="ocr", ocr={"engine": "tesseract", "words": 2 * count, "mean_confidence": 90.0}))
        top += 20 * count
    return made, Image.new("L", (100, top + 10), 255)


class LineTest(unittest.TestCase):
    def doc(self, **fields):
        heard = Heard()
        reporter = told.Reporter(heard)
        reporter.page(4, 9)
        return SimpleNamespace(_deadline=None, _keep_points=False, _time_limit=None, unread=[], options={}, _progress=reporter, **fields), heard

    @unittest.skipUnless(RUNTIME, "needs the crnn extra")
    def test_the_line_model_counts_after_each_batch(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            reader = reader_with(FakeSession(48, batch_dim="batch", logit=9.0), directory)
            doc, heard = self.doc(_crnn=reader)
            blocks, image = page_of(30, 10)
            crnn.read_page_lines(doc, blocks, image, 1.0)
        counted = [now for now in heard if now.stage == "lines"]
        self.assertEqual([now.line for now in counted], [0, 16, 32, 40])
        self.assertEqual({(now.page, now.pages, now.lines, now.step) for now in counted}, {(4, 9, 40, 1)})

    @unittest.skipUnless(RUNTIME, "needs the crnn extra")
    def test_lines_read_again_for_their_marks_are_a_step_of_their_own(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            reader = reader_with(FakeSession(48, batch_dim="batch", logit=9.0), directory)
            doc, heard = self.doc()
            crops, texts = [Image.new("L", (200, 40), 255)] * 20, ["שלום"] * 20
            crnn.marks_onto(reader, crops, texts, arbitrate=True, count=lambda total: told.counted(doc, total))
        self.assertEqual([(now.step, now.line) for now in heard if now.lines], [(1, 0), (1, 16), (1, 20), (2, 0), (2, 16), (2, 20)])

    def test_lines_read_one_by_one_are_counted_one_by_one(self) -> None:
        doc, heard = self.doc(_ocr_settings={})
        blocks, image = page_of(2, 3)
        with mock.patch("heocr.ocr.line_models._v6_engine"), mock.patch("heocr.ocr.line_models._read_line", return_value=None):
            route_page_lines(doc, blocks, image, 1.0, mock.Mock())
        self.assertEqual([(now.line, now.lines) for now in heard if now.lines], [(n, 5) for n in range(6)])

    def test_the_lines_of_a_photo_are_counted_as_tesseract_reads_them(self) -> None:
        found = [Piece((700, 40 + 40 * k), 600, 30, 0.0) for k in range(40)]
        image = Image.new("L", (1400, 1700), 230)

        def reads(**options):
            engine = Scripted(lambda call, number: 95.0)
            return [i for _, i in hardphoto.read(engine, image, found, 300, **options)], engine.calls

        doc, heard = self.doc()
        with_count, calls = reads(count=lambda total: told.lines(doc, total))
        self.assertEqual(calls, [16, 16, 8])
        self.assertEqual([(now.line, now.lines) for now in heard if now.lines], [(0, 40), (16, 40), (32, 40), (40, 40)])
        without, calls = reads()
        self.assertEqual((without, calls), (with_count, [40]))

    def test_the_short_trials_of_a_hard_photo_are_not_counted(self) -> None:
        found = [Piece((700, 40 + 40 * k), 600, 30, 0.0) for k in range(20)]
        doc, heard = self.doc()
        hardphoto.read(Scripted(lambda call, number: 30.0 + 10 * call), Image.new("L", (1400, 900), 230), found, 300,
                       count=reader._photo_count(doc))
        steps = [(now.stage, now.lines) for now in heard if not now.line]
        self.assertEqual(steps[1:3], [("lines", 20), ("ocr", None)])  # the page, then the trials, which do not stay at "20 of 20"
        self.assertTrue(all(lines is None or lines > hardphoto.TRIED for _, lines in steps))
        steps_in_order(self, heard)

    def test_handwritten_lines_are_counted_whatever_becomes_of_them(self) -> None:
        def line(*boundary):
            return SimpleNamespace(boundary=boundary)

        square = ((0, 0), (40, 0), (40, 10), (0, 10))
        found = [line(*square), line((0, 0)), line(*square)]  # the second is no line, and the third fails
        reader = SimpleNamespace(read=mock.Mock(side_effect=[("שלום", 0.9), ValueError]))
        doc, heard = self.doc()
        page = handwriting_page.read_lines(Image.new("L", (60, 60), 255), SimpleNamespace(segment=lambda image: found), reader,
                                           count=lambda total: told.lines(doc, total))
        self.assertEqual((len(page.lines), len(page.lines_skipped), len(page.lines_failed)), (1, 1, 1))
        self.assertEqual([(now.line, now.lines) for now in heard if now.lines], [(0, 3), (1, 3), (2, 3), (3, 3)])

    def test_a_reader_with_no_such_option_is_asked_as_before_when_nobody_wants_to_know(self) -> None:
        for doc in (SimpleNamespace(), SimpleNamespace(_progress=None)):
            self.assertEqual(told.counted(doc, 5), {})
        self.assertEqual(told.counted(self.doc()[0], 0), {})  # and where there are no lines


class ReporterTest(unittest.TestCase):
    def test_a_stage_of_many_calls_is_told_once(self) -> None:
        heard = Heard()
        reporter = told.Reporter(heard)
        reporter.page(0, 1)
        for stage in ("ocr", "ocr", "tables", "ocr"):
            reporter.stage(stage)
        self.assertEqual([(now.stage, now.step) for now in heard], [("layout", 0), ("ocr", 1), ("tables", 2), ("ocr", 3)])

    def test_the_count_never_goes_down_or_past_the_end(self) -> None:
        heard = Heard()
        reporter = told.Reporter(heard)
        reporter.page(0, 1)
        reporter.line(3)  # no lines are counted here
        reporter.stage("lines", 10)
        for line in (0, 4, 4, 2, 12):
            reporter.line(line)
        self.assertEqual([now.line for now in heard if now.lines], [0, 4, 10])


if __name__ == "__main__":
    unittest.main()
