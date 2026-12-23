"""A page's lines are read side by side, and come out as if they were read one after the other. Offline: invented lines
and a scripted reader."""

import threading
import time
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from PIL import Image

from heocr import handwriting_page as hp
from heocr.handwriting_compete import Evidence, candidate
from heocr.handwriting_page import TextLine
from tests.test_handwriting_page import FakeSegmenter, box_line

LINES = [box_line(5, y, 100 + y, y + 8) for y in range(5, 105, 10)]
SHAPELESS = TextLine(baseline=[(0, 0), (1, 1)], boundary=[(0, 0), (1, 1)])


class Reader:
    """Names each line by its crop's width; the first of every four takes the longest."""

    def __init__(self, broken=()):
        self.broken = broken
        self.lock, self.busy, self.most, self.calls = threading.Lock(), 0, 0, []

    def read(self, image):
        with self.lock:
            self.busy += 1
            self.most = max(self.most, self.busy)
            self.calls.append(image.width)
        time.sleep(.03 if len(self.calls) % 4 == 1 else .005)
        with self.lock:
            self.busy -= 1
        if image.width in self.broken:
            raise RuntimeError("no reading")
        return f"שורה {image.width}", image.width / 1000


class FourReader(Reader):
    lines_at_once = 4


class LinesAtOnceTest(unittest.TestCase):
    def read(self, reader, lines=LINES, **options):
        heard = []
        with patch.object(hp, "_line_listener", lambda *said: heard.append(said)):
            page = hp.read_lines(Image.new("L", (300, 120), 200), FakeSegmenter(lines), reader, **options)
        return page, heard

    def outcome(self, page):
        return ([(line.text, line.confidence, line.line) for line in page.lines], page.lines_skipped, page.lines_failed,
                page.lines_unread_time, page.counts())

    def test_same_lines_in_the_same_order_as_one_by_one(self):
        lines = LINES[:3] + [SHAPELESS] + LINES[3:]
        width = Reader()
        self.read(width, lines)
        broken = {width.calls[5]}
        one, four = Reader(broken), FourReader(broken)
        (first, first_heard), (second, second_heard) = self.read(one, lines), self.read(four, lines)
        self.assertEqual(self.outcome(first), self.outcome(second))
        self.assertEqual(first_heard, second_heard)
        self.assertEqual((len(second.lines), len(second.lines_skipped), len(second.lines_failed)), (9, 1, 1))
        self.assertEqual((one.most, sorted(one.calls)), (1, sorted(four.calls)))
        self.assertTrue(1 < four.most <= 4)

    def test_the_time_limit_leaves_the_rest_unread(self):
        reader, asked = FourReader(), []

        def stop():
            asked.append(1)
            return len(asked) > 3

        page, _ = self.read(reader, stop=stop)
        self.assertEqual((len(page.lines), page.lines_unread_time), (3, LINES[3:]))
        self.assertLessEqual(len(reader.calls), 6)  # the three lines taken and at most three begun meanwhile
        self.assertEqual(reader.busy, 0)  # nothing goes on reading after the page is given back

    def test_a_reader_that_says_nothing_reads_one_line_at_a_time(self):
        reader = Reader()
        with patch.object(hp, "ThreadPoolExecutor", side_effect=AssertionError("no threads")):
            page, _ = self.read(reader)
        self.assertEqual((len(page.lines), reader.most), (len(LINES), 1))

    def test_a_page_without_lines(self):
        page, heard = self.read(FourReader(), [])
        self.assertEqual((page.lines, page.lines_detected, heard), ([], 0, [(0, 0, "")]))


class NotedReader(Reader):
    """Also hands the noting wrapper of the ruled route one row of CTC output a line, another one for each width."""

    def read(self, image, *, observe_ctc=None):
        found = super().read(image)
        if observe_ctc is not None:
            share = .5 + image.width / 1000
            observe_ctc(np.log([[share, 1 - share]]))
        return found


class NotedFourReader(NotedReader):
    lines_at_once = 4


class RuledRouteTest(unittest.TestCase):
    """The ruled route wraps the reader to note how sure it is of each line."""

    def judged(self, reader):
        evidence, image = Evidence(reader), Image.new("L", (300, 120), 200)
        page = hp.read_lines(image, FakeSegmenter(LINES), evidence)
        trial = SimpleNamespace(last=page, config=SimpleNamespace(segmenter="ruled"))
        found = [SimpleNamespace(bbox=hp._bbox(line.line, image.size)) for line in page.read]
        return candidate(np.ones((120, 300), dtype=bool), image.size, trial, found, evidence.entropy), page

    def test_the_wrapped_reader_reads_as_many_at_once_and_is_judged_alike(self):
        one, four = NotedReader(), NotedFourReader()
        (first, first_page), (second, second_page) = self.judged(one), self.judged(four)
        self.assertEqual((one.most, hp.lines_at_once(Evidence(one))), (1, 1))
        self.assertTrue(1 < four.most <= 4)
        self.assertEqual(first, second)
        self.assertEqual([line.text for line in first_page.lines], [line.text for line in second_page.lines])


class ProbeTest(unittest.TestCase):
    """The longest lines read to tell a quarter turn from its opposite."""

    def confidence(self, reader):
        page = SimpleNamespace(reader=reader, segmenter=FakeSegmenter(LINES))
        return hp._probe_confidence(page, Image.new("L", (300, 120), 200), LINES + [SHAPELESS])

    def test_the_same_mean_side_by_side_with_and_without_a_failing_line(self):
        width = Reader()
        self.confidence(width)
        self.assertEqual(len(width.calls), hp.TURN_PROBE_LINES)
        for broken in ((), {width.calls[1]}, set(width.calls)):
            one, four = Reader(broken), FourReader(broken)
            self.assertEqual(self.confidence(one), self.confidence(four))
            self.assertEqual(one.most, 1)
            self.assertTrue(1 < four.most <= 4)


if __name__ == "__main__":
    unittest.main()
