"""The experimental step that adds lines the half-size pass cut and the page reading missed
(drawn pages and a scripted engine, no Tesseract)."""

import unittest

from PIL import Image

from heocr.ocr.tesseract import OcrLine, OcrResult, OcrUnavailable, OcrWord
from heocr.pdf.ocrhalfsize import add_halfsize_lines, candidates, slot


def line(text, box, paragraph=("1", "1"), confidence=90.0):
    return OcrLine(text, list(box), [confidence], paragraph, [OcrWord(text, list(box), confidence)])


class Engine:
    psm = 3

    def __init__(self, *readings):
        self.readings = list(readings)
        self.calls = []

    def recognize(self, image, dpi=300, psm=None):
        self.calls.append((image.size, dpi, psm, image.copy()))
        reading = self.readings.pop(0)
        if reading is None:
            return OcrResult([])
        if isinstance(reading, Exception):
            raise reading
        text, confidence = reading
        return OcrResult([line(text, [12, 12, image.width - 12, image.height - 12], confidence=confidence)])


def page():
    return Image.new("L", (600, 800), 255)


def column():
    # Two lines of one column with a free row between them.
    return [line("שולחן כחול", [100, 100, 400, 120], ("1", "1")),
            line("כיסא ירוק", [100, 180, 400, 200], ("1", "2"))]


GAP = [100, 140, 400, 160]
HALF = (300, 400)  # the half-size page
HALF_GAP = [50, 70, 200, 80]


class HalfsizeLinesTests(unittest.TestCase):
    def test_slot_between_neighbours(self):
        assert slot(GAP, column(), 20) == (1, ("1", "1"))


    def test_slot_with_one_neighbour(self):
        lines = column()
        assert slot([100, 220, 400, 240], lines, 20) == (2, ("1", "2"))
        assert slot([100, 60, 400, 80], lines, 20) == (0, ("1", "1"))


    def test_no_slot_without_a_neighbour_in_the_column(self):
        assert slot([450, 140, 580, 160], column(), 20) is None  # beside the column
        assert slot([100, 600, 400, 620], column(), 20) is None  # far below it


    def test_no_slot_when_the_neighbours_are_apart_in_the_order(self):
        first, second = column()
        other = line("ספה צהובה", [450, 100, 580, 120])
        assert slot(GAP, [first, other, second], 20) is None


    def test_no_slot_on_rows_the_column_already_uses(self):
        assert slot([300, 102, 390, 118], column(), 20) is None


    def test_candidates_keep_line_sized_uncovered_boxes(self):
        boxes = [GAP,
                 [100, 100, 400, 120],  # already read
                 [100, 130, 400, 175],  # taller than a line
                 [100, 142, 110, 162],  # narrower than a line
                 [100, 145, 400, 150]]  # thinner than a line
        assert [c[0] for c in candidates(boxes, column(), 20)] == [GAP]


    def test_candidates_skip_blocked_areas_and_repeats_of_a_box(self):
        assert candidates([GAP], column(), 20, blocked=[[0, 130, 600, 170]]) == []
        assert len(candidates([GAP, list(GAP)], column(), 20)) == 1


    def test_agreeing_readings_add_a_line_in_place(self):
        native = column()
        result = OcrResult(native)
        engine = Engine(("מדף לבן", 91.0), ("מדף לבן", 88.0))
        added = add_halfsize_lines(engine, page(), result, [HALF_GAP], HALF, 200 / 72)
        assert [l.text for l in added.lines] == ["שולחן כחול", "מדף לבן", "כיסא ירוק"]
        assert added.lines[0] is native[0] and added.lines[2] is native[1]
        new = added.lines[1]
        assert new.paragraph == ("1", "1")
        assert GAP[0] - 3 <= new.bbox[0] < new.bbox[2] <= GAP[2] + 3
        assert GAP[1] - 3 <= new.bbox[1] < new.bbox[3] <= GAP[3] + 3
        assert [call[1:3] for call in engine.calls] == [(200, 7), (200, 7)]
        assert engine.calls[0][0] != engine.calls[1][0]  # two margins


    def test_disagreeing_unsure_empty_or_failed_readings_add_nothing(self):
        for readings in ([("מדף לבן", 91.0), ("מדף לבו", 91.0)],
                         [("מדף לבן", 40.0)],
                         [("מדף לבן", 91.0), ("מדף לבן", 40.0)],
                         [("מ", 91.0)],
                         [None],
                         [OcrUnavailable("no")]):
            result = OcrResult(column())
            assert add_halfsize_lines(Engine(*readings), page(), result, [HALF_GAP], HALF, 200 / 72) is result


    def test_a_reading_that_repeats_a_touching_line_is_dropped(self):
        result = OcrResult(column())
        box = [50, 59, 200, 70]  # overlaps the first line a little
        engine = Engine(("שולחן", 91.0), ("שולחן", 91.0))
        assert add_halfsize_lines(engine, page(), result, [box], HALF, 200 / 72) is result


    def test_a_box_that_stops_partway_along_a_line_is_not_read(self):
        for left, right in ((414, 460), (60, 94)):  # ink just past one end or the other
            gray = page()
            gray.paste(0, (left, 142, right, 158))
            engine = Engine()
            result = OcrResult(column())
            assert add_halfsize_lines(engine, gray, result, [HALF_GAP], HALF, 200 / 72) is result
            assert not engine.calls

    def test_ink_well_away_from_the_ends_or_on_other_rows_does_not_matter(self):
        gray = page()
        gray.paste(0, (440, 142, 480, 158))  # a column away
        gray.paste(0, (414, 120, 460, 138))  # on the rows above
        gray.paste(0, (110, 142, 390, 158))  # the box's own ink
        engine = Engine(("מדף לבן", 91.0), ("מדף לבן", 90.0))
        added = add_halfsize_lines(engine, gray, OcrResult(column()), [HALF_GAP], HALF, 200 / 72)
        assert len(added.lines) == 3

    def test_nothing_runs_without_lines_boxes_or_page_segmentation(self):
        for engine_psm, lines, boxes in ((6, column(), [HALF_GAP]), (3, [], [HALF_GAP]), (3, column(), [])):
            engine = Engine()
            engine.psm = engine_psm
            result = OcrResult(lines)
            assert add_halfsize_lines(engine, page(), result, boxes, HALF, 200 / 72) is result
            assert not engine.calls


if __name__ == "__main__":
    unittest.main()
