"""Whole lines of an invented scan that the first reading passed over and the text detector sees."""

from types import SimpleNamespace
import unittest
from unittest.mock import patch

from PIL import Image, ImageDraw

from heocr.models import ModelError
from heocr.ocr.pieces import Piece, detector_for
from heocr.ocr.tesseract import OcrLine, OcrResult, OcrUnavailable, OcrWord
from heocr.pdf.ocrfound import covered, joined, recover_found_lines, skipped, slot, without_fragments
from heocr.pdf.reader import _found_on_scan

TEXT = "המעבר מסומן היטב"
RIGHT, LEFT, STEP = 550, 60, 40


def line(text, box, confidence=90, paragraph=("1", "1")):
    words = text.split()
    step = (box[2] - box[0]) / len(words)
    return OcrLine(text, list(box), [confidence] * len(words), paragraph, [
        OcrWord(word, [box[0] + i * step, box[1], box[0] + (i + .9) * step, box[3]], confidence) for i, word in enumerate(words)])


def rows(count, left=LEFT, right=RIGHT, top=60, paragraph=("1", "1")):
    return [line(f"שורה מספר {i} בעמוד", (left, top + i * STEP, right, top + 24 + i * STEP), paragraph=paragraph) for i in range(count)]


def piece(box, angle=0.0):
    return Piece(((box[0] + box[2]) / 2, (box[1] + box[3]) / 2), box[2] - box[0], box[3] - box[1], angle)


class Engine:
    psm = 3

    def __init__(self, text=TEXT, confidence=90, fails=False):
        self.text, self.confidence, self.fails, self.cuts = text, confidence, fails, 0

    def recognize_batch(self, images, dpi, psm):
        if self.fails:
            raise OcrUnavailable("no engine")
        self.cuts += len(images)
        return [OcrResult([line(self.text, (8, 8, im.width - 8, im.height - 8), self.confidence)] if self.text else []) for im in images]


class FoundLinesTest(unittest.TestCase):
    def setUp(self):
        self.image = Image.new("L", (600, 800), 255)
        self.all = rows(12)
        self.native = self.all[:5] + self.all[6:]  # the sixth line was passed over
        self.pieces = [piece(one.bbox) for one in self.all]

    def run_pass(self, engine=None, native=None, found=None, **options):
        native = self.native if native is None else native
        self.original = OcrResult(native, "sha")
        return recover_found_lines(engine or Engine(), lambda image: self.pieces if found is None else found, self.image, self.original, 300, **options)

    def test_a_skipped_line_is_read_and_stands_between_its_neighbours(self):
        engine = Engine()
        result = self.run_pass(engine)
        self.assertEqual([one.text for one in result.lines], [one.text for one in self.native[:5]] + [TEXT] + [one.text for one in self.native[5:]])
        self.assertEqual(engine.cuts, 1)  # only the skipped line is read
        self.assertTrue(all(any(one is old for one in result.lines) for old in self.native))
        self.assertEqual((result.lines[5].paragraph, result.line_model_sha256), (("1", "1"), "sha"))

    def test_nothing_changes_when_every_line_was_read(self):
        engine = Engine()
        self.assertIs(self.run_pass(engine, native=self.all), self.original)
        self.assertEqual(engine.cuts, 0)

    def test_a_row_of_dots_the_detector_takes_for_a_line_is_not_read(self):
        left, top, right, bottom = map(round, self.all[5].bbox)
        for x in range(left, right, 7):
            ImageDraw.Draw(self.image).rectangle((x, bottom - 8, x + 3, bottom - 5), fill=0)
        engine, unread = Engine(confidence=20), []
        self.assertIs(self.run_pass(engine, unread=unread), self.original)
        self.assertEqual((engine.cuts, unread), (0, []))
        for x in range(right - 90, right, 18):  # with a word beside the dots it is a line
            ImageDraw.Draw(self.image).rectangle((x, top + 4, x + 11, bottom - 5), fill=0)
        self.run_pass(engine, unread=unread)
        self.assertEqual((engine.cuts, len(unread)), (1, 1))

    def test_two_skipped_lines_in_a_row_keep_their_order(self):
        native = self.all[:5] + self.all[7:]
        result = self.run_pass(native=native)
        self.assertEqual([round(one.bbox[1]) for one in result.lines], sorted(round(one.bbox[1]) for one in result.lines))
        self.assertEqual(len(result.lines), 12)

    def test_the_first_and_the_last_line(self):
        for gone in (0, 11):
            with self.subTest(gone=gone):
                native = [one for i, one in enumerate(self.all) if i != gone]
                self.assertEqual([one.text for one in self.run_pass(native=native).lines].index(TEXT), gone)

    def test_a_line_goes_into_its_own_column(self):
        right, left = rows(10, 320, 550, paragraph=("1", "1")), rows(10, 60, 290, paragraph=("2", "1"))
        native = right + left[:4] + left[5:]
        result = self.run_pass(native=native, found=[piece(one.bbox) for one in right + left])
        self.assertEqual([one.text for one in result.lines].index(TEXT), 14)
        self.assertEqual(result.lines[14].paragraph, ("2", "1"))

    def test_the_short_last_line_of_a_paragraph(self):
        short = (RIGHT - 60, self.all[5].bbox[1], RIGHT, self.all[5].bbox[3])
        found = [piece(short) if i == 5 else one for i, one in enumerate(self.pieces)]
        result = self.run_pass(Engine("סוף"), found=found)
        self.assertEqual([one.text for one in result.lines].index("סוף"), 5)
        self.assertEqual(len(result.lines), 12)

    def test_a_short_piece_elsewhere_is_left_alone(self):
        top, bottom = self.all[5].bbox[1], self.all[5].bbox[3]
        for name, box in (("in the middle", (280, top, 340, bottom)), ("at the line's end", (LEFT, top, LEFT + 60, bottom)),
                          ("far below", (RIGHT - 60, 700, RIGHT, 724)), ("a dot", (RIGHT - 20, top, RIGHT, bottom))):
            with self.subTest(name):
                engine = Engine("סוף")
                found = [piece(box) if i == 5 else one for i, one in enumerate(self.pieces)]
                self.assertIs(self.run_pass(engine, found=found), self.original)
                self.assertEqual(engine.cuts, 0)

    def test_a_line_read_only_in_part_makes_way_for_the_whole_line(self):
        half = line("המעבר מסומן", (RIGHT - 200, *self.all[5].bbox[1:2], RIGHT, self.all[5].bbox[3]))
        native = self.all[:5] + [half] + self.all[6:]
        result = self.run_pass(native=native)
        self.assertEqual([one.text for one in result.lines], [one.text for one in self.all[:5]] + [TEXT] + [one.text for one in self.all[6:]])

    def test_a_part_that_says_something_else_keeps_its_place(self):
        other = line("גינה קטנה", (RIGHT - 200, *self.all[5].bbox[1:2], RIGHT, self.all[5].bbox[3]))
        native = self.all[:5] + [other] + self.all[6:]
        self.assertIs(self.run_pass(native=native), self.original)

    def test_an_unsure_reading_needs_the_line_reader(self):
        def reader(confidence, text=TEXT):
            return SimpleNamespace(read_many=lambda images: [SimpleNamespace(text=text, confidence=confidence) for _ in images])

        def broken(images):
            raise RuntimeError("reader")

        for given, taken in ((None, False), (reader(.95), True), (reader(.5), False), (reader(None), False), (reader(.95, "אב"), False),
                             (SimpleNamespace(read_many=broken), False)):
            with self.subTest(taken=taken):
                self.assertEqual(self.run_pass(Engine(confidence=40), line_reader=given) is not self.original, taken)

    def test_a_skipped_line_that_is_not_read_surely_is_reported(self):
        box = self.pieces[5].bbox()
        other = line("גינה קטנה", (RIGHT - 200, self.all[5].bbox[1], RIGHT, self.all[5].bbox[3]))
        for name, engine, native, expected in (
                ("read", Engine(), None, []), ("unsure", Engine(confidence=40), None, [box]), ("no engine", Engine(fails=True), None, [box]),
                ("no place", Engine(), self.all[:5] + [other] + self.all[6:], [box]), ("a mark", Engine("12 34"), None, []),
                ("nothing skipped", Engine(), self.all, [])):
            with self.subTest(name):
                unread = []
                self.run_pass(engine, native=native, unread=unread)
                self.assertEqual(unread, expected)

    def test_a_few_words_out_of_a_lost_line_do_not_stand_alone(self):
        x0, y0, x1, y1 = self.all[5].bbox
        before = OcrResult(self.native, "sha")
        for name, box, unread, stays in (
                ("a piece of the middle", (250, y0, 350, y1), [(x0, y0, 245, y1), (355, y0, x1, y1)], False),
                ("most of the line", (x0, y0, 450, y1), [(460, y0, x1, y1)], True),
                ("the whole line", (x0, y0, x1, y1), [(x0, y0 + STEP, x1, y1 + STEP)], True)):
            with self.subTest(name):
                piece_read = line("בעמוד", box)
                after = OcrResult(self.native[:5] + [piece_read] + self.native[5:], "sha")
                result, dropped = without_fragments(before, after, unread)
                if stays:
                    self.assertIs(result, after)
                    self.assertEqual(dropped, [])
                else:
                    self.assertEqual((result.lines, dropped), (self.native, [piece_read.bbox]))
                    self.assertEqual(joined(unread + dropped), [[x0, y0, x1, y1]])  # reported as one line

    def test_unread_pieces_of_different_lines_stay_apart(self):
        x0, y0, x1, y1 = self.all[5].bbox
        left, right, below = [x0, y0, 200, y1], [400, y0, x1, y1], [x0, y0 + STEP, x1, y1 + STEP]
        self.assertEqual(sorted(joined([left, right, below])), sorted([left, right, below]))  # far apart: two columns
        near = [210, y0, 300, y1]
        self.assertEqual(joined([left, near]), [[x0, y0, 300, y1]])
        self.assertEqual(sorted(joined([left, [230, y0, 300, y1]], [[202, y0, 228, y1]])), [left, [230, y0, 300, y1]])  # a word between was read

    def test_marks_and_foreign_text_are_left(self):
        for text in ("", "12 34", "אב"):
            with self.subTest(text=text):
                self.assertIs(self.run_pass(Engine(text)), self.original)

    def test_short_leaning_and_oversized_pieces_are_no_lines(self):
        x0, y0, x1, y1 = self.all[5].bbox
        others = self.pieces[:5] + self.pieces[6:]
        for odd in (piece((x0, y0, x0 + 70, y1)), piece((x0, y0, x1, y1), .2), piece((x0, y0 - 30, x1, y1 + 30))):
            self.assertEqual(skipped(others + [odd], [one.bbox for one in self.native], 600), [])

    def test_few_lines_other_layouts_time_and_a_failing_engine_change_nothing(self):
        other = Engine()
        other.psm = 6
        for options in (dict(native=self.all[:5]), dict(engine=other), dict(stop=lambda: True), dict(engine=Engine(fails=True))):
            self.assertIs(self.run_pass(**options), self.original)

    def test_a_tall_neighbour_does_not_hide_a_line(self):
        # the box of a pointed line reaches into the line below it
        tall = [60, 60, 550, 90]
        self.assertEqual(covered([60, 82, 550, 106], [tall]), 0)
        self.assertGreater(covered([60, 64, 550, 88], [tall]), .99)

    def two_columns(self):
        right, left = rows(10, 320, 550, paragraph=("1", "1")), rows(10, 60, 290, paragraph=("2", "1"))
        return right, left, [piece(one.bbox) for one in right + left]

    def read_boxes(self, lines, native, found):
        """Where the lines of the result stand among ``lines``, all of the page's lines in reading order."""
        boxes = [[round(v) for v in one.bbox] for one in lines]
        return [boxes.index([round(v) for v in one.bbox]) for one in self.run_pass(native=native, found=found).lines]

    def test_the_last_line_of_a_column_comes_before_the_first_of_the_next(self):
        right, left, found = self.two_columns()
        self.assertEqual(self.read_boxes(right + left, right[:9] + left[1:], found), list(range(20)))

    def test_the_first_line_of_the_second_column_under_a_heading_over_both(self):
        right, left, found = self.two_columns()
        heading = line("כותרת לרוחב העמוד", (60, 30, 550, 54), paragraph=("0", "1"))
        self.assertEqual(self.read_boxes([heading] + right + left, [heading] + right + left[1:], [piece(heading.bbox)] + found), list(range(21)))

    def test_the_last_lines_of_the_first_column_over_a_note_under_both(self):
        right, left, found = self.two_columns()
        note = line("הערה לרוחב העמוד", (60, 460, 550, 484), paragraph=("3", "1"))
        self.assertEqual(self.read_boxes(right + left + [note], right[:8] + left + [note], found + [piece(note.bbox)]), list(range(21)))

    def test_two_last_lines_of_a_column_stay_in_its_paragraph(self):
        right, left, found = self.two_columns()
        result = self.run_pass(native=right[:8] + left, found=found)
        self.assertEqual([one.paragraph for one in result.lines], [("1", "1")] * 10 + [("2", "1")] * 10)

    def test_the_pieces_of_one_skipped_line_go_from_the_right(self):
        top, bottom = self.all[5].bbox[1], self.all[5].bbox[3]
        for lower in (-1, 0, 1):
            with self.subTest(lower=lower):
                halves = [piece((LEFT, top + lower, 290, bottom + lower)), piece((320, top, RIGHT, bottom))]
                result = self.run_pass(found=self.pieces[:5] + halves + self.pieces[6:])
                self.assertEqual([round(one.bbox[2]) for one in result.lines[5:7]], [RIGHT, 290])

    def test_a_part_with_a_number_the_line_lacks_keeps_its_place(self):
        half = line("המעבר מסומן 1948", (RIGHT - 200, self.all[5].bbox[1], RIGHT, self.all[5].bbox[3]))
        native = self.all[:5] + [half] + self.all[6:]
        self.assertIs(self.run_pass(native=native), self.original)
        self.assertEqual(len(self.run_pass(Engine("המעבר מסומן 1948 היטב"), native=native).lines), 12)

    def test_a_single_word_that_was_read_is_not_doubled(self):
        word = line("המעבר", (RIGHT - 45, self.all[5].bbox[1], RIGHT, self.all[5].bbox[3]))
        result = self.run_pass(native=self.all[:5] + [word] + self.all[6:])
        self.assertEqual([one.text for one in result.lines[4:7]], [self.all[4].text, TEXT, self.all[6].text])

    def lowered(self, text, read, **options):
        """The sixth line was read as ``read`` in a box that ends above the letters' tails; the detector's box begins and ends lower."""
        native = list(self.all)
        left, top, right, bottom = native[5].bbox
        native[5] = line(read, (left, top - 6, right, bottom - 10))
        found = [piece(one.bbox) for one in self.all]
        found[5] = piece((left, top + 1, right, bottom + 6))
        self.assertEqual(covered(found[5].bbox(), [native[5].bbox]), 0)
        return native, self.run_pass(Engine(text, **options), native=native, found=found)

    def test_a_line_already_read_is_not_given_twice(self):
        text = "המעבר מסומן היטב לאורך הדרך"
        for read in (text, "המעבד מסומן היטכ לאורך הדרך", "המעבר מסומן היטב לאורך הדר", "המעבר מסומן היטב לאורך הדרכים"):
            with self.subTest(read=read):
                self.assertIs(self.lowered(text, read)[1], self.original)

    def test_a_line_read_there_without_its_last_word_makes_way(self):
        native, result = self.lowered("המעבר מסומן היטב לאורך הדרך", "המעבר מסומן היטב לאורך")
        self.assertEqual([one.text for one in result.lines], [*(one.text for one in native[:5]), "המעבר מסומן היטב לאורך הדרך", *(one.text for one in native[6:])])

    def test_of_two_readings_of_a_line_the_better_one_stays(self):
        # The first box begins low and reaches into the next line, which spoils its words. A "0" read for a word is no number to keep.
        text = "אין המעבר מסומן היטב מיום 20 במאי לאורך הדרך"
        lost, spoilt = "0 המעבר מסומז היטב מיום 20 במאי לאורר הררך", "אוו המעבר מסומז היטב מיום 20 במאי לאורר הררך"

        def read(first, second, sure, number=0):
            native = list(self.all)
            left, top, right, bottom = native[5].bbox
            native[5] = line(first, (left + 5, top + 8, right - 5, bottom + 14), 56, paragraph=("1", "2"))
            native[5].words[0].confidence, native[5].words[5].confidence = number, 90
            return self.run_pass(Engine(second, confidence=sure), native=native, line_reader=SimpleNamespace(
                read_many=lambda images: [SimpleNamespace(confidence=.95, text=second) for _ in images]))
        for first in (lost, spoilt):
            with self.subTest(first=first):
                result = read(first, text, 63)
                self.assertEqual([one.text for one in result.lines], [*(one.text for one in self.all[:5]), text, *(one.text for one in self.all[6:])])
                self.assertEqual(result.lines[5].paragraph, ("1", "2"))
                beside = [[0, result.lines[5].bbox[1], 1500, result.lines[5].bbox[3]]]
                self.assertIs(without_fragments(self.original, result, beside)[0], result)
        for name, options in {"hardly surer": (spoilt, text, 58), "less sure": (spoilt, text, 50), "a number is missing": (lost, text, 63, 40),
                              "another number is missing": (spoilt, text.replace("20", "כ"), 63),
                              "words are missing": (spoilt, "המעבר מסומן היטב מיום 20 במאי לאורך", 63)}.items():
            with self.subTest(name):
                self.assertIs(read(*options), self.original)

    def test_a_shorter_line_with_a_number_the_new_reading_lacks_stays(self):
        self.assertIs(self.lowered("המעבר מסומן היטב לאורך הדרך", "המעבר מסומן היטב לאורך 12")[1], self.original)

    def test_a_different_line_close_under_another_is_still_added(self):
        native, result = self.lowered("המעבר מסומן היטב לאורך הדרך", "כל אדם שפונה אלינו נענה")
        self.assertEqual(len(result.lines), len(native) + 1)

    def test_a_speck_beside_a_skipped_line_does_not_hold_it_back(self):
        speck = line("|", (RIGHT - 10, self.all[5].bbox[1], RIGHT, self.all[5].bbox[3]))
        result = self.run_pass(native=self.all[:5] + [speck] + self.all[6:])
        self.assertEqual(sorted(one.text for one in result.lines[5:7]), sorted([TEXT, "|"]))

    def test_a_line_with_no_column_has_no_place(self):
        self.assertIsNone(slot([10, 100, 50, 120], self.all))

    def test_a_scan_without_the_detector_leaves_the_flag_to_a_photo(self):
        doc = SimpleNamespace(_ocr_engines={}, flags=["other"], components={})
        with patch("heocr.models.locate", side_effect=ModelError("missing")):
            self.assertEqual((_found_on_scan(doc, self.image), doc.flags), ([], ["other"]))
            self.assertIsNone(detector_for(doc))
            self.assertEqual(doc.flags, ["other", "photo_detector_unavailable"])
            self.assertEqual((_found_on_scan(doc, self.image), doc.flags), ([], ["other", "photo_detector_unavailable"]))


if __name__ == "__main__":
    unittest.main()
