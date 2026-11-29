"""Cutting again inside wordless layout boxes, on drawn blocks and a scripted engine (no Tesseract)."""

import unittest

from PIL import Image, ImageDraw

from heocr.ocr.tesseract import OcrLine, OcrResult, OcrWord, parse_tsv
from heocr.pdf.ocrresegment import Settings, candidates, pieces, resegment

HEADER = "level\tpage_num\tblock_num\tpar_num\tline_num\tword_num\tleft\ttop\twidth\theight\tconf\ttext"


def row(level, line, word, box, text="", conf=-1):
    left, top, width, height = box
    return "\t".join(map(str, (level, 1, 1, 1, line, word, left, top, width, height, conf, text)))


def line(box, text="שלום עולם"):
    words = [OcrWord(w, list(box), 95.0) for w in text.split()]
    return OcrLine(text, list(box), [95.0] * len(words), ("1", "1"), words)


def word_blocks(draw, left, top, right, height=20, step=24):
    """A printed line stand-in: letter-sized solid blocks with letter gaps."""
    for x in range(left, right - 10, step):
        draw.rectangle((x, top, x + 9, top + height - 1), fill=0)


class Engine:
    psm = 3

    def __init__(self, texts=("תפוח ירוק",), confidence=90.0):
        self.texts, self.confidence, self.calls = list(texts), confidence, []

    def recognize(self, image, dpi=300, psm=None):
        self.calls.append((image.size, psm))
        text = self.texts[(len(self.calls) - 1) % len(self.texts)]
        w, h = image.size
        words = [OcrWord(part, [10, 5, w - 10, h - 5], self.confidence) for part in text.split()]
        return OcrResult([OcrLine(text, [10, 5, w - 10, h - 5], [self.confidence] * len(words), ("1", "1"), words)] if words else [])


class ParseTsvTest(unittest.TestCase):
    def test_a_line_box_without_words_is_kept_apart_from_the_lines(self):
        tsv = "\n".join([HEADER,
                         row(4, 1, 0, (10, 10, 200, 20)), row(5, 1, 1, (10, 10, 60, 20), "שלום", 96),
                         row(4, 2, 0, (10, 50, 200, 90)), row(5, 2, 1, (10, 50, 200, 90), " ", 95),
                         row(4, 3, 0, (10, 160, 200, 20))])
        result = parse_tsv(tsv)
        self.assertEqual([l.text for l in result.lines], ["שלום"])
        self.assertEqual(result.empty, [[10.0, 50.0, 210.0, 140.0], [10.0, 160.0, 210.0, 180.0]])

    def test_lines_are_unchanged_when_there_are_no_layout_rows(self):
        result = parse_tsv("\n".join([HEADER, row(5, 1, 1, (10, 10, 60, 20), "שלום", 96)]))
        self.assertEqual(([l.text for l in result.lines], result.empty), (["שלום"], []))


class PiecesTest(unittest.TestCase):
    def page(self):
        image = Image.new("L", (1000, 1400), 255)
        draw = ImageDraw.Draw(image)
        word_blocks(draw, 600, 100, 900)  # a line already read
        return image, draw, [line((600, 100, 900, 120))]

    def test_rows_glued_in_one_box_come_apart_and_the_underline_row_is_dropped(self):
        image, draw, native = self.page()
        word_blocks(draw, 600, 300, 800)
        for x in range(600, 800, 24):  # an underline row of short double dashes
            draw.rectangle((x, 330, x + 15, 332), fill=0)
            draw.rectangle((x, 337, x + 15, 339), fill=0)
        word_blocks(draw, 600, 360, 800)
        found = pieces(image, (590, 290, 810, 390), native, 20, 255)
        self.assertEqual([(p[1], p[3]) for p in found], [(300, 320), (360, 380)])

    def test_side_by_side_pieces_on_one_row_come_apart_right_first(self):
        image, draw, native = self.page()
        word_blocks(draw, 100, 500, 250)
        word_blocks(draw, 600, 500, 750)
        found = pieces(image, (90, 495, 760, 525), native, 20, 255)
        self.assertEqual(len(found), 2)
        self.assertGreater(found[0][0], found[1][0])

    def test_read_ink_a_solid_graphic_and_a_long_rule_give_no_piece(self):
        image, draw, native = self.page()
        draw.rectangle((300, 600, 340, 630), fill=0)  # solid mark
        draw.rectangle((100, 700, 900, 701), fill=0)  # rule
        self.assertEqual(pieces(image, (590, 95, 910, 125), native, 20, 255), [])
        self.assertEqual(pieces(image, (290, 590, 350, 640), native, 20, 255), [])
        self.assertEqual(pieces(image, (90, 680, 910, 720), native, 20, 255), [])

    def test_only_tall_or_wide_unread_boxes_are_candidates(self):
        native = [line((600, 100, 900, 120))]
        boxes = [[600, 100, 900, 190], [100, 300, 700, 322], [100, 500, 160, 520], [600, 100, 900, 138]]
        self.assertEqual(candidates(boxes, native, 20), [[600, 100, 900, 190], [100, 300, 700, 322]])


class ResegmentTest(unittest.TestCase):
    def setUp(self):
        self.image = Image.new("L", (1000, 1400), 255)
        draw = ImageDraw.Draw(self.image)
        for top in (100, 440):
            word_blocks(draw, 600, top, 900)
        word_blocks(draw, 600, 300, 800)
        word_blocks(draw, 600, 360, 800)
        self.result = OcrResult([line((600, 100, 900, 120)), line((600, 440, 900, 460), "ים כחול")])
        self.empty = [[590, 290, 810, 390]]

    def test_pieces_are_inserted_between_the_native_lines_which_are_unchanged(self):
        out = resegment(Engine(), self.image, self.result, self.empty, 200 / 72)
        self.assertEqual([l.text for l in out.lines], ["שלום עולם", "תפוח ירוק", "תפוח ירוק", "ים כחול"])
        self.assertIs(out.lines[0], self.result.lines[0])
        self.assertIs(out.lines[-1], self.result.lines[1])
        self.assertTrue(all(290 <= l.bbox[1] < l.bbox[3] <= 395 for l in out.lines[1:3]))

    def test_two_readings_that_differ_add_nothing(self):
        engine = Engine(texts=("תפוח ירוק", "אגס צהוב"))
        self.assertIs(resegment(engine, self.image, self.result, self.empty, 200 / 72), self.result)

    def test_low_confidence_or_no_letters_or_digits_add_nothing(self):
        for engine in (Engine(confidence=20.0), Engine(texts=("= = =",))):
            self.assertIs(resegment(engine, self.image, self.result, self.empty, 200 / 72), self.result)

    def test_without_wordless_boxes_nothing_is_read(self):
        engine = Engine()
        self.assertIs(resegment(engine, self.image, self.result, [], 200 / 72), self.result)
        self.assertEqual(engine.calls, [])

    def test_the_number_of_pieces_read_is_bounded(self):
        class Small(Settings):
            max_pieces = 1

        engine = Engine()
        out = resegment(engine, self.image, self.result, self.empty, 200 / 72, settings=Small)
        self.assertEqual((len(out.lines), len(engine.calls)), (3, 2))


if __name__ == "__main__":
    unittest.main()
