"""Invented ink and scripted model replies for the opt-in raster punctuation repair."""

from io import BytesIO
import unittest
from unittest.mock import Mock, patch

from PIL import Image, ImageDraw

import heocr
from heocr.contract import Block, Document, Line
from heocr.models import LINE_READER
from heocr.ocr.boundary_punctuation import Review, nominate
from heocr.ocr.crnn import LineReading, read_page_lines
from heocr.ocr.tesseract import OcrLine, OcrResult, OcrUnavailable, OcrWord


def fixture(mark, word="בדיקה", following="AX-17", *, rtl=True, y=0):
    """Render an isolated stop in a gap between invented word boxes."""
    image = Image.new("L", (84, 38), 241)
    draw = ImageDraw.Draw(image)
    boxes = ((8, 10, 29, 26), (42, 10, 76, 26))
    for x0, y0, x1, y1 in boxes:
        draw.rectangle((x0, y0, x1 - 1, y1 - 1), fill=19)
    if mark in (".", ",", ":", ";", "dust", "middle"):
        dx = 5 if mark == "middle" else 0
        draw.rectangle((31 + dx, 23, 33 + dx, 25), fill=19)
    if mark in (",", ";"):
        draw.line([(32, 25), (32, 27), (31, 27), (31, 28)], fill=19)
    if mark in (":", ";"):
        draw.rectangle((31, 17, 33, 19), fill=19)
    if mark == "dust":
        draw.point((31, 27), fill=19)
    if mark == "joined":
        draw.rectangle((27, 24, 33, 26), fill=19)
    if mark == "dash":
        draw.line((31, 23, 35, 23), fill=19)
    if rtl:
        image = image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        boxes = tuple((84 - x1, y0, 84 - x0, y1) for x0, y0, x1, y1 in boxes)
    words = [OcrWord(text, [x0, y0 + y, x1, y1 + y], 99) for text, (x0, y0, x1, y1) in zip((word, following), boxes)]
    return image, words


def result(words):
    return OcrResult([OcrLine(" ".join(word.text for word in words), [8, 10, 76, 26],
                              [word.confidence for word in words], words=words)])


def confirmation(words, owner, following, dx=0, dy=0, confidence=99):
    return result([OcrWord(text, [v - (dx, dy)[i % 2] for i, v in enumerate(word.bbox)], confidence)
                   for word, text in zip(words, (owner, following))])


class BoundaryPunctuationTest(unittest.TestCase):
    def test_four_shapes_with_mixed_content(self):
        for mark, before, neighbor in ((".", ",", "AX-17"), (",", "", "02/03/2026"),
                                        (":", "", "12.50"), (";", ":", "AX-17")):
            with self.subTest(mark=mark):
                image, words = fixture(mark, following=neighbor)
                candidate = nominate(image, (0, 0), f"בדיקה{before} {neighbor}", words, True)
                self.assertIsNotNone(candidate)
                self.assertEqual((candidate.before, candidate.mark), (before, mark))
        image, words = fixture(",", "Status", "תקין", rtl=False)
        self.assertEqual(nominate(image, (0, 0), "Status תקין", words, False).mark, ",")

    def test_ambiguous_ink_never_nominates_a_mark(self):
        for mark in ("none", "dust", "middle", "joined", "dash"):
            with self.subTest(mark=mark):
                image, words = fixture(mark)
                self.assertIsNone(nominate(image, (0, 0), "בדיקה AX-17", words, True))

    def test_ambiguous_geometry_protects_mixed_tokens(self):
        image, words = fixture(",")
        self.assertIsNone(nominate(image, (0, 0), "בדיקה AX-17 בדיקה AX-17", words, True))
        self.assertIsNone(nominate(image, (0, 0), "בדיקה AX-71", words, True))
        self.assertIsNone(nominate(image, (0, 0), "בדיקה| AX-17", words, True))
        left_to_right, mismatch = fixture(",", rtl=False)
        self.assertIsNone(nominate(left_to_right, (0, 0), "בדיקה AX-17", mismatch, True))
        other = OcrWord("מוסתר", [43, 12, 52, 23], 95)
        self.assertIsNone(nominate(image, (0, 0), "בדיקה AX-17", [*words, other], True))

    def test_two_visible_slots_leave_the_line_alone(self):
        image, first = fixture(",", "אחת", "AX-17")
        other, second = fixture(".", "שניה", "AZ-21")
        wide = Image.new("L", (168, 38), 241)
        wide.paste(other)
        wide.paste(image, (84, 0))
        for word in first:
            word.bbox[0] += 84
            word.bbox[2] += 84
        self.assertIsNone(nominate(wide, (0, 0), "אחת AX-17 שניה AZ-21", [*first, *second], True))

    def test_confirmation_cannot_change_signed_figures_or_choose_another_location(self):
        image, words = fixture(",", following="−12.50%")
        text = "בדיקה −12.50%"
        replies = (confirmation(words, "בדיקה,", "+12.50%"), confirmation(words, "בדיקה", "−12.50%"),
                   confirmation(words, "בדיקה.", "−12.50%"), confirmation(words, "בדיקה,", "−12.50%", dy=20),
                   confirmation(words, "בדיקה,", "−12.50%", confidence=60), OcrResult([]), OcrUnavailable("fixture"))
        for reply in replies:
            with self.subTest(reply=reply):
                doc = Document("0" * 64, 1, "png", "fixture")
                line = Line(text, [8, 10, 76, 26])
                block = Block("text", text, lines=[line])
                engine = Mock()
                if isinstance(reply, Exception):
                    engine.recognize_line_batch.side_effect = reply
                else:
                    engine.recognize_line_batch.return_value = [reply]
                review = Review(doc, engine, {id(line): result(words).lines[0]}, 0)
                review.consider(block, line, image, (0, 0, *image.size))
                self.assertEqual(review.apply(300), 0)
                engine.recognize_line_batch.assert_called_once()
                self.assertEqual((block.text, line.text, block.repairs), (text, text, []))

    def test_reread_uses_exact_crnn_crop_and_keeps_other_words_and_offsets(self):
        image, words = fixture(",", following="−12.50%")
        raw = "בדיקה −12.50%"
        line = Line(raw, [8, 10, 76, 30], _words=tuple((w.text, w.confidence) for w in words),
                    number_boxes=[{"text": "−12.50%", "start": 6, "end": 13, "bbox": list(words[1].bbox)}])
        block = Block("text", raw, lines=[line], source="ocr")
        doc = Document("0" * 64, 1, "png", "fixture")
        doc._crnn = Mock(sha256=LINE_READER.sha256, alphabet=tuple(raw + ","), version="fixture", settles_words=False)
        doc._crnn.read_many.return_value = [LineReading(raw)]
        engine = Mock()
        expected = confirmation(words, "בדיקה,", "−12.50%", dx=5, dy=9).lines[0].words
        expected.append(OcrWord("אחרת", [0, 0, 1, 1], 99))
        checked = []

        def read_crops(crops, _):
            checked.extend(crops)
            return [result(expected)]

        engine.recognize_line_batch.side_effect = read_crops
        review = Review(doc, engine, {id(line): result(words).lines[0]}, 0)
        self.assertEqual(read_page_lines(doc, [block], image, 1, punctuation=review), 1)
        kept = doc._crnn.read_many.call_args.args[0][0]
        self.assertEqual((checked[0].size, checked[0].tobytes()), (kept.size, kept.tobytes()))
        self.assertEqual(block.text, "בדיקה, −12.50%")
        self.assertEqual(line.number_boxes[0]["start"], 7)
        self.assertEqual(line.to_dict()["number_boxes"][0]["text"], "−12.50%")
        self.assertEqual(block.repairs, [{"rule": "ocr_boundary_punctuation", "from": "", "to": ",", "count": 1}])

    def test_page_route_only_rereads_with_opt_in_and_clear_ink(self):
        for mark, asked, repairs, wanted in ((",", False, True, False), (",", True, True, True),
                                              (",", True, False, False), ("middle", True, True, False)):
            with self.subTest(mark=mark, asked=asked, repairs=repairs):
                image = Image.new("L", (84, 304), 241)
                lines = []
                rows = range(0, image.height, 38)
                for y in rows:
                    strip, words = fixture(mark, y=y)
                    image.paste(strip, (0, y))
                    lines.append(OcrLine("בדיקה AX-17", [8, y + 10, 76, y + 30], [99, 99], words=words))
                buf = BytesIO()
                image.save(buf, "PNG", dpi=(300, 300))
                engine = Mock(lang="heocr_modern_measured", route=None, version="tesseract fixture", psm=3)
                engine.recognize.return_value = OcrResult(lines)
                engine.recognize_line_batch.return_value = [confirmation(line.words, "בדיקה,", "AX-17", dx=5, dy=y + 9)
                                                           for y, line in zip(rows[:6], lines[:6])]
                reader = Mock(sha256=LINE_READER.sha256, alphabet=tuple("בדיקה AX-17,"), version="fixture", settles_words=False)
                reader.read_many.return_value = [LineReading(line.text) for line in lines]
                with (patch("heocr.pdf.reader.engine_for", return_value=engine),
                      patch("heocr.ocr.crnn.line_reader_for", return_value=reader),
                      patch("heocr.pdf.reader._taken_by_camera", return_value=False),
                      patch("heocr.pdf.reader.short_for_ink", return_value=(False, 0))):
                    doc = heocr.extract(buf.getvalue(), ocr_boundary_punctuation=asked, repairs=repairs,
                                        check_numbers=False, ocr_try_turns=False, ocr_recover_lines=False)
                self.assertEqual(engine.recognize_line_batch.called, wanted, (doc.text, doc.pages[0].flags, doc.pages[0].signals))
                if wanted:
                    engine.recognize_line_batch.assert_called_once()
                    self.assertEqual(len(engine.recognize_line_batch.call_args.args[0]), 6)
                self.assertEqual(doc.text.count("בדיקה, AX-17"), 6 if wanted else 0)
                self.assertEqual(doc.options["ocr"].get("boundary_punctuation", False), asked)
                self.assertEqual(heocr.validate(doc.to_dict()), [])
