"""An OCR line can contain words from both sides of a law's margin gutter."""

from dataclasses import replace
from pathlib import Path
import unittest
from unittest import mock

import heocr
from heocr.ocr import beside, margin_heads
from heocr.ocr.tesseract import OcrLine, OcrResult, Tesseract
from tests.test_images import encoded
from tests.test_ocr_beside import line, texts
from tests.test_plain_reread import without_plain_reread


CONTINUATION = "נוסח התקנות עומד לעיון באתר המשרד בכל שעה"


def fused(a, b):
    words = a.words + b.words
    return OcrLine(
        a.text + " " + b.text,
        [min(a.bbox[0], b.bbox[0]), min(a.bbox[1], b.bbox[1]), max(a.bbox[2], b.bbox[2]), max(a.bbox[3], b.bbox[3])],
        a.confidences + b.confidences, a.paragraph, words,
    )


def page(headings, *, right=True, gap=24, note_height=14, slant=0, numbered=True):
    source, expected = [], []
    for n, heading in enumerate(headings, 1):
        y = n * 109
        prefix = f"{n}." if numbered else "לפי"
        start = f"{prefix} הרשות תשלח את כל המסמכים אל המבקש"
        body = [line(start, 800, y, str(n)), *[line(CONTINUATION, 800, y + 27 * k, str(n)) for k in (1, 2)]]
        if numbered:
            body[0].words[0].bbox[0] = 787
        if heading:
            note = []
            for k, text in enumerate(heading):
                width = 50 * len(text.split()) - 10
                x = 800 + gap + 90 if right else body[0].bbox[0] - gap - 90 + width
                note.append(line(text, x, y + 23 * k + slant * n, "heading", height=note_height))
            source.append(fused(note[0], body[0]) if right else fused(body[0], note[0]))
            source.extend([*note[1:], *body[1:]])
        else:
            note = []
            source.extend(body)
        expected.extend(note + body if right else body + note)
    return source, expected


class FusedMarginHeadingsTest(unittest.TestCase):
    @without_plain_reread
    def test_scan_reader_keeps_a_split_heading_in_its_own_block(self):
        from PIL import Image, ImageDraw

        source, expected = page([("הגשת בקשה", "בכתב"), None, None])
        image = Image.new("L", (1100, 490), 255)
        draw = ImageDraw.Draw(image)
        for item in source:
            for word in item.words:
                draw.rectangle(word.bbox, fill=0)
        reader = Tesseract([], Path("."), "heb", 3, "tesseract 5", "0" * 64, {"heb": "0" * 64})
        with mock.patch.object(Tesseract, "find", return_value=reader), \
                mock.patch.object(reader, "recognize", return_value=OcrResult(source)) as recognize:
            doc = heocr.extract(encoded(image, "PNG", dpi=(200, 200)), ocr_capture_type="scanner",
                                check_numbers=False, ocr_try_turns=False, ocr_recover_lines=False)
        recognize.assert_called_once()
        self.assertIn("ocr_margin_headings_split", doc.pages[0].flags)
        self.assertEqual([item.text for block in doc.blocks for item in block.lines], texts(expected))
        self.assertEqual(texts(doc.blocks[0].lines), texts(expected[:2]))

    def test_split_fused_right_headings_and_keep_their_other_lines(self):
        source, expected = page([("הגשת בקשה", "בכתב"), None, ("בדיקת מסמכים", "נוספים")])
        separated, count = margin_heads.split(source)
        self.assertEqual(count, 2)
        self.assertEqual(texts(separated), texts(expected))
        self.assertCountEqual([id(w) for l in source for w in l.words], [id(w) for l in separated for w in l.words])

    def test_only_the_continuation_of_a_heading_was_fused(self):
        source, expected = page([("הגשת בקשה", "בכתב"), None, None])
        first, second, opening, body = expected[:4]
        source[:3] = [first, opening, fused(second, body)]
        separated, count = margin_heads.split(source)
        self.assertEqual(count, 1)
        self.assertEqual(texts(separated), texts(expected))

    def test_left_heading_is_separated_for_the_section_orderer(self):
        source, expected = page([("עיון הציבור",), ("סוגי בקשות",), ("הכללים החדשים",)], right=False)
        separated, count = margin_heads.split(source)
        self.assertEqual(count, 3)
        self.assertEqual(texts(beside.in_items(separated)), texts(expected))

    def test_type_size_supports_a_narrower_gutter(self):
        source, _ = page([("הגשת בקשה",), ("עיון הציבור",), ("סוגי בקשות",)], gap=13, slant=1)
        self.assertEqual(margin_heads.split(source)[1], 3)
        source, _ = page([("הגשת בקשה",), ("עיון הציבור",), ("סוגי בקשות",)], gap=13, note_height=20)
        self.assertEqual(margin_heads.split(source)[1], 0)

    def test_price_rows_and_numbered_contract_clauses_are_left_alone(self):
        for notes in ([("סכום 12.75 ₪",), ("תשלום 5.10 ₪",), ("המבקש 7.50 ₪",)],
                      [("4.1",), ("4.2",), ("4.3",)]):
            with self.subTest(notes=notes):
                source, _ = page(notes, right=False)
                self.assertIs(margin_heads.split(source)[0], source)

    def test_protruding_running_text_and_hanging_paragraphs_are_left_alone(self):
        source, _ = page([("לדברי המנהלת",), ("הודיע החוקר",), ("השיב המבקש",)], numbered=False, note_height=20)
        self.assertIs(margin_heads.split(source)[0], source)
        source, _ = page([("לאחר ההחלטה",), ("בפנקס הבקשות",), ("לרשות המקומית",)], gap=7)
        self.assertIs(margin_heads.split(source)[0], source)

    def test_signature_after_the_body_is_left_alone(self):
        source, _ = page([None, None, None])
        source.append(fused(line("חתימת הממונה", 970, 428), line("4. בשם הרשות המקומית", 800, 428)))
        self.assertIs(margin_heads.split(source)[0], source)

    def test_words_and_checked_numbers_are_preserved(self):
        source, _ = page([("הגשת בקשה",), None, ("בדיקת מסמכים",)])
        source[0] = replace(source[0], number_readings=[{"first": "1", "second": "1."}], numbers_replaced=1)
        separated, count = margin_heads.split(source)
        self.assertEqual(count, 2)
        self.assertEqual(separated[0].number_readings, [])
        self.assertEqual(separated[1].number_readings, [{"first": "1", "second": "1."}])
        self.assertEqual(separated[1].numbers_replaced, 1)
        self.assertEqual([v for line in separated for v in line.confidences],
                         [v for line in source for v in line.confidences])


if __name__ == "__main__":
    unittest.main()
