"""A printed ה needs a visibly detached leg as well as agreement on the surrounding text."""

from io import BytesIO
import unittest
from unittest.mock import Mock, patch

import heocr
from heocr import repairs
from heocr.contract import Block, Line
from heocr.models import LINE_READER
from heocr.ocr.crnn import LineReading
from heocr.ocr.heh import review
from heocr.ocr.tesseract import OcrResult
from tests.synth.printed_heh import sample


def apply(image, row, *, text=None, **kwargs):
    line = Line(text or row.text.replace("ה", "ח"), row.bbox, **kwargs)
    block = Block("text", line.text, lines=[line], ocr={"engine": "crnn"})
    sources = {id(line): row}
    review(image, [block], sources)
    return block


class PrintedHehTest(unittest.TestCase):
    def test_letter_position_is_rtl_and_only_the_disputed_letter_changes(self):
        for word in ("החול", "זהוב", "ורודה"):
            with self.subTest(word=word):
                image, row = sample(word=word)
                block = apply(image, row)
                self.assertEqual(block.text, row.text)
                self.assertEqual(block.lines[0].text, row.text)
                self.assertEqual(block.repairs, [
                    {"rule": "ocr_detached_heh", "from": "ח", "to": "ה", "count": 1},
                ])
                self.assertEqual(review(image, [block], {id(block.lines[0]): row}), 0)

    def test_keep_connected_het_and_faint_bridges_even_when_page_ocr_says_heh(self):
        for options in (dict(bridge=0), dict(bridge=150), dict(gap=1), dict(merge=True),
                        dict(dots=True), dict(contrast=195)):
            with self.subTest(options=options):
                image, row = sample(**options)
                block = apply(image, row)
                self.assertEqual(block.text, repairs.OCR_DETACHED_HEH.example[0])
                self.assertFalse(block.repairs)

    def test_require_independent_unambiguous_aligned_readings(self):
        image, row = sample()
        for text in ("כתם חחול", "צבע חחול!", "צבע חחל", "צבע חחוּל", "צבע חחולים", row.text):
            self.assertFalse(apply(image, row, text=text).repairs)
        for attribute, value in (("confidence", 70), ("unconfirmed", True), ("inserted", True)):
            image, row = sample()
            setattr(row.words[1], attribute, value)
            self.assertFalse(apply(image, row).repairs)
        self.assertFalse(apply(*sample(word="הזהב")).repairs)
        self.assertFalse(apply(*sample(), direction="ltr").repairs)
        self.assertFalse(apply(*sample(), _inserted=True).repairs)
        self.assertFalse(apply(*sample(), number_boxes=[{"start": 4, "end": 6}]).repairs)
        image, row = sample()
        row.words[1].text = "חחול"
        self.assertFalse(apply(image, row).repairs)

    def test_do_not_change_two_disputes_or_an_unanchored_word(self):
        image, row = sample()
        row.words.extend(row.words[:])
        self.assertFalse(apply(image, row, text="צבע חחול צבע חחול").repairs)
        image, row = sample()
        row.words[0].inserted = True
        self.assertFalse(apply(image, row).repairs)
        image, row = sample()
        row.words[1].text = "חחול"
        self.assertFalse(apply(image, row, text="צבע החול").repairs)

    def test_keep_scores_for_unchanged_words_only(self):
        raw, _ = repairs.OCR_DETACHED_HEH.example
        scores = [{"start": 0, "end": 3}, {"start": 4, "end": len(raw)}]
        block = apply(*sample(), words=scores, _word_source=raw)
        self.assertEqual(block.lines[0].words, scores[:1])

    def test_extract_uses_existing_pixels_and_respects_repairs_off(self):
        raw, correct = repairs.OCR_DETACHED_HEH.example
        for enabled in (True, False):
            image, row = sample()
            buf = BytesIO()
            image.save(buf, "PNG", dpi=(192, 192))
            engine = Mock(lang="heocr_modern_measured", route=None, version="fixture", psm=3)
            engine.recognize.return_value = OcrResult([row])
            reader = Mock(sha256=LINE_READER.sha256, alphabet=tuple(correct), version="fixture", settles_words=False)
            reader.read_many.return_value = [LineReading(raw)]
            with (patch("heocr.pdf.reader.engine_for", return_value=engine),
                  patch("heocr.ocr.crnn.line_reader_for", return_value=reader),
                  patch("heocr.pdf.reader._taken_by_camera", return_value=False),
                  patch("heocr.pdf.reader.short_for_ink", return_value=(False, 0))):
                doc = heocr.extract(buf.getvalue(), repairs=enabled, check_numbers=False,
                                    ocr_try_turns=False, ocr_recover_lines=False)
            self.assertEqual(doc.text.strip(), correct if enabled else raw)
            self.assertEqual(doc.pages[0].signals.get("ocr_detached_heh", 0), int(enabled))
            self.assertEqual(heocr.validate(doc.to_dict()), [])
            engine.recognize_line_batch.assert_not_called()


class RepeatedInitialTest(unittest.TestCase):
    def paragraph(self, *, bridge=None, confidence=90, witness_bridge=None):
        from PIL import Image

        image = Image.new("L", (960, 260), 255)
        lines, sources = [], {}
        for i, (dx, dy) in enumerate(((0, 0), (460, 0), (0, 60))):
            tile, row = sample(word="הבית", bridge=bridge if i == 2 else witness_bridge)
            image.paste(tile.crop((0, 70, 460, 130)), (dx, dy + 70))
            for box in [row.bbox] + [word.bbox for word in row.words]:
                box[:] = [value + move for value, move in zip(box, (dx, dy, dx, dy))]
            if i == 2:
                row.words[-1].text = "תבית"
                row.words[-1].confidence = confidence
                row.text = "צבע תבית"
            line = Line(row.text, row.bbox)
            sources[id(line)] = row
            lines.append(line)
        block = Block("text", "\n".join(line.text for line in lines), lines=lines, ocr={"engine": "crnn"})
        return image, block, sources

    def test_repeated_initial_and_repair_record(self):
        image, block, sources = self.paragraph()
        self.assertEqual(review(image, [block], sources), 1)
        self.assertEqual(block.text, "צבע הבית\n" * 2 + "צבע הבית")
        self.assertEqual(sources[id(block.lines[-1])].text, "צבע תבית")
        self.assertEqual(block.repairs, [{"rule": "ocr_detached_heh", "from": "ת", "to": "ה", "count": 1}])
        self.assertEqual(review(image, [block], sources), 0)

    def test_connected_tav_faint_bridge_and_confident_reading_stay(self):
        for options in (dict(bridge=0), dict(bridge=145), dict(witness_bridge=0), dict(confidence=96)):
            with self.subTest(options=options):
                image, block, sources = self.paragraph(**options)
                self.assertEqual(review(image, [block], sources), 0)
                self.assertTrue(block.text.endswith("תבית"))

    def test_require_two_independent_witnesses_and_an_aligned_target(self):
        for case in ("one", "duplicate", "weak", "different size", "missing", "verified", "inserted"):
            with self.subTest(case=case):
                image, block, sources = self.paragraph()
                a, b, target = block.lines
                first, second, word = (sources[id(line)].words[-1] for line in block.lines)
                if case == "one":
                    second.text = "הדלת"
                elif case == "duplicate":
                    second.bbox = first.bbox
                elif case == "weak":
                    first.confidence = second.confidence = 50
                elif case == "different size":
                    second.bbox[2] += 20
                elif case == "missing":
                    sources[id(target)].words.pop(0)
                elif case == "verified":
                    target._scan_verified = True
                else:
                    word.inserted = True
                self.assertEqual(review(image, [block], sources), 0)
                self.assertFalse(block.repairs)
