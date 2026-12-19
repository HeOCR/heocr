"""Synthetic Hebrew abbreviations and quoted phrases on one printed sheet."""

import unittest

from PIL import Image, ImageDraw

from heocr.contract import Block, Line
from heocr.ocr.slanted_quotes import review
from heocr.ocr.tesseract import OcrLine, OcrWord


class SlantedQuotesTest(unittest.TestCase):
    def setUp(self):
        self.image = Image.new("L", (360, 360), 255)
        self.draw = ImageDraw.Draw(self.image)
        self.blocks = []
        self.sources = {}

    def row(self, text, y, *, slopes=(4, 4), confidence=45, stroke=14):
        words = []
        for index, token in enumerate(text.split()):
            x = 255 - 100 * index
            box = [x, y, x + 80, y + 30]
            words.append(OcrWord(token, box, confidence))
            self.draw.rectangle((x + 24, y, x + 56, y + 29), fill=0)
            if not token.startswith('"'):
                self.draw.rectangle((x + 64, y, x + 79, y + 29), fill=0)
            if not token.endswith('"'):
                self.draw.rectangle((x, y, x + 10, y + 29), fill=0)
            offset = 60 if token.startswith('"') else 0 if token.endswith('"') else 13
            if offset == 13:
                self.draw.rectangle((x + 24, y, x + 35, y + 29), fill=255)
            for dx in (0, 10):
                left = x + offset + dx
                self.draw.line((left + slopes[index] + 1, y + 2, left + 1, y + stroke + 1), fill=0, width=3)
        bbox = [words[-1].bbox[0], y, 335, y + 30]
        line = Line(text, bbox)
        self.sources[id(line)] = OcrLine(text, bbox, words=words)
        self.blocks.append(Block("text", text, lines=[line], ocr={"engine": "crnn"}))
        return line

    def run_review(self):
        return review(self.image, self.blocks, self.sources)

    def test_match_one_abbreviation_and_both_edges_without_changing_boxes(self):
        phrase = self.row('"שביל ירוק"', 20)
        line = self.row('תנ״ך בי"ס', 75)
        self.assertEqual(self.run_review(), 3)
        self.assertEqual(line.text, "תנ״ך בי״ס")
        self.assertEqual(phrase.text, "״שביל ירוק״")
        self.assertEqual(self.blocks[0].text, phrase.text)
        self.assertEqual(self.sources[id(phrase)].text, '"שביל ירוק"')
        self.assertEqual(self.blocks[0].repairs, [
            {"rule": "ocr_slanted_quotes", "from": '"', "to": "״", "count": 2}])
        self.assertEqual(self.run_review(), 0)

    def test_upright_marks_and_lone_sloping_end_stay_typed(self):
        self.row("תנ״ך", 10)
        self.row('"שביל ירוק"', 55, slopes=(4, 0))
        self.row('בי"ס', 100, slopes=(0,))
        self.row('בי"ס', 145, slopes=(-3,))
        self.assertEqual(self.run_review(), 0)

    def test_keep_confident_typed_agreement_even_with_slanted_ink(self):
        self.row("תנ״ך", 10)
        line = self.row('בי"ס', 55, confidence=96)
        self.assertEqual(self.run_review(), 0)
        self.sources[id(line)].words[0].text = "בייס"
        self.assertEqual(self.run_review(), 1)
        self.assertEqual(line.text, "בי״ס")

    def test_require_local_witness_and_matching_size(self):
        self.row('בי"ס', 20)
        self.assertEqual(self.run_review(), 0)
        self.row("תנ״ך", 300)
        self.row("תנ״ך", 75, stroke=18)
        self.assertEqual(self.run_review(), 0)

    def test_ambiguous_geometry_and_protected_spans(self):
        self.row("תנ״ך", 10)
        self.row('"שביל ירוק"', 50, confidence=95)
        inserted = self.row('בי"ס', 95)
        self.sources[id(inserted)].words[0].inserted = True
        number = self.row('בי"ס', 140)
        number.number_boxes = [{"start": 0, "end": 4}]
        wrong = self.row('"שביל ירוק"', 175)
        self.sources[id(wrong)].words.reverse()
        self.assertEqual(self.run_review(), 0)


class GereshTest(unittest.TestCase):
    def make_line(self):
        self.image = Image.new("L", (160, 70), 255)
        self.draw = ImageDraw.Draw(self.image)
        for x in (29, 54):
            self.draw.rectangle((x, 10, x + 20, 49), outline=0, width=4)
        self.line = Line("אגורה יח'", [10, 10, 150, 50])
        self.block = Block("text", self.line.text, lines=[self.line], ocr={"engine": "crnn"})
        self.word = OcrWord("יח", [10, 10, 75, 50], 52)
        self.source = OcrLine("אגורה יח", self.line.bbox,
                              words=[OcrWord("אגורה", [90, 10, 150, 50], 96), self.word])

    def check_mark(self, shift=6, level=0, top=12):
        self.draw.line((14 + shift, top, 14, top + 17), fill=level, width=5)
        return review(self.image, [self.block], {id(self.line): self.source})

    def test_restore_slanted_mark_and_preserve_the_word_reading(self):
        self.make_line()
        self.assertEqual(self.check_mark(), 1)
        self.assertEqual(self.block.text, "אגורה יח׳")
        self.assertEqual(self.line.text, self.block.text)
        self.assertEqual(self.word.text, "יח")
        self.assertEqual(self.block.repairs, [
            {"rule": "ocr_slanted_quotes", "from": "'", "to": "׳", "count": 1}])
        self.assertEqual(self.check_mark(), 0)

    def test_preserve_straight_reversed_low_or_faint_strokes(self):
        for options in (dict(shift=0), dict(shift=-3), dict(top=28), dict(level=140)):
            with self.subTest(options=options):
                self.make_line()
                self.assertEqual(self.check_mark(**options), 0)
                self.assertEqual(self.block.text, "אגורה יח'")

    def test_only_a_missing_mark_in_a_weak_aligned_word(self):
        for case in ("typed", "protected", "different", "confident", "inserted", "double"):
            with self.subTest(case=case):
                self.make_line()
                if case == "typed":
                    self.word.text += "'"
                elif case == "protected":
                    self.line.number_boxes = [{"start": 6, "end": 9}]
                elif case == "different":
                    self.word.text = "יד"
                elif case == "confident":
                    self.word.confidence = 96
                elif case == "inserted":
                    self.word.inserted = True
                else:
                    self.line.text = self.block.text = "'אגורה יח'"
                self.assertEqual(self.check_mark(), 0)
                self.assertFalse(self.block.repairs)

    def test_reject_a_second_stroke_or_a_faint_join_to_the_letter(self):
        for case in ("extra", "faint join", "broken"):
            with self.subTest(case=case):
                self.make_line()
                self.draw.line((20, 12, 14, 29), fill=0, width=5)
                if case == "extra":
                    self.draw.line((26, 12, 26, 29), fill=0)
                elif case == "faint join":
                    self.draw.line((17, 20, 31, 20), fill=140)
                else:
                    self.draw.line((10, 20, 24, 20), fill=255)
                self.assertEqual(review(self.image, [self.block], {id(self.line): self.source}), 0)
                self.assertFalse(self.block.repairs)


class NearbyGereshTest(unittest.TestCase):
    def sample(self, *, reference="ג׳ל", shift=3, distance=50, height=14, protected=False):
        image = Image.new("L", (180, 320), 255)
        draw = ImageDraw.Draw(image)
        lines, sources = [], {}
        for y, text, x, rise, length in ((10, reference, 45, 3, 14), (10 + distance, "עמ'", 21, shift, height)):
            for left in (60, 14 if y == 10 else 36):
                draw.rectangle((left, y, left + 17, y + 39), fill=0)
            draw.line((x + rise, y + 2, x, y + length + 1), width=5, fill=0)
            box = [8, y, 78, y + 40]
            token = text.replace("׳", "'")
            lines.append(Line(text, box))
            sources[id(lines[-1])] = OcrLine(token, box, words=[OcrWord(token, box, 93)])
        if protected:
            lines[-1].number_boxes = [{"start": 0, "end": 3}]
        block = Block("text", "\n".join(l.text for l in lines), ocr={"engine": "crnn"}, lines=lines)
        return image, [block], sources

    def test_match_internal_geresh_without_editing_reference_or_source(self):
        image, blocks, sources = self.sample()
        self.assertEqual(review(image, blocks, sources), 1)
        self.assertEqual(blocks[0].text, "ג׳ל\nעמ׳")
        self.assertEqual(sources[id(blocks[0].lines[1])].words[0].text, "עמ'")
        self.assertEqual(blocks[0].repairs, [
            {"rule": "ocr_slanted_quotes", "from": "'", "to": "׳", "count": 1}])
        self.assertEqual(review(image, blocks, sources), 0)

    def test_require_matching_nearby_ink_and_unprotected_text(self):
        for options in (dict(reference="ג'ל"), dict(shift=0), dict(shift=-3), dict(distance=220),
                        dict(height=9), dict(protected=True)):
            with self.subTest(options=options):
                self.assertEqual(review(*self.sample(**options)), 0)

    def test_reject_uncertain_witness_and_mismatched_page_reading(self):
        for index in (0, 1):
            image, blocks, sources = self.sample()
            word = sources[id(blocks[0].lines[index])].words[0]
            word.confidence = 55
            self.assertEqual(review(image, blocks, sources), 0)
            word.confidence = 93
            word.text = "אב'"
            self.assertEqual(review(image, blocks, sources), 0)

    def test_do_not_use_a_witness_across_an_intervening_line_or_block(self):
        image, blocks, sources = self.sample()
        first, second = blocks[0].lines
        middle = Line("שורה", [8, 51, 78, 59])
        blocks[0].lines.insert(1, middle)
        blocks[0].text = "\n".join(line.text for line in blocks[0].lines)
        self.assertEqual(review(image, blocks, sources), 0)
        separate = [Block("text", line.text, ocr={"engine": "crnn"}, lines=[line])
                    for line in (first, second)]
        self.assertEqual(review(image, separate, sources), 0)


class SameLineGershayimTest(unittest.TestCase):
    def sample(self, *, reference="ג׳ל", taper=True, second=True, gap=4, level=0, height=14):
        image = Image.new("L", (300, 70), 255)
        draw = ImageDraw.Draw(image)
        for left in (14, 60, 164, 210):
            draw.rectangle((left, 20, left + 17, 49), fill=0)
        draw.line((195, 12, 194, 25), width=5, fill=0)
        for x in ([36, 41 + gap] if second else [36]):
            draw.rectangle((x, 12, x + 4, 11 + height), fill=level)
            if taper:
                draw.rectangle((x + 1, 12 + height, x + 3, 12 + height), fill=level)
        words = [OcrWord(reference.replace("׳", "'"), [158, 10, 228, 50], 94),
                 OcrWord("42", [95, 10, 130, 50], 96), OcrWord('ק"מ', [8, 10, 78, 50], 92)]
        digits = (("42", 96, words[1].bbox),)
        line = Line(reference + ' 42 ק"מ', [8, 10, 228, 50], _scan_verified=True, _scan_digits=digits,
                    number_boxes=[{"start": 4, "end": 6}])
        block = Block("text", line.text, ocr={"engine": "crnn"}, lines=[line])
        return image, [block], {id(line): OcrLine(" ".join(w.text for w in words), line.bbox, words=words)}

    def test_restore_pair_preserving_numeric_evidence_and_offsets(self):
        image, blocks, sources = self.sample()
        line = blocks[0].lines[0]
        digits = line._scan_digits
        self.assertEqual(review(image, blocks, sources), 1)
        self.assertEqual(line.text, "ג׳ל 42 ק״מ")
        self.assertEqual(blocks[0].text, line.text)
        self.assertEqual(blocks[0].repairs, [
            {"rule": "ocr_slanted_quotes", "from": '"', "to": "״", "count": 1}])
        self.assertEqual(line.number_boxes, [{"start": 4, "end": 6}])
        self.assertTrue(line._scan_verified)
        self.assertEqual(line._scan_digits, digits)
        self.assertEqual(sources[id(line)].words[-1].text, 'ק"מ')
        self.assertEqual(review(image, blocks, sources), 0)

    def test_require_two_matching_strokes_and_an_internal_geresh(self):
        for options in (dict(reference="ג'ל"), dict(taper=False), dict(second=False),
                        dict(gap=10), dict(level=120), dict(height=8)):
            with self.subTest(options=options):
                self.assertEqual(review(*self.sample(**options)), 0)

    def test_require_agreement_and_preserve_existing_annotations(self):
        for case in ("inserted", "low confidence", "other letters", "positioned", "number", "short flank"):
            with self.subTest(case=case):
                image, blocks, sources = self.sample()
                line = blocks[0].lines[0]
                word = sources[id(line)].words[-1]
                if case == "inserted":
                    word.inserted = True
                elif case == "low confidence":
                    word.confidence = 40
                elif case == "other letters":
                    word.text = 'ס"מ'
                elif case == "positioned":
                    line.words = [{"start": 7, "end": 10}]
                elif case == "number":
                    line.number_boxes = [{"start": 7, "end": 10}]
                else:
                    ImageDraw.Draw(image).rectangle((14, 32, 31, 50), fill=255)
                self.assertEqual(review(image, blocks, sources), 0)
                self.assertFalse(blocks[0].repairs)
