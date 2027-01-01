"""The font draws distinct letters, but a PDF maps some of those letters to spaces."""

import unittest
from unittest.mock import patch

import heocr
from heocr.contract import Block, Line, Page
from heocr.pdf import reader
from tests.synth.truetype_digits import digit_pdf


def sample(*, broken="אבג", same=False, invisible=False, extra=()):
    # Interleave good and bad letters. PDFium coalesces adjacent spaces.
    letters = {ch: i for i, ch in enumerate("אבגד", 1)}
    mapping = {gid: " " if ch in broken else ch for ch, gid in letters.items()}
    return digit_pdf(["דאדבדגד דאדבדגד", "789", *extra], glyphs=letters, tounicode=mapping,
                     same_size={"2": "1"} if same else None, hebrew=True, invisible=invisible)


class SpaceLettersTest(unittest.TestCase):
    def read_picture(self, reading):
        def read(doc, index, page, width, height, kind, signals, text, flags):
            doc.blocks.append(Block("text", reading, page=index, source="ocr"))
            doc.pages.append(Page(index, width, height, kind, "ocr", signals, {"chars_ocr": len(reading)}, flags))

        with patch.object(reader, "engine_for", return_value=object()), patch.object(reader, "_ocr_over_layer", read):
            return heocr.extract(sample())

    def test_damaged_words_send_the_page_to_the_broken_mapping_route(self):
        doc = self.read_picture("דאדבדגד דאדבדגד 789")
        self.assertEqual(doc.pages[0].page_class, "T3")
        self.assertEqual(doc.pages[0].signals["letters_mapped_to_spaces"], 6)
        self.assertIn("text_layer_whitespace_draws_ink", doc.pages[0].flags)
        self.assertIn("דאדבדגד דאדבדגד", doc.text)
        self.assertFalse(doc.unread)

    def test_number_disagreement_is_reported_without_quoting_either_number(self):
        doc = self.read_picture("דאדבדגד דאדבדגד 780")
        notice, = doc.unread
        self.assertEqual(notice.reason, "ocr_number_disagreement")
        self.assertNotIn("789", notice.detail)
        self.assertNotIn("780", notice.detail)

    def test_a_poor_reread_leaves_the_readable_part_and_one_warning(self):
        doc = self.read_picture("דאדבדגד דא")
        self.assertEqual(len(doc.pages), 1)
        self.assertEqual(doc.pages[0].route, "text_layer")
        self.assertIn("789", doc.text)
        self.assertFalse(any(b.source == "ocr" for b in doc.blocks))
        self.assertEqual([u.reason for u in doc.unread], ["text_layer_whitespace_draws_ink"])

    def test_disabled_ocr_keeps_the_readable_layer_and_warns(self):
        doc = heocr.extract(sample(), ocr=False)
        self.assertIn("789", doc.text)
        self.assertEqual(doc.pages[0].route, "text_layer")
        self.assertEqual([u.reason for u in doc.unread], ["text_layer_whitespace_draws_ink"])
        self.assertEqual(heocr.validate(doc.to_dict()), [])

    def test_sparse_loss_warns_without_replacing_the_page(self):
        with patch.object(reader, "engine_for", return_value=object()), patch.object(reader, "_ocr_over_layer") as route:
            doc = heocr.extract(sample(extra=["דדדד דדדד דדדד"] * 6))
        route.assert_not_called()
        self.assertIn("789", doc.text)
        self.assertIn("text_layer_whitespace_draws_ink", doc.pages[0].flags)

    def test_blank_spaces_skip_shape_analysis_even_before_late_damage(self):
        from heocr.pdf import fontdigits

        blanks = ["ד ד ד ד ד ד ד ד"] * 12
        letters = {ch: i for i, ch in enumerate("אבגד", 1)}
        mapping = {1: " ", 2: " ", 3: " ", 4: "ד"}
        with patch.object(fontdigits, "char_shape", wraps=fontdigits.char_shape) as shape:
            for lines, expected in [(blanks, 0), (blanks + ["דאדבדגד"], 3)]:
                shape.reset_mock()
                body = digit_pdf(lines, glyphs=letters, tounicode=mapping, hebrew=True)
                page = heocr.extract(body, ocr=False).pages[0]
                self.assertEqual(page.signals.get("letters_mapped_to_spaces", 0), expected)
                self.assertEqual(shape.call_count, expected)

    def test_no_alarm_for_hidden_ambiguous_or_ordinary_spaces(self):
        for body in (sample(invisible=True), sample(same=True), sample(broken="א"), sample(broken="")):
            doc = heocr.extract(body, ocr=False)
            self.assertNotIn("letters_mapped_to_spaces", doc.pages[0].signals)
            self.assertNotIn("text_layer_whitespace_draws_ink", doc.pages[0].flags)

    def test_matching_number_keeps_ocr_wording_and_clears_disagreement(self):
        def read(doc, index, page, width, height, kind, signals, text, flags):
            digits = [a for a in text.atoms if a.text.isdigit()]
            box = [min(a.x0 for a in digits), min(a.y0 for a in digits),
                   max(a.x1 for a in digits), max(a.y1 for a in digits)]
            words = "דאדבדגד דאדבדגד "
            line = Line(words + "780.", box, number_boxes=[
                {"start": len(words), "end": len(words) + 3, "text": "780", "bbox": box}])
            doc.blocks.append(Block("text", line.text, page=index, lines=[line], source="ocr", ocr={"status": "unverified"}))
            doc.pages.append(Page(index, width, height, kind, "ocr", signals, {"chars_ocr": 17}, flags))

        with patch.object(reader, "engine_for", return_value=object()), patch.object(reader, "_ocr_over_layer", read):
            doc = heocr.extract(sample())
            raw = heocr.extract(sample(), repairs=False)
        self.assertEqual(doc.blocks[0].text, "דאדבדגד דאדבדגד 789.")
        self.assertEqual(doc.blocks[0].lines[0].text, doc.blocks[0].text)
        self.assertEqual(doc.blocks[0].repairs[0]["rule"], "ocr_layer_figures")
        self.assertFalse(doc.unread)
        self.assertEqual(heocr.validate(doc.to_dict()), [])
        self.assertIn("780", raw.text)
        self.assertEqual([u.reason for u in raw.unread], ["ocr_number_disagreement"])


class FigurePositionsTest(unittest.TestCase):
    @staticmethod
    def run_at(value, x=10):
        return [reader.Atom(ch, x + i * 5, 10, x + i * 5 + 5, 20, 10, i) for i, ch in enumerate(value)]

    @staticmethod
    def line_at(text, *places):
        boxes = []
        pos = 0
        for token, left, right in places:
            start = text.index(token, pos)
            pos = start + len(token)
            boxes.append(dict(start=start, end=pos, text=token, bbox=[left, 11, right, 19]))
        line = Line(text, [0, 10, 200, 20], number_boxes=boxes)
        return Block("text", text, lines=[line], source="ocr")

    def test_split_number_and_longer_postcode_with_independent_copies(self):
        from heocr.pdf.layerfigures import retain

        left = self.line_at("סימן 456 8-3 מיקוד 012345 סוף 44", ("456", 30, 45), ("8-3", 15, 29),
                            ("012345", 55, 85), ("44", 90, 100))
        right = self.line_at("סימן 78-3456 מיקוד 12345", ("78-3456", 101, 136), ("12345", 150, 175))
        runs = [self.run_at("78-3456"), self.run_at("12345", 60), self.run_at("78-3456", 101),
                self.run_at("12345", 150), self.run_at("44", 90)]
        self.assertEqual(retain([left, right], runs), (2, 0))
        self.assertEqual(left.text, "סימן 78-3456 מיקוד 12345 סוף 44")
        self.assertEqual(right.text, "סימן 78-3456 מיקוד 12345")
        line, = left.lines
        self.assertEqual([b["text"] for b in line.to_dict()["number_boxes"]], ["78-3456", "12345", "44"])

    def test_two_amounts_take_their_own_glyphs_in_ocr_order(self):
        from heocr.pdf.layerfigures import retain

        block = self.line_at("כאן 12.30 ושם 12.80", ("12.30", 60, 85), ("12.80", 10, 35))
        runs = [self.run_at("12.30"), self.run_at("12.80", 60)]
        self.assertEqual(retain([block], runs), (2, 0))
        self.assertEqual(block.text, "כאן 12.80 ושם 12.30")
        self.assertEqual(block.lines[0].text, block.text)

    def test_label_box_includes_the_stop_but_a_wide_inline_digit_is_ambiguous(self):
        from heocr.pdf.layerfigures import retain

        label = self.line_at("2. סעיף", ("2", 7, 15))
        inline = self.line_at("סכום 2. סוף", ("2", 27, 35))
        self.assertEqual(retain([label, inline], [self.run_at("3"), self.run_at("3", 30)]), (1, 0))
        self.assertEqual(label.text, "3. סעיף")
        self.assertEqual(inline.text, "סכום 2. סוף")

    def test_no_insertion_or_competing_claims_or_unconfirmed_extension(self):
        from heocr.pdf.layerfigures import retain

        for words, layers in [
            ([], ["123"]), ([("120", 55, 70)], ["123"]), ([("120", 10, 25)], ["123", "124"]),
            ([("120", 10, 25), ("128", 10, 25)], ["123"]), ([("1234", 15, 35)], ["01234"]),
            ([("12", 10, 20), ("34", 20, 30)], ["1234"]), ([("12.30", 10, 35)], ["12,30"]),
            ([("-123", 10, 25)], ["128"]), ([("12.30", 10, 35)], ["1.230"]),
        ]:
            with self.subTest(words=words, layers=layers):
                original = "דוגמה " + " ".join(w for w, _, _ in words)
                block = self.line_at(original, *words)
                self.assertEqual(retain([block], [self.run_at(v) for v in layers]), (0, 0))
                self.assertEqual(block.text, original)
                self.assertFalse(block.repairs)
