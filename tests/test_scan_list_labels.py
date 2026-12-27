"""Only independently confirmed digits belong beside an RTL list."""

import unittest

from heocr.ocr.tesseract import OcrUnavailable
from heocr.pdf.ocrspots import into_rows, recover
from tests.synth.scan_list_labels import list_page
from tests.test_ocr_spots import Reader


class Numbers(Reader):
    """The normal reading includes the dot. A second batch gets only digits."""

    def __init__(self, original=(("4", 52), ("4", 56)), retry=(("4", 88), ("4", 93))):
        super().__init__(*original)
        self.retry = retry

    def recognize_batch(self, images, dpi, *, psm):
        if self.batches:
            if self.retry is None:
                raise OcrUnavailable("synthetic failure")
            self.said = self.retry
        return super().recognize_batch(images, dpi, psm=psm)

    def recognize(self, *args, **kwargs):
        raise OcrUnavailable("synthetic failure")


def scan(numbers, *, votes=((".4", 88), (".4", 79)), rtl=True,
         lang="heocr_modern_measured", stop=lambda: False, table=False, in_column=False, **options):
    page, original = list_page(**options)
    engine = Reader(*votes)
    engine.lang = lang
    return recover(engine, lambda: numbers, page, original, rtl=rtl, stop=stop,
                   whole={id(original.lines[2])} if table else (), in_column=in_column)


class ScanListLabelTest(unittest.TestCase):
    def test_dot_and_digit_are_read_in_logical_order_at_the_start_of_the_row(self):
        numbers = Numbers()
        got = scan(numbers)
        self.assertEqual(got.added, ["4."])
        self.assertEqual(got.unread, [])
        self.assertEqual(numbers.batches, [(2, 7), (2, 7)])
        rows = into_rows(got.result.lines, got.rows)
        self.assertEqual(len(rows), 6)
        self.assertEqual(rows[2].text, "4. לצבוע")
        self.assertEqual(rows[2].words[0].text, "4.")
        self.assertGreater(rows[2].words[0].bbox[0], rows[2].words[1].bbox[2])
        self.assertEqual(rows[3].text, "5. לטאטא")

    def test_already_settled_detached_label_can_confirm_a_neighbour(self):
        votes = ((".4", 88), (".4", 79), (".5", 96), (".5", 96))
        numbers = Numbers(original=(("4", 52), ("4", 56), ("5", 92), ("5", 93)))
        got = scan(numbers, detached=True, votes=votes)
        self.assertEqual(got.added, ["4.", ".5"])
        self.assertEqual(got.unread, [])
        self.assertEqual(numbers.batches, [(4, 7), (2, 7)])

    def test_two_unsettled_numbers_cannot_confirm_each_other(self):
        votes = ((".4", 88), (".4", 79), (".5", 79), (".5", 79))
        numbers = Numbers(original=(("4", 52), ("4", 56), ("5", 52), ("5", 56)))
        got = scan(numbers, detached=True, votes=votes)
        self.assertFalse(got.added)
        self.assertEqual(len(got.unread), 2)
        self.assertEqual(numbers.batches, [(4, 7)])

    def test_number_model_must_confirm_the_isolated_digit_at_both_sizes(self):
        for retry in ((("7", 98), ("7", 98)), (("4", 97), ("7", 96)), (("4", 60), ("4", 95)), None):
            with self.subTest(retry=retry):
                got = scan(Numbers(retry=retry))
                self.assertFalse(got.added)
                self.assertEqual(len(got.unread), 1)

    def test_no_guess_from_sequence_or_from_a_conflicting_reading(self):
        for options in (dict(anchor=None), dict(anchor="6."), dict(offset=35), dict(body="43"),
                        dict(dot=False), dict(high=True), dict(table=True), dict(rtl=False), dict(lang="heb"),
                        dict(votes=((".4", 85), (".3", 90))), dict(votes=(("4", 89), ("4", 89)))):
            with self.subTest(options=options):
                numbers = Numbers()
                self.assertFalse(scan(numbers, **options).added)
                self.assertLessEqual(len(numbers.batches), 1)
        conflict = Numbers(original=(("8", 53), ("4", 65)))
        self.assertFalse(scan(conflict).added)
        self.assertEqual(len(conflict.batches), 1)
        self.assertFalse(scan(None).added)

    def test_in_a_column_by_itself_a_number_stands_anywhere_and_before_a_date(self):
        for options in (dict(width=1400), dict(body="4.10.2011"), dict(width=1400, body="4.10.2011")):
            with self.subTest(options=options):
                self.assertFalse(scan(Numbers(), **options).added)
                got = scan(Numbers(), in_column=True, **options)
                self.assertEqual(got.added, ["4."])
                self.assertEqual(got.unread, [])

    def test_in_a_column_by_itself_the_evidence_is_the_same(self):
        for options in (dict(anchor=None), dict(anchor="6."), dict(offset=35), dict(dot=False), dict(high=True),
                        dict(votes=((".4", 85), (".3", 90)))):
            with self.subTest(options=options):
                self.assertFalse(scan(Numbers(), in_column=True, width=1400, body="4.10.2011", **options).added)
        self.assertFalse(scan(Numbers(original=(("8", 53), ("4", 65))), in_column=True).added)
        self.assertFalse(scan(Numbers(retry=(("7", 98), ("7", 98))), in_column=True).added)

    def test_time_limit_before_or_after_retry_leaves_the_marker_unread(self):
        for times, batches in (((False, True), 1), ((False, False, True), 2)):
            numbers = Numbers()
            got = scan(numbers, stop=iter(times).__next__)
            self.assertEqual(len(numbers.batches), batches)
            self.assertFalse(got.added)
            self.assertEqual(len(got.unread), 1)
