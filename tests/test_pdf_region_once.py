import unittest

from heocr.contract import Block
from heocr.pdf.reader import _one_region_copy


def reading(y, source="ocr", text="מרכז המידע", page=0):
    return Block("text", text=text, bbox=[10, y, 152, y + 15], page=page, source=source,
                 flags=["from_image_region"] if source == "ocr" else [])


class RegionOnceTest(unittest.TestCase):
    def test_native_wins_even_if_placed_after_the_crop(self):
        native = reading(50, "text_layer")
        blocks = [reading(50.2), reading(90), native]
        _one_region_copy(blocks, 0, {"chars_ocr": 20})
        self.assertEqual(len(blocks), 2)
        self.assertIs(blocks[1], native)
        self.assertEqual(blocks[0].bbox[1], 90)

    def test_only_whitespace_can_differ_and_both_boxes_must_match(self):
        blocks = [reading(64, page=0), reading(64, page=1), reading(64, text="מרכז\nהמידע", page=1),
                  reading(65.5, page=1), reading(64, text="מרכז המידע.", page=1)]
        counts = {"chars_ocr": 60}
        _one_region_copy(blocks, 1, counts)
        self.assertEqual([b.page for b in blocks], [0, 1, 1, 1])
        self.assertEqual(counts["image_region_duplicates"], 1)
        self.assertEqual(counts["chars_ocr"], 51)
