"""The photo-pieces gate is the pointed model's own; every other model keeps the shipped one."""
import unittest
from types import SimpleNamespace

from heocr.pdf import reader


class PointedPiecesGateTest(unittest.TestCase):
    def test_pointed_model_has_its_own_gate(self):
        doc = SimpleNamespace(_ocr_settings={"model": "heocr_pointed"})
        self.assertEqual(reader._pieces_gate(doc), (reader.POINTED_PIECES_MIN_CONFIDENCE, reader.POINTED_PIECES_AGAINST))
        self.assertLess(reader.POINTED_PIECES_MIN_CONFIDENCE, reader.PIECES_MIN_CONFIDENCE)
        self.assertGreater(reader.POINTED_PIECES_AGAINST, reader.PIECES_AGAINST)

    def test_other_models_keep_the_shipped_gate(self):
        for settings in (None, {}, {"model": "heocr_modern_measured"}, {"model": "auto"}):
            doc = SimpleNamespace(_ocr_settings=settings)
            self.assertEqual(reader._pieces_gate(doc), (reader.PIECES_MIN_CONFIDENCE, reader.PIECES_AGAINST))


if __name__ == "__main__":
    unittest.main()
