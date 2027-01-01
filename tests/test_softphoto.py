"""A second reading may rescue printed Hebrew, but never on length alone."""
import subprocess
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from heocr.ocr import softphoto
from heocr.pdf import reader

LINE = "הילדים ציירו שמים כחולים וחלון פתוח"
KNOWN = set(LINE.split())


def block(line=LINE, count=10):
    return SimpleNamespace(text="\n".join([line] * count), kind="text", ocr={"mean_confidence": 39},
                           lines=[SimpleNamespace(text=line, bbox=None) for _ in range(count)])


def page():
    return SimpleNamespace(flags=[], signals={}, coverage={})


class SoftPhotoTest(unittest.TestCase):
    def compare(self, *, handwritten=False, model="heocr_modern_measured", turn=None):
        doc = SimpleNamespace(blocks=[], pages=[], unread=[], _photo=True, _handwriting=None,
                              _ocr_settings={"model": model}, options={})

        def pieces(*args, **kwargs):
            doc.blocks.append(block())
            doc.pages.append(page())
            return 39, turn

        def ordinary(*args, **kwargs):
            doc.pages.append(page())

        with (patch.object(reader, "_reads_photos", return_value=True),
              patch.object(reader.routes, "pending", return_value=False),
              patch.object(reader, "time_up", return_value=False),
              patch.object(reader, "_ocr_photo_pieces", pieces),
              patch.object(reader, "_ocr_page_ordinary", ordinary)):
            reader._ocr_page_as_found(doc, 1, None, 400, 500, "T5", {"hw_page_auto": {"handwritten": handwritten}},
                                      None, [], None, turn=None)
        return doc

    def test_whole_reading_with_warning(self):
        with patch.object(softphoto, "_known", return_value=KNOWN):
            doc = self.compare()
        self.assertEqual([b.text for b in doc.blocks], [block().text])
        self.assertEqual(doc.pages[0].flags, ["ocr_short_for_ink"])
        self.assertEqual(doc.pages[0].coverage["status"], "partial")
        self.assertEqual([entry.reason for entry in doc.unread], ["ocr_short_for_ink"])

    def test_leave_handwriting_other_models_and_turns_alone(self):
        with patch.object(softphoto, "_known", return_value=KNOWN) as check:
            self.assertFalse(self.compare(handwritten=True).blocks)
            self.assertTrue(self.compare(model="heocr_pointed").blocks)  # existing lower floor
            self.assertFalse(self.compare(turn=(90, None, None)).blocks)
            check.assert_not_called()

    def test_length_agreement_and_table_before_dictionary(self):
        with patch.object(softphoto, "_known", return_value=KNOWN) as check:
            self.assertFalse(softphoto.fuller([block(count=9)], []))
            self.assertFalse(softphoto.fuller([block()], [block("בית", 15)]))
            self.assertFalse(softphoto.fuller([block()], [block("בית", 5)]))
            self.assertFalse(softphoto.fuller([block()], [SimpleNamespace(kind="table")]))
            check.assert_not_called()

    def test_runs_do_not_cross_lines_or_short_words(self):
        with patch.object(softphoto, "_known", return_value=KNOWN):
            self.assertFalse(softphoto.fuller([block("הילדים ציירו", 40)], []))
            self.assertFalse(softphoto.fuller([block("הילדים ציירו על חלון פתוח", 20)], []))
            self.assertFalse(softphoto.fuller([block(LINE + " זזז זזז זזז", 12)], []))
            self.assertTrue(softphoto.fuller([block()], [block("הילדים", 5)]))

    def test_missing_dictionary_keeps_original(self):
        with patch.object(subprocess, "run", side_effect=OSError):
            self.assertFalse(self.compare().blocks)
