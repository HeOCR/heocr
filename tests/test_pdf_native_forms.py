import unittest

import heocr
from tests.synth.pdf_forms import acro_form, flat_form, xfa_shell


ACRO_TRUTH = [
    ("text", "שם הצופה", "אלומה", 0, [180, 70, 320, 90]),
    ("checkbox", "צרופה", True, 0, [304, 114, 318, 128]),
    ("checkbox", "השאלה", False, 0, [304, 144, 318, 158]),
    ("dropdown", "אזור", "south", 0, [180, 180, 320, 200]),
    ("text", "remarks", "", 0, [180, 220, 320, 240]),
    ("radio", "מסלול", "West", 1, [510, 70, 524, 84]),
]

FLAT_TRUTH = [
    ("text", "שם האתר", "גבעת אור", 0, [250, 137, 368, 159]),
    ("text", "מזהה", "R-402", 0, [250, 175, 368, 197]),
    ("text", "כיוון", "מערב", 0, [250, 213, 368, 235]),
    ("text", "סבב", "07", 0, [250, 251, 368, 273]),
    ("text", "מיקום", "רכס מערבי\nקומה שנייה", 1, [250, 202, 368, 242]),
]


def fields(record):
    return [tuple(field[key] for key in ("kind", "label", "value", "page", "bbox"))
            for field in record.get("form_fields", [])]


class NativePdfFormsTest(unittest.TestCase):
    def test_acroform_values_use_widget_coordinates_and_native_types(self) -> None:
        record = heocr.extract(acro_form(), ocr=False, convert=False).to_dict()
        self.assertEqual(fields(record), ACRO_TRUTH)
        self.assertEqual([field["source"] for field in record["form_fields"]], ["acroform"] * len(ACRO_TRUTH))
        self.assertEqual([field["name"] for field in record["form_fields"]],
                         ["observer", "attach", "loan", "area", "remarks", "track"])
        self.assertEqual(record["form_fields"][3]["display_value"], "דרום")
        self.assertIs(record["form_fields"][1]["value"], True)
        self.assertIs(record["form_fields"][2]["value"], False)

    def test_xfa_reports_unread_data_and_keeps_static_representations(self) -> None:
        hybrid = heocr.extract(acro_form(xfa=True), ocr=False, convert=False)
        shell = heocr.extract(xfa_shell(), ocr=False, convert=False)
        for doc in (hybrid, shell):
            self.assertIn("pdf_xfa_static_fallback", doc.flags)
            self.assertIn("pdf_xfa_not_read", [entry.reason for entry in doc.unread])
        self.assertEqual(fields(hybrid.to_dict()), ACRO_TRUTH)
        self.assertIn("העתק מודפס", shell.text)
        self.assertNotIn("form_fields", shell.to_dict())

    def test_stored_widget_value_wins_over_stale_appearance(self) -> None:
        source = acro_form(stale_check=True, painted_value=True)
        flat = heocr.extract(source.replace(b"/AcroForm", b"/NoAcForm"), ocr=False, convert=False)
        self.assertEqual(fields(flat.to_dict()), [("text", "שם הצופה", "שם קודם", 0, [180, 70, 320, 90])])
        doc = heocr.extract(source, ocr=False, convert=False)
        self.assertEqual(fields(doc.to_dict()), ACRO_TRUTH)
        self.assertIn("שם קודם", doc.text)

    def test_flat_form_pairs_separate_runs_without_consuming_the_text(self) -> None:
        doc = heocr.extract(flat_form(), ocr=False, convert=False)
        record = doc.to_dict()
        self.assertEqual(fields(record), FLAT_TRUTH)
        self.assertEqual([field["source"] for field in record["form_fields"]], ["flattened"] * len(FLAT_TRUTH))
        self.assertIn("תצוגה", doc.text)
        self.assertIn("נמדד בבוקר", doc.text)
        self.assertIn("07", doc.text)

    def test_page_limit_retains_only_boxes_on_pages_read(self) -> None:
        doc = heocr.extract(acro_form(), ocr=False, convert=False, max_pages=1)
        radio = [field for field in doc.to_dict()["form_fields"] if field["kind"] == "radio"]
        self.assertEqual([(field["page"], field["value"], field["bbox"]) for field in radio],
                         [(0, "West", [304, 258, 318, 272])])
