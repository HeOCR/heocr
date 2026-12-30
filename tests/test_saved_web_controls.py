"""Names of icon-only controls on saved pages."""
import unittest

from heocr import extract


def read(body):
    return extract(f"<html><body>{body}</body></html>".encode(), ocr=False)


class ControlLabel(unittest.TestCase):
    def test_order_and_repeated_controls(self):
        doc = read('גן<a href="/x" aria-label="פתח מפה"><svg><title>ציור</title></svg></a>'
                   '<button aria-label="  פתח  מפה "></button><button aria-label="סגור חלון"></button>בית')
        self.assertEqual(doc.text.strip(), "גן פתח מפה סגור חלון בית")
        self.assertIn("html_control_label", doc.flags)
        self.assertEqual(doc.markdown.count("פתח מפה"), 1)

    def test_visible_label_wins_even_later_or_across_spans(self):
        doc = read('<button aria-label="פתח מפה"></button><p>פתח <b>מפה</b></p>'
                   '<a href="/" aria-label="חלופי">עמוד הבית</a>'
                   '<button aria-label="שמור"><img src="/x" alt="שמירה"></button>')
        self.assertEqual(doc.text.count("פתח מפה"), 1)
        self.assertIn("עמוד הבית", doc.text)
        self.assertIn("שמירה", doc.text)
        self.assertNotIn("חלופי", doc.text)
        self.assertNotIn("שמור", doc.text)
        self.assertNotIn("html_control_label", doc.flags)

    def test_hidden_and_non_controls(self):
        doc = read('<p>גלוי</p><button hidden aria-label="ראשון"></button>'
                   '<a aria-label="שני"></a><section aria-label="שלישי"></section>'
                   '<button aria-hidden="true" aria-label="רביעי"></button>'
                   '<button aria-labelledby="other" aria-label="חמישי"></button>'
                   '<a href="/" style="display:none" aria-label="שישי"></a>')
        self.assertEqual(doc.text.strip(), "גלוי")

    def test_names_do_not_hide_a_script_only_page(self):
        doc = read('<script>load()</script><button aria-label="' + 'open ' * 40 + '"></button>')
        self.assertIn("html_rendered_by_script", doc.flags)
