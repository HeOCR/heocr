"""Saved pages with nested lists and labels supplied by image-only links."""

import io
import unittest
import zipfile
from xml.etree import ElementTree

from tests.test_html import read


class WebListTest(unittest.TestCase):
    def test_depth_reaches_the_three_views(self):
        doc = read('<ul><li>ראשי<ol start="7"><li><p>ענף</p><ul><li>עלה</li></ul></li></ol></li><li>שני</li></ul>')
        self.assertEqual([b.level for b in doc.blocks], [None, 1, 2, None])
        self.assertEqual(doc.text, "• ראשי\n  7. ענף\n    • עלה\n• שני\n")
        self.assertIn("\u20037\\. ענף", doc.markdown)
        self.assertIn("\u2003\u2003• עלה", doc.markdown)
        with zipfile.ZipFile(io.BytesIO(doc.to_docx())) as archive:
            xml = ElementTree.fromstring(archive.read("word/document.xml"))
        w = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
        self.assertEqual([n.get(w + "start") for n in xml.iter(w + "ind")], ["360", "720", "1080", "360"])

    def test_label_for_an_otherwise_empty_control(self):
        doc = read('<nav><ul><li><a href="/"><span><img src="a.svg" alt="דף הבית"></span></a></li></ul></nav>'
                   '<button><img src="b.png" alt="חיפוש"><img src="c.png" alt="חיפוש"></button>')
        self.assertEqual([(b.role, b.text) for b in doc.blocks], [("navigation", "דף הבית"), ("body", "חיפוש")])
        self.assertEqual(doc.blocks[0].label, "•")
        self.assertIn("html_images_not_fetched", doc.flags)
        self.assertIn("html_image_label", doc.flags)
        self.assertTrue(any(item.reason == "image_not_read" for item in doc.unread))

    def test_visible_link_text_wins_and_hidden_images_stay_hidden(self):
        doc = read('<a href="/"><img alt="לא להוסיף" src="a.png">כתובת</a>'
                   '<a href="#"><img alt="נסתר" hidden></a><button><img alt=""></button>'
                   '<a href="#"><img alt="נסתר גם" aria-hidden="true"></a>')
        self.assertEqual(doc.text, "כתובת\n")
