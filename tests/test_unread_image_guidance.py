"""Recovery advice when embedded pictures could not be decoded."""

import base64
import unittest
from unittest.mock import patch

from heocr import extract


class UnreadImageGuidance(unittest.TestCase):
    def test_unreadable_embedded_picture(self):
        svg = '<svg xmlns="http://www.w3.org/2000/svg"><text>קיץ</text></svg>'.encode()
        body = b'<html><body><img src="data:image/svg+xml;base64,' + base64.b64encode(svg) + b'"></body></html>'
        with patch("heocr.docx.reader.engine_for") as engine:
            doc = extract(body)
        engine.return_value.recognize.assert_not_called()
        self.assertEqual(doc.text, "")
        self.assertEqual([block.kind for block in doc.blocks], ["figure"])
        self.assertEqual([item.reason for item in doc.unread], ["image_format_not_supported"])
        self.assertIn("PNG", doc.unread[0].detail)
        self.assertNotIn("Pillow", doc.unread[0].detail)
