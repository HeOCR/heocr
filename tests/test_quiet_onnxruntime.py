"""onnxruntime's warnings about a model file say nothing about the document, so they stay off the user's screen."""

import re
import unittest
from pathlib import Path

import heocr

OPENED = re.compile(r"\bInferenceSession\(")
QUIET = re.compile(r"\.log_severity_level = 3\b")


class QuietSessionsTest(unittest.TestCase):
    def test_every_session_logs_errors_only(self):
        opened = {}
        for file in sorted(Path(heocr.__file__).parent.rglob("*.py")):
            text = file.read_text(encoding="utf-8")
            if OPENED.search(text):
                opened[file.name] = (len(OPENED.findall(text)), len(QUIET.findall(text)))
        self.assertGreater(len(opened), 5)
        self.assertEqual({name: counts for name, counts in opened.items() if counts[0] != counts[1]}, {})


if __name__ == "__main__":
    unittest.main()
