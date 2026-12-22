"""PDFs asked for by several threads are read one at a time: PDFium is not thread-safe, and two at once gave an empty
document ("Data format error") or wrong text."""

from concurrent.futures import ThreadPoolExecutor
import time
import unittest
from unittest.mock import patch

import heocr
from heocr.contract import Document
from heocr.pdf import reader
from tests.synth.pdf import PdfPage, lines_block, make_pdf


class PdfThreadsTest(unittest.TestCase):
    def test_two_threads_are_never_in_pdfium_together(self) -> None:
        files = [make_pdf([PdfPage(lines=lines_block([f"שורה בקובץ {k}"]))]) for k in range(3)]
        inside, most = [], []
        read_page = reader._read_page

        def watched(*args, **kwargs):
            inside.append(1)
            most.append(len(inside))
            time.sleep(0.1)  # long enough for another thread to come in
            try:
                return read_page(*args, **kwargs)
            finally:
                inside.pop()

        with patch.object(reader, "_read_page", watched), ThreadPoolExecutor(3) as pool:
            texts = list(pool.map(lambda data: heocr.extract(data, ocr=False).text.strip(), files))
        self.assertEqual(texts, [f"שורה בקובץ {k}" for k in range(3)])
        self.assertEqual(max(most), 1)

    def test_waiting_for_another_pdf_is_not_part_of_the_time_limit(self) -> None:
        doc = Document(sha256="0" * 64, size=1, format="pdf", format_evidence="test")
        doc._deadline = 100.0
        with patch.object(reader, "_now", side_effect=[10.0, 13.0]), patch.object(reader, "_read_pdf") as read:
            reader.read_pdf(b"", doc)
        read.assert_called_once()
        self.assertEqual(doc._deadline, 103.0)


if __name__ == "__main__":
    unittest.main()
