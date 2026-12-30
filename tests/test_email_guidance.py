"""Recognise a saved email from its headers without reading its contents."""

import io
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from email.message import EmailMessage
from email.policy import SMTP
from pathlib import Path

from heocr import cli, extract
from heocr.identify import identify
from tests.synth.pdf import PdfPage, TextLine, make_pdf


def saved_message():
    message = EmailMessage()
    message["From"] = "desk@example.invalid"
    message["To"] = "mailbox@example.invalid"
    message["Date"] = "Mon, 12 Jan 2026 08:00:00 +0000"
    message["Subject"] = "הזמנה לסדנה"
    message.set_content("הסדנה תתקיים בחצר")
    message.add_attachment(b"private attachment", maintype="application", subtype="octet-stream")
    return message.as_bytes(policy=SMTP)


class EmailGuidance(unittest.TestCase):
    def test_unsupported_message(self):
        for body in (saved_message(), saved_message().replace(b"\r\n", b"\n")):
            doc = extract(body)
            self.assertEqual(doc.format, "eml")
            self.assertEqual(doc.text, "")
            self.assertIn("not_read", doc.flags)
            item, = doc.unread
            self.assertEqual(item.reason, "format_not_supported")
            self.assertIn("PDF", item.detail)
            self.assertIn("attachments", item.detail)
            self.assertNotIn("example.invalid", str(doc.to_dict()))

    def test_cli_suggests_next_step_regardless_of_extension(self):
        out, err = io.StringIO(), io.StringIO()
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder, "notice.txt")
            path.write_bytes(saved_message())
            with redirect_stdout(out), redirect_stderr(err):
                cli.main([str(path)])
        self.assertFalse(out.getvalue().strip())
        self.assertIn("PDF", err.getvalue())
        self.assertNotIn("example.invalid", err.getvalue())

    def test_quoted_headers_and_ordinary_notes_stay_text(self):
        self.assertEqual(identify(b"Meeting notes\n" + saved_message()).format, "text")
        self.assertEqual(identify(b"From: here\nDate: today\nSubject: lunch\n\nSoup").format, "text")
        self.assertEqual(identify(b"<html><body>" + saved_message()).format, "html")

    def test_pdf_behind_mail_headers_is_still_read(self):
        pdf = make_pdf([PdfPage(lines=[TextLine("הסדנה תתקיים בחצר", 500, 700)])])
        headers = saved_message().partition(b"\r\n\r\n")[0] + b"\r\n\r\n"
        self.assertLess(len(headers), 1000)
        self.assertEqual(identify(headers + pdf).format, "pdf")
        self.assertEqual(extract(headers + pdf, ocr=False).text, extract(pdf, ocr=False).text)
