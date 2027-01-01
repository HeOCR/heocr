"""Offline examples of web pages saved by different browsers."""

import base64
import quopri
import unittest

from heocr import extract
from heocr.identify import identify


def snapshot(content, transfer="quoted-printable", charset="utf-8"):
    encoded = base64.encodebytes(content) if transfer == "base64" else quopri.encodestring(content)
    return (
        b"From: <Saved by Blink>\r\nSnapshot-Content-Location: https://example.invalid/\r\n"
        b"MIME-Version: 1.0\r\nContent-Type: multipart/related;\r\n"
        b' type="text/html"; boundary="part"\r\n\r\n--part\r\n'
        + f"Content-Type: text/html; charset={charset}\r\nContent-Transfer-Encoding: {transfer}\r\n\r\n".encode()
        + encoded + b"\r\n--part\r\nContent-Type: text/html\r\n\r\n<html>sidecar</html>\r\n--part--\r\n"
    )


class SavedWebSource(unittest.TestCase):
    page = "<!doctype html><html><body><p>מדריך לגינה</p></body></html>"

    def test_prefix_is_not_body_text(self):
        for prefix in ("\n" * 6000, "<!--" + "x" * 9000 + "-->", "\ufeff\n<!-- start -->",
                       '<script type="text/javascript">' + "let a = '<html>secret</html>'; " * 450 + "</script>"):
            with self.subTest(length=len(prefix)):
                self.assertEqual(extract((prefix + self.page).encode(), ocr=False).text.strip(), "מדריך לגינה")

    def test_byte_order_and_legacy_text(self):
        for codec in ("utf-8-sig", "utf-16", "utf-32", "cp1255"):
            with self.subTest(codec=codec):
                self.assertEqual(extract(self.page.encode(codec), ocr=False).text.strip(), "מדריך לגינה")
        data = self.page.replace("<body>", '<meta charset="base64"><body>').encode()
        self.assertIn("מדריך", extract(data, ocr=False).text)

    def test_closed_prefix_and_real_start_required(self):
        for content in (b"<script>let s='<html>';</script>", b"<!--<html>", b"example <html>",
                        b"<script>var s='<body>'", b"<scripture></script><html>", b"<!-- -->" * 2500):
            self.assertNotEqual(identify(content).format, "html")

    def test_saved_mime_root_only(self):
        for enc, transfer in (("windows-1255", "quoted-printable"), ("utf-8", "base64")):
            d = extract(snapshot(self.page.encode(enc), transfer, enc), ocr=False)
            self.assertEqual(d.text.strip(), "מדריך לגינה")
            self.assertIn("html_archive_root", d.flags)

    def test_do_not_read_mail_or_promote_an_attachment(self):
        data = snapshot(self.page.encode())
        for value in (b"To: a@example.invalid\r\n" + data,
                      data.replace(b"Content-Type: text/html;", b"Content-Type: text/plain;"),
                      data.replace(b"Content-Type: text/html;", b"Content-Disposition: attachment\r\nContent-Type: text/html;"),
                      data.replace(b"From: <Saved by Blink>", b"From: mail@example.invalid")):
            self.assertNotEqual(identify(value).format, "html")
