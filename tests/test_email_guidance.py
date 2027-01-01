"""Invented saved messages. No mailbox or mail application is needed."""

import io
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from email.header import Header
from email.message import EmailMessage
from email.policy import SMTP
from pathlib import Path
from unittest import mock

from heocr import cli, extract, office_switches, validate
from heocr.contract import Block
from heocr.identify import identify
from tests.synth.pdf import PdfPage, TextLine, make_pdf


def sample():
    message = EmailMessage()
    message["From"] = "desk@example.invalid"
    message["To"] = "mailbox@example.invalid"
    message["Date"] = "Mon, 12 Jan 2026 08:00:00 +0000"
    message["Subject"] = "הזמנה לסדנה"
    return message


def saved_message():
    message = sample()
    message.set_content("הסדנה תתקיים בחצר")
    message.add_attachment(b"private attachment", maintype="application", subtype="octet-stream")
    return message.as_bytes(policy=SMTP)


class EmailGuidance(unittest.TestCase):
    def test_headers_and_notice_in_both_views(self):
        for raw in (saved_message(), saved_message().replace(b"\r\n", b"\n")):
            with mock.patch("heocr.mail.identify", side_effect=AssertionError("attachment opened")):
                doc = extract(raw)
            self.assertEqual(doc.format, "eml")
            self.assertEqual(validate(doc.to_dict()), [])
            for view in (doc.text, doc.markdown):
                self.assertLess(view.index("From:"), view.index("To:"))
                self.assertIn("Date: Mon, 12 Jan 2026", view)
                self.assertIn("Subject: הזמנה לסדנה", view)
                self.assertEqual(view.count("הסדנה תתקיים בחצר"), 1)
                self.assertIn("application/octet-stream, 18 bytes", view)
                self.assertNotIn("private attachment", view)
            self.assertIn("email_attachments_not_read", doc.flags)

    def test_cli_and_attachment_choice(self):
        message = sample()
        message.set_content("שלום")
        message.add_attachment("שעה 18:30", filename="../../פרטים.txt")
        for enabled in (False, True):
            out, err = io.StringIO(), io.StringIO()
            with tempfile.TemporaryDirectory() as folder:
                path = Path(folder, "notice.txt")
                path.write_bytes(message.as_bytes())
                with redirect_stdout(out), redirect_stderr(err):
                    cli.main([str(path)] + (["--email-attachments"] if enabled else []))
            self.assertEqual("שעה 18:30" in out.getvalue(), enabled)
            self.assertNotIn("../", out.getvalue())
            self.assertIn("פרטים.txt", out.getvalue())

    def test_one_body_and_no_network(self):
        for plain, rich, expected, absent in [
            ("תזכורת", "<h2>תזכורת</h2><p>מחר בשמונה</p>", "מחר בשמונה", "מוסתר"),
            ("תזכורת למחר", "<p>תזכורת</p><p hidden>מוסתר מוסתר מוסתר</p>", "למחר", "מוסתר"),
        ]:
            message = sample()
            message.set_content(plain)
            message.add_alternative(rich + '<script>alert(1)</script><img src="https://example.invalid/tracker">', subtype="html")
            with mock.patch("socket.socket", side_effect=AssertionError("network")):
                doc = extract(message.as_bytes(), ocr=False)
            self.assertIn(expected, doc.text)
            self.assertEqual(doc.text.count("תזכורת"), 1)
            self.assertNotIn(absent, doc.text)
            self.assertNotIn("alert", doc.text)
            self.assertEqual(validate(doc.to_dict()), [])

    def test_mime_picture_position(self):
        message = sample()
        message.set_content("לפני")
        message.add_alternative('<p>לפני</p><img src="cid:plot%40local"><p>אחרי</p>', subtype="html")
        message.get_payload()[1].add_related(b"png body", maintype="image", subtype="png", cid="<plot@local>")
        with mock.patch("heocr.docx.reader.image_blocks", return_value=[Block("text", text="תרשים")]) as picture:
            doc = extract(message.as_bytes())
        self.assertEqual(picture.call_count, 1)
        self.assertEqual(picture.call_args.args[1], b"png body")
        self.assertTrue(doc.text.endswith("לפני\nתרשים\nאחרי\n"))
        self.assertNotIn("Attachment", doc.text)

    def test_charsets_subject_and_quotes(self):
        for label, value, coding in [
            ("windows-1255", "עכשיו 123", "cp1255"), ("iso-8859-8-i", "עכשיו 123", "iso8859-8"),
            ("iso-8859-8-e", "עכשיו 123", "iso8859-8"), ("iso-8859-8", "123 וישכע", "iso8859-8"),
            ("utf-8", "עכשיו 123", "utf8"), ("", "עכשיו 123", "cp1255"), ("broken", "עכשיו 123", "utf8"),
        ]:
            raw = b"From: example@example.invalid\nTo: group@example.invalid\nCc: copy@example.invalid\nSubject: " + Header("שאלה", "windows-1255").encode().encode()
            raw += b"\nMIME-Version: 1.0\nContent-Type: text/plain" + (b"; charset=" + label.encode() if label else b"")
            doc = extract(raw + b"\n\n" + value.encode(coding) + b"\n\n> previous")
            self.assertIn("Cc: copy", doc.text)
            self.assertIn("Subject: שאלה", doc.text)
            self.assertIn("עכשיו 123", doc.text, label)
            self.assertIn("email_quote", doc.blocks[-1].flags)

    def test_message_depth_and_files_share_limits(self):
        outer = sample()
        outer.set_content("חיצוני")
        inner = sample()
        inner.set_content("פנימי")
        inner.add_attachment("מסמך", filename="a.txt")
        outer.add_attachment(inner)
        raw = outer.as_bytes()
        self.assertNotIn("פנימי", extract(raw).text)
        self.assertIn("מסמך", extract(raw, email_attachments=True).text)
        with mock.patch("heocr.mail.MAX_ATTACHMENTS", 1):
            limited = extract(raw, email_attachments=True)
            self.assertIn("פנימי", limited.text)
            self.assertNotIn("מסמך", limited.text)
            self.assertIn("email_attachment_limit", [u.reason for u in limited.unread])
        with mock.patch("heocr.mail.MAX_ATTACHMENT_BYTES", 1):
            self.assertNotIn("פנימי", extract(raw, email_attachments=True).text)
        wrapper = sample()
        wrapper.set_content("ראשי")
        wrapper.add_attachment(outer)
        nested = extract(wrapper.as_bytes(), email_attachments=True)
        self.assertIn("פנימי", nested.text)
        self.assertNotIn("מסמך", nested.text)

    def test_html_attachment_and_unsupported_file(self):
        message = sample()
        message.set_content("שלום")
        message.add_attachment("<p>נספח</p>", subtype="html", filename="page.html")
        message.add_attachment(b"\0\0bad", maintype="application", subtype="octet-stream", filename="unknown.bin")
        doc = extract(message.as_bytes(), email_attachments=True)
        self.assertIn("נספח", doc.text)
        self.assertNotIn("<p>", doc.text)
        self.assertIn("email_attachment_not_read", [u.reason for u in doc.unread])

    def test_raw_legacy_header_and_multiple_picture_references(self):
        message = sample()
        message.set_content('<p>כאן</p><img src="cid:map"><p>ושוב</p><img src="cid:map">', subtype="html")
        message.add_related(b"map pixels", maintype="image", subtype="png", cid="<map>")
        raw = message.as_bytes().replace(b"Subject:", b"Subject: " + "מפה".encode("cp1255") + b"\nX-Old:")
        with mock.patch("heocr.docx.reader.image_blocks", return_value=[Block("text", text="צפון")]) as picture:
            doc = extract(raw)
        self.assertIn("Subject: מפה", doc.text)
        self.assertEqual(picture.call_count, 2)
        self.assertEqual(doc.text.count("צפון"), 2)
        self.assertNotIn("Attachment", doc.text)

    def test_damaged_subject_and_part_limit(self):
        raw = saved_message().replace(b"Subject:", b"Subject: =?bad?b?%%%?=\n ")
        self.assertIn("הסדנה תתקיים", extract(raw).text)
        with mock.patch("heocr.mail.MAX_PARTS", 1):
            doc = extract(saved_message())
            self.assertIn("email_unreadable", [u.reason for u in doc.unread])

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

    def test_visual_html_keeps_markup_and_explicit_direction(self):
        raw = b"From: a@example.invalid\nTo: b@example.invalid\nMIME-Version: 1.0\nContent-Type: text/html; charset=iso-8859-8\n\n"
        doc = extract(raw + '<p title=">">123 וישכע</p>'.encode("iso8859-8"))
        self.assertIn("עכשיו 123", doc.text)
        doc = extract(raw.replace(b"text/html", b"text/plain").replace(b"8859-8", b"8859-8-e")
                      + b"\x1b[1]" + "עכשיו".encode("iso8859-8") + b"\x1b[0]")
        self.assertIn("\u202bעכשיו\u202c", doc.text)

    def test_no_update_check_even_on_attachment(self):
        message = sample()
        message.set_content("שלום")
        message.add_attachment(b"<html><p>again</p></html>", maintype="application", subtype="octet-stream")
        with mock.patch("heocr._updates.check", side_effect=AssertionError("network check")):
            doc = extract(message.as_bytes(), email_attachments=True)
            self.assertIn("again", doc.text)
            with tempfile.TemporaryDirectory() as folder:
                path = Path(folder) / "unknown.bin"
                path.write_bytes(message.as_bytes())
                with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                    cli.main([str(path)])

    def test_attachment_named_like_a_related_picture_is_never_opened(self):
        message = sample()
        message.set_content('<img src="cid:photo">', subtype="html")
        message.add_attachment(b"signature", maintype="image", subtype="png", cid="<photo>")
        with mock.patch("heocr.docx.reader.image_blocks", side_effect=AssertionError("opened")):
            doc = extract(message.as_bytes())
        self.assertIn("image/png, 9 bytes", doc.text)

    def test_partial_reading_missing_boundary_and_quote(self):
        message = sample()
        message.set_content("היום\n> אתמול")
        message.add_attachment(b"hello", maintype="application", subtype="octet-stream")
        raw = message.as_bytes()
        doc = extract(raw.rsplit(b"--" + message.get_boundary().encode(), 1)[0])
        self.assertIn("email_unreadable", [u.reason for u in doc.unread])
        self.assertIn("היום", doc.text)
        self.assertEqual([b.text for b in doc.blocks if "email_quote" in b.flags], ["> אתמול"])

    def test_truncated_multipart_keeps_attachments_before_any_body(self):
        message = sample()
        message.make_mixed()
        message["MIME-Version"] = "1.0"
        for name in ("example.txt", "empty.txt"):
            message.add_attachment(b"hidden", maintype="text", subtype="plain", filename=name)
        raw = message.as_bytes()
        broken = raw.rsplit(b"--" + message.get_boundary().encode(), 1)[0]
        with mock.patch.object(office_switches, "PARTIAL_MAIL", False):
            self.assertNotIn("example.txt", extract(broken).text)
        doc = extract(broken)
        for name in ("example.txt", "empty.txt"):
            self.assertEqual(doc.text.count(name), 1)
        self.assertNotIn("hidden", doc.text)
        self.assertIn("email_attachments_not_read", doc.flags)
        self.assertEqual([u.reason for u in doc.unread].count("email_unreadable"), 1)

    def test_truncated_alternative_and_mixed_twins(self):
        message = sample()
        message.set_content("הודעה מלאה")
        message.add_alternative('<p>הודעה</p><img src="cid:missing">', subtype="html")
        raw = message.as_bytes().replace(b"multipart/alternative", b"multipart/mixed")
        doc = extract(raw)
        self.assertIn("הודעה מלאה", doc.text)
        self.assertEqual(doc.text.count("הודעה"), 1)

    def test_body_size_deadline_and_attachment_page_budget(self):
        message = sample()
        message.set_content("הצעה")
        pdf = make_pdf([PdfPage(lines=[TextLine("מסמך", 500, 700)])])
        for name in ("first.pdf", "second.pdf"):
            message.add_attachment(pdf, maintype="application", subtype="pdf", filename=name)
        raw = message.as_bytes()
        with mock.patch("heocr.mail.MAX_MESSAGE", len(raw) - 1):
            self.assertIn("email_too_large", [u.reason for u in extract(raw).unread])
        limited = extract(raw, email_attachments=True, ocr=False, max_pages=1)
        self.assertEqual(limited.text.count("מסמך"), 1)
        self.assertIn("email_attachment_limit", [u.reason for u in limited.unread])
        with mock.patch("heocr.mail.time_up", return_value=True):
            self.assertIn("time_limit", [u.reason for u in extract(raw, time_limit=1).unread])

    def test_saved_draft_with_inline_picture_and_expanded_link(self):
        message = EmailMessage()
        message["Subject"] = "הזמנה"
        message["Thread-Topic"] = "המועדון"
        message["Thread-Index"] = "YWJjZA=="
        message.set_content("מפה <https://example.invalid/location>")
        message.add_alternative('<a href="https://example.invalid/location">מפה</a><img src="cid:map">', subtype="html")
        message.get_payload()[1].add_related(b"pixels", maintype="image", subtype="png", cid="<map>")
        with mock.patch("heocr.docx.reader.image_blocks", return_value=[Block("text", text="צפון")]):
            doc = extract(message.as_bytes())
        self.assertEqual(doc.format, "eml")
        self.assertIn("Subject: הזמנה", doc.text)
        self.assertNotIn("From:", doc.text)
        self.assertEqual(doc.text.count("מפה"), 1)
        self.assertIn("צפון", doc.text)
        self.assertNotIn("https", doc.text)

    def test_outlook_ministream_and_larger_body(self):
        raw = outlook()
        doc = extract(raw)
        self.assertEqual(doc.format, "msg")
        self.assertIn("Subject: הזמנה", doc.text)
        self.assertIn("הודעה ארוכה", doc.text)
        self.assertIn("פרטים.txt (text/plain, 6 bytes)", doc.text)
        self.assertNotIn("secret", doc.text)
        self.assertEqual(validate(doc.to_dict()), [])
        self.assertIn("secret", extract(raw, email_attachments=True).text)
        # A cycle in an attachment chain must not prevent reading the body.
        damaged = outlook(damaged_file=True)
        self.assertEqual(extract(damaged).text, doc.text)
        partial = extract(damaged, email_attachments=True)
        self.assertIn("email_attachment_not_read", [u.reason for u in partial.unread])
        self.assertNotIn("secret", partial.text)

    def test_outlook_damaged_directory(self):
        raw = bytearray(outlook())
        raw[1024 + 128 + 72:1024 + 128 + 76] = (1).to_bytes(4, "little")
        self.assertIn("email_unreadable", [u.reason for u in extract(raw).unread])


def outlook(*, damaged_file=False):
    """Invent a compound file with one regular stream and a short attachment."""
    import struct

    from tests.synth.cfb import _END, _FREE, _entry, make_cfb

    header = bytearray(make_cfb([])[:512])
    struct.pack_into("<II", header, 60, 3, 1)
    body = "הודעה ארוכה".ljust(2048).encode("utf-16-le")
    mini = bytearray()
    links = []

    def entry(name, kind, data=None, **kwargs):
        item = bytearray(_entry(name, kind, **kwargs))
        if data is not None:
            if isinstance(data, str):
                data = data.encode("utf-16-le")
            if len(data) >= 4096:
                index = 5
            else:
                index = len(links)
                links.append(index if damaged_file and data == b"secret" else _END)
                mini.extend(data.ljust(64, b"\0"))
            struct.pack_into("<IQ", item, 116, index, len(data))
        return item

    root = entry("Root Entry", 5, child=1)
    directory = [
        root,
        entry("__substg1.0_0037001F", 2, "הזמנה", right=2),
        entry("__substg1.0_1000001F", 2, body, right=3),
        entry("__attach_version1.0_#00000000", 1, child=4),
        entry("__substg1.0_3707001F", 2, "פרטים.txt", right=5),
        entry("__substg1.0_370E001F", 2, "text/plain", right=6),
        entry("__substg1.0_37010102", 2, b"secret"), bytes(128),
    ]
    struct.pack_into("<IQ", root, 116, 4, len(mini))
    fat = [0xFFFFFFFD, 2, _END, _END, _END, *range(6, 13), _END]

    def table(items):
        return struct.pack("<128I", *items, *([_FREE] * (128 - len(items))))

    return bytes(header) + table(fat) + b"".join(directory) + table(links) + mini.ljust(512, b"\0") + body
