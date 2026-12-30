"""Invented books with distinct archive, manifest and reading orders."""
import io
from unittest import TestCase, mock
from zipfile import ZipFile

import heocr
from heocr import epub


def book(first, second="<p>סוף</p>", *, extra=None, spine=None, missing=False):
    manifest = """
    <item id="two" href="notes.xhtml" media-type="application/xhtml+xml"/>
    <item id="one" href="a/part%201.xhtml" media-type="application/xhtml+xml"/>
    <item id="pic" href="pic.png" media-type="image/png"/>"""
    if spine is None:
        spine = '<itemref idref="one"/><itemref idref="two"/>'
    data = io.BytesIO()
    with ZipFile(data, "w") as z:
        z.writestr("mimetype", "application/epub+zip")
        z.writestr("META-INF/container.xml", '<container xmlns="urn:oasis:names:tc:opendocument:xmlns:container"><rootfiles><rootfile full-path="OPS/b.opf"/></rootfiles></container>')
        z.writestr("OPS/b.opf", f'<package xmlns="http://www.idpf.org/2007/opf"><manifest>{manifest}</manifest><spine>{spine}</spine></package>')
        if not missing:
            z.writestr("OPS/notes.xhtml", second)
        z.writestr("OPS/a/part 1.xhtml", first)
        for path, body in (extra or {}).items():
            z.writestr(path, body)
    return data.getvalue()


class EpubTest(TestCase):
    def test_order_heading_links_and_script(self):
        doc = heocr.extract(book('<h2>אָב</h2><p>אב  <a href="https://example.org/a">אב</a> וגם <a href="../notes.xhtml#end">סוף</a></p><script>hidden()</script>', '<p id="end">אחרון</p>'), ocr=False)
        self.assertEqual(doc.format, "epub")
        self.assertEqual(doc.text.strip().splitlines(), ["אָב", "אב אב וגם סוף", "אחרון"])
        self.assertIn("## אָב", doc.markdown)
        self.assertIn("אב [אב](https://example.org/a)", doc.markdown)
        self.assertIn("[סוף](#epub", doc.markdown)
        self.assertIn('<a id="epub', doc.markdown)
        self.assertEqual(heocr.validate(doc.to_dict()), [])

    def test_cross_part_note_and_cell(self):
        caller = '<a epub:type="noteref" href="../notes.xhtml#n">1</a>'
        doc = heocr.extract(book(f'<p>שָׁם{caller}.</p><table><tr><td>כן{caller}</td><td>לא</td></tr></table>',
                                 '<aside id="n" epub:type="footnote"><p>הערה</p><p>המשך</p></aside>',
                                 spine='<itemref idref="one"/><itemref idref="two" linear="no"/>'), ocr=False)
        note = next(b for b in doc.blocks if b.role == "footnote")
        self.assertEqual(doc.blocks[0].note_refs, [dict(kind="footnote", id=note.note_id, offset=4)])
        self.assertEqual(doc.blocks[1].cells[0][0].note_refs[0]["offset"], 2)
        self.assertIn(f"[^{note.note_id}]: הערה", doc.markdown)
        self.assertEqual(doc.text.count("המשך"), 1)
        self.assertEqual(heocr.validate(doc.to_dict()), [])

    def test_image_and_no_external_access(self):
        html = '<p>לפני</p><img src="../pic.png"/><img src="https://example.org/x"/><img src="../../../outside"/><p>אחרי</p>'
        with mock.patch.object(epub, "image_blocks", return_value=[]) as images, mock.patch("socket.socket", side_effect=AssertionError):
            doc = heocr.extract(book(html, extra={"OPS/pic.png": b"picture", "outside": b"outside"}))
        images.assert_called_once()
        self.assertEqual(images.call_args.args[1], b"picture")
        self.assertIn("image_not_read", [u.reason for u in doc.unread])

    def test_missing_part_and_invalid_index(self):
        doc = heocr.extract(book("<p>נשאר</p>", missing=True))
        self.assertIn("נשאר", doc.text)
        self.assertIn("epub_missing_part", [u.reason for u in doc.unread])
        for spine in ('<itemref idref="absent"/>', ''):
            doc = heocr.extract(book("text", spine=spine))
            self.assertTrue(doc.unread)
            self.assertIn("not_read", doc.flags)

    def test_refuse_before_reading_content(self):
        encrypted = heocr.extract(book("hidden", extra={"META-INF/encryption.xml": "<encryption/>"}))
        self.assertEqual(encrypted.unread[0].reason, "epub_encrypted")
        self.assertFalse(encrypted.text)
        for name in ("MAX_MEMBERS", "MAX_EXPANDED_BYTES", "MAX_PART_BYTES"):
            with self.subTest(name=name), mock.patch.object(epub, name, 1):
                doc = heocr.extract(book("hidden"))
                self.assertEqual(doc.unread[0].reason, "epub_too_large")
                self.assertFalse(doc.text)

    def test_same_fragment_different_parts_and_text_form(self):
        html = '<h1 id="n">כאן</h1><p>װ <a href="../notes.xhtml#n">שם</a> <a href="javascript:bad()">רגיל</a></p>'
        doc = heocr.extract(book(html, '<h1 id="n">יעד</h1>'), ocr=False, text_form="nfc")
        self.assertEqual(doc.blocks[1].links[0]["start"], 3)
        self.assertEqual(doc.blocks[1].links[0]["href"], "#" + doc.blocks[2].anchors[0])
        self.assertNotIn("javascript:", doc.markdown)
        self.assertIn("רגיל", doc.markdown)

    def test_missing_picture_and_unresolved_note_remain_visible(self):
        doc = heocr.extract(book('<p>ראש<a epub:type="noteref" href="../notes.xhtml#bad">*</a></p><img src="../pic.png"/>'))
        self.assertIn("ראש*", doc.text)
        self.assertFalse(doc.blocks[0].note_refs)
        self.assertTrue({"epub_link_unresolved", "image_not_read"} <= {u.reason for u in doc.unread})

    def test_protected_part_and_container_path_escape(self):
        extra = {"META-INF/encryption.xml": '<encryption><EncryptedData><EncryptionMethod Algorithm="other"/></EncryptedData></encryption>'}
        self.assertEqual(heocr.extract(book("secret", extra=extra)).unread[0].reason, "epub_encrypted")
        self.assertFalse(epub._local("OPS/a/chapter", "%2e%2e/%2e%2e/../secret"))
        self.assertFalse(epub._local("OPS/a/chapter", "file:///file"))

    def test_linked_supplement_follows_linear_text_only_once(self):
        doc = heocr.extract(book('<p><a href="../notes.xhtml">עוד</a></p><p>סוף</p>',
                                 '<p><a href="a/part%201.xhtml">חזרה</a></p>',
                                 spine='<itemref idref="two" linear="no"/><itemref idref="one"/>'), ocr=False)
        self.assertEqual(doc.text.strip().splitlines(), ["עוד", "סוף", "חזרה"])
        self.assertFalse(doc.unread)

    def test_unlinked_supplement_is_read_after_the_main_text(self):
        doc = heocr.extract(book("<p>ראשית</p>", "<p>נספח</p>",
                                 spine='<itemref idref="two" linear="no"/><itemref idref="one"/>'))
        self.assertEqual(doc.text.strip().splitlines(), ["ראשית", "נספח"])
        self.assertFalse(doc.unread)

    def test_font_obfuscation_is_only_ignored_for_fonts(self):
        for algorithm in ("http://ns.adobe.com/pdf/enc#RC", "http://www.idpf.org/2008/embedding"):
            entry = (f'<EncryptedData><EncryptionMethod Algorithm="{algorithm}"/>'
                     '<CipherData><CipherReference URI="OPS/font.otf"/></CipherData></EncryptedData>')
            for more in ("", entry.replace("font.otf", "notes.xhtml")):
                extra = {"META-INF/encryption.xml": f"<encryption>{entry}{more}</encryption>", "OPS/font.otf": b"unused"}
                doc = heocr.extract(book("<p>ראשית</p>", extra=extra))
                if more:
                    self.assertEqual(doc.unread[0].reason, "epub_encrypted")
                    self.assertFalse(doc.text)
                else:
                    self.assertIn("ראשית", doc.text)
                    self.assertFalse(doc.unread)
