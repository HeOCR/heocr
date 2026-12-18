"""No network or models. Text is from the public-domain Hebrew Psalms."""

import io
import json
import os
import unittest
from contextlib import redirect_stderr, redirect_stdout
from types import SimpleNamespace as Record
from unittest.mock import Mock, patch
from urllib.error import HTTPError

from PIL import Image

from escriptorium_heocr import worker
from escriptorium_heocr.api import BridgeError, Client, _NoRedirect
from escriptorium_heocr.recognize import recognize

SITE = "https://scribe.example.org/site/"
BASE = "api/documents/2/"
PART = BASE + "parts/3/"
TOKEN = "dummytestvalue"
TEXT = "מזמור לדוד יהוה רעי לא אחסר"


def scan():
    buf = io.BytesIO()
    Image.new("RGB", (800, 500), "white").save(buf, "PNG")
    return buf.getvalue()


def line(pk=17):
    return {
        "order": 0,
        "pk": pk,
        "baseline": [[360, 70], [12, 70]],
        "mask": [[12, 0], [360, 10], [360, 80], [12, 80]],
    }


class ApiTests(unittest.TestCase):
    def test_page_links_and_token(self):
        client = Client(SITE, TOKEN)
        first = json.dumps({"results": [1], "next": "?page=2"}).encode()
        client._opener.open = Mock(side_effect=[io.BytesIO(first), io.BytesIO(b"[2]")])
        self.assertEqual(list(client.items(BASE)), [1, 2])
        request = client._opener.open.call_args.args[0]
        self.assertEqual(request.full_url, SITE + BASE + "?page=2")
        self.assertTrue(request.get_header("Authorization") == "Token " + TOKEN)

    def test_no_credential_forwarding(self):
        for site in (
            "http://public.example.org",
            "https://admin@scribe.example.org",
            "file:///tmp/",
        ):
            with self.assertRaises(BridgeError):
                Client(site, TOKEN)
        client = Client(SITE, TOKEN)
        client._opener.open = Mock()
        for uri in (
            "//elsewhere.invalid/a",
            "http://scribe.example.org/a",
            "https://scribe.example.org:8443/a",
        ):
            with self.assertRaises(BridgeError):
                client.image(uri)
        client._opener.open.assert_not_called()
        self.assertIsNone(
            _NoRedirect().redirect_request(None, None, 302, "", {}, "//elsewhere.invalid")
        )

    def test_repeated_and_external_pagination(self):
        for link in (SITE + BASE, "//other.invalid/"):
            client = Client(SITE, TOKEN)
            page = json.dumps({"results": [], "next": link}).encode()
            client._opener.open = Mock(return_value=io.BytesIO(page))
            with self.assertRaises(BridgeError):
                list(client.items(BASE))
            client._opener.open.assert_called_once()

    def test_failure_output_is_redacted(self):
        error = HTTPError(SITE + TOKEN, 403, TOKEN, {}, io.BytesIO(TOKEN.encode()))
        with (
            patch.dict(os.environ, ESCRIPTORIUM_TOKEN=TOKEN),
            patch("escriptorium_heocr.api.build_opener") as build,
        ):
            build.return_value.open.side_effect = error
            with redirect_stderr(io.StringIO()) as err, redirect_stdout(io.StringIO()) as out:
                self.assertEqual(worker.main([SITE, "2"]), 1)
            self.assertIn("403", err.getvalue())
            self.assertFalse(TOKEN in err.getvalue() + out.getvalue())
            self.assertNotIn("ESCRIPTORIUM_TOKEN", os.environ)


class GeometryTests(unittest.TestCase):
    @patch("escriptorium_heocr.recognize._extract")
    def test_column_order_and_logical_text(self, read):
        lines = [
            Record(text=TEXT, bbox=(220, 60, 390, 80)),
            Record(text="נפשי ישובב", bbox=(10, 20, 160, 40)),
        ]
        read.return_value = Record(
            pages=[Record(width=400, height=250)], blocks=[Record(lines=lines, cells=None)]
        )
        rows = recognize(scan(), [800, 500], [])
        self.assertEqual([r["content"] for r in rows], [span.text for span in lines])
        self.assertEqual(rows[0]["mask"], [[440, 120], [780, 120], [780, 160], [440, 160]])
        self.assertGreater(rows[0]["baseline"][0][0], rows[0]["baseline"][1][0])

    @patch("escriptorium_heocr.recognize._extract")
    def test_existing_mask_stays_in_place(self, read):
        read.return_value = Record(text=TEXT)
        self.assertEqual(recognize(scan(), None, [line()]), [{"line": 17, "content": TEXT}])
        self.assertEqual(read.call_args.args[0].size, (348, 80))
        self.assertTrue(read.call_args.kwargs["single"])
        with self.assertRaises(BridgeError):
            recognize(scan(), None, [dict(line(), mask=None)])
        with self.assertRaises(BridgeError):
            recognize(scan(), [10, 10], [])


@patch("escriptorium_heocr.worker.recognize")
class WriteTests(unittest.TestCase):
    def setUp(self):
        self.client = Mock()
        self.part = {"pk": 3, "order": 0, "image": {"uri": "/media/page.png", "size": [800, 500]}}
        self.saved = {"line": 17, "transcription": 6, "content": TEXT}
        self.layers = [{"pk": 5, "name": "manual"}]
        self.client.post.side_effect = lambda endpoint, body: dict(body, pk=6)
        self.out = redirect_stdout(io.StringIO())
        self.out.__enter__()
        self.addCleanup(self.out.__exit__, None, None, None)

    def test_new_segmentation_and_readback(self, read):
        row = {"mask": line()["mask"], "baseline": [[360, 70], [12, 70]], "content": TEXT}
        read.return_value = [row]
        self.client.items.side_effect = [[self.part], [], self.layers, [], [line()], [self.saved]]
        worker.run(self.client, 2)
        endpoint, payload = self.client.post.call_args.args
        self.assertEqual(endpoint, PART + "lines/bulk_create/")
        self.assertEqual(payload["lines"][0]["document_part"], 3)
        self.assertEqual(
            payload["lines"][0]["transcriptions"], [{"transcription": 6, "content": TEXT}]
        )
        self.assertEqual(self.client.post.call_count, 2)

    def test_original_lines_only_get_new_text(self, read):
        read.return_value = [{"line": 17, "content": TEXT}]
        self.client.items.side_effect = [
            [self.part],
            [line()],
            self.layers,
            [line()],
            [line()],
            [self.saved],
        ]
        worker.run(self.client, 2)
        self.client.post.assert_called_with(
            PART + "transcriptions/bulk_create/", {"lines": [self.saved]}
        )

    def test_reject_changed_layout_and_bad_readback(self, read):
        read.return_value = [{"line": 17, "content": TEXT}]
        self.client.items.side_effect = [[self.part], [line()], self.layers, [line(18)]]
        with self.assertRaisesRegex(BridgeError, "changed"):
            worker.run(self.client, 2)
        self.assertEqual(self.client.post.call_count, 1)
        self.client.items.side_effect = [[self.part], [line()], self.layers, [line()], [line()], []]
        with self.assertRaisesRegex(BridgeError, "readback"):
            worker.run(self.client, 2)

    def test_dry_run_and_failed_preflight_do_not_write(self, read):
        read.return_value = [{"line": 17, "content": TEXT}]
        self.client.items.side_effect = [[self.part], [line()]]
        worker.run(self.client, 2, dry_run=True)
        self.client.items.side_effect = [
            [self.part, dict(self.part, pk=4, order=1, image=None)],
            [line()],
        ]
        with self.assertRaises(BridgeError):
            worker.run(self.client, 2)
        self.client.post.assert_not_called()

    def test_no_reuse_of_layer_id(self, read):
        read.return_value = [{"line": 17, "content": TEXT}]
        self.client.items.side_effect = [[self.part], [line()], self.layers]
        self.client.post.side_effect = lambda endpoint, body: dict(body, pk=5)
        with self.assertRaisesRegex(BridgeError, "new transcription"):
            worker.run(self.client, 2)
        self.assertEqual(self.client.post.call_count, 1)
