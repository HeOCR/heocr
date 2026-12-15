import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from heocr import _updates as updates


class UpdateTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.enterContext(patch("heocr.models.user_cache_dir", return_value=Path(temp.name)))
        self.enterContext(patch.dict(os.environ, HEOCR_NO_UPDATE_CHECK=""))
        self.enterContext(patch.object(updates, "_next", 0))
        self.clock = self.enterContext(patch.object(updates.time, "time", return_value=200000))
        self.conn = self.enterContext(patch("http.client.HTTPSConnection"))
        self.response = self.conn.return_value.getresponse.return_value
        self.response.status = 200
        self.response.read.return_value = b'{"tag_name":"v999.4.16"}'

    def test_daily_shared_even_across_process_restarts(self):
        with patch("heocr.__version__", "0.4.9"), patch("sys.stderr", new_callable=io.StringIO) as err:
            updates.check().join()
            updates._next = 0
            self.assertIsNone(updates.check())
            self.assertEqual(err.getvalue(), "HeOCR 999.4.16 is available. Upgrade with pip install -U heocr\n")
        self.conn.assert_called_once_with("api.github.com", timeout=2)
        self.conn.return_value.request.assert_called_once_with(
            "GET", "/repos/HeOCR/heocr/releases/latest", headers={"User-Agent": "research-crawler/1.0"})
        self.clock.return_value += 86400
        self.response.status = 301
        updates.check().join()
        self.assertEqual(self.conn.call_count, 2)

    def test_disabled_skips_io(self):
        os.environ["HEOCR_NO_UPDATE_CHECK"] = "1"
        with patch.object(updates, "_reserve") as claim:
            self.assertIsNone(updates.check())
            claim.assert_not_called()
            self.conn.assert_not_called()

    def test_failures_stay_silent_and_consume_attempt(self):
        self.conn.side_effect = OSError
        with patch("sys.stderr", new_callable=io.StringIO) as err:
            updates.check().join()
            updates._next = 0
            self.assertIsNone(updates.check())
            self.assertEqual(err.getvalue(), "")
        self.conn.assert_called_once()

    def test_invalid_or_not_newer(self):
        with patch("sys.stderr", new_callable=io.StringIO) as err:
            for tag in ("v0.4.16", "v0.4.9", "v0.4.17rc1", "v0.4.17\nunsafe", "bad", None):
                self.response.read.return_value = json.dumps({"tag_name": tag}).encode()
                updates._notify("0.4.16")
            self.assertEqual(err.getvalue(), "")

    def test_cli_and_library_share_the_reservation(self):
        import heocr
        from heocr import cli

        with patch("sys.stderr", new_callable=io.StringIO) as err, patch("sys.stdout", new_callable=io.StringIO) as out:
            with self.assertRaises(SystemExit) as exit_code:
                cli.main(["--version"])
            self.assertEqual(exit_code.exception.code, 0)
            self.assertEqual(out.getvalue().strip(), "heocr " + heocr.__version__)
            updates._next = 0
            heocr.extract(b"Hello", ocr=False)
            self.assertEqual(self.conn.call_count, 1)
            self.assertIn("pip install -U heocr", err.getvalue())
