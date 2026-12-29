"""The native uploader can start before the first call to InferenceSession."""

import ast
import hashlib
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import heocr


# The fake runtime observes the switch at import, before Python can call any API.
# Stop at session construction so these processes need neither a model nor Tesseract.
RUNTIME = """
import os

if os.environ.get("ORT_DISABLE_TELEMETRY") != "1":
    raise SystemExit("telemetry enabled at import")
disabled = False

def disable_telemetry_events():
    global disabled
    disabled = True

class SessionOptions:
    pass

def InferenceSession(*args, **kwargs):
    if not disabled:
        raise SystemExit("telemetry enabled at session creation")
    print("private session", flush=True)
    raise SystemExit(0)
"""

DRIVER = """
import multiprocessing
import sys

def extract():
    import heocr
    heocr.extract("page.txt", crnn_model="model", crnn_sha256=sys.argv[2])
    raise AssertionError("no session")

if __name__ == "__main__":
    if sys.argv[1] == "spawn":
        child = multiprocessing.get_context("spawn").Process(target=extract)
        child.start()
        child.join()
        raise SystemExit(child.exitcode)
    extract()
"""


class RuntimePrivacyTest(unittest.TestCase):
    def test_only_the_private_loader_can_import_onnxruntime(self):
        package = Path(heocr.__file__).parent
        imports = set()
        for path in package.rglob("*.py"):
            for node in ast.walk(ast.parse(path.read_bytes())):
                if isinstance(node, ast.Import):
                    names = [alias.name for alias in node.names]
                elif isinstance(node, ast.ImportFrom):
                    names = [node.module or ""]
                else:
                    continue
                if any(name.split(".")[0] == "onnxruntime" for name in names):
                    imports.add(path.relative_to(package).as_posix())
        self.assertEqual(imports, {"_onnx.py"})

    def test_already_loaded_runtime_still_gets_the_python_switch(self):
        from heocr._onnx import runtime

        loaded = Mock()
        with patch.dict(sys.modules, {"onnxruntime": loaded}), patch.dict(os.environ, ORT_DISABLE_TELEMETRY="0"):
            self.assertIs(runtime(), loaded)
            loaded.disable_telemetry_events.assert_called_once_with()
            self.assertEqual(os.environ.get("ORT_DISABLE_TELEMETRY"), "1")

    def test_api_cli_and_spawned_worker_disable_before_import_and_session(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder / "onnxruntime.py").write_text(RUNTIME, encoding="utf-8")
            (folder / "driver.py").write_text(DRIVER, encoding="utf-8")
            (folder / "page.txt").write_bytes(b"Invented page")
            (folder / "model").write_bytes(b"stand-in")
            digest = hashlib.sha256(b"stand-in").hexdigest()
            paths = os.pathsep.join((tmp, str(Path(heocr.__file__).resolve().parents[1])))
            env = dict(os.environ, PYTHONPATH=paths, HEOCR_NO_UPDATE_CHECK="1", ORT_DISABLE_TELEMETRY="0")
            for args in (["driver.py", "api", digest], ["driver.py", "spawn", digest],
                         ["-m", "heocr", "page.txt", "--crnn-model", "model", "--crnn-sha256", digest]):
                with self.subTest(args=args[:2]):
                    result = subprocess.run([sys.executable, *args], cwd=tmp, env=env, capture_output=True,
                                            text=True, timeout=60)
                    self.assertEqual(result.returncode, 0, result.stderr)
                    self.assertIn("private session", result.stdout)
