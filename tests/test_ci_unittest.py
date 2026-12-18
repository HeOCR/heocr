"""Exercise the Mac CI launcher against a tiny, isolated unittest tree."""

from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "ci_unittest.py"


class CiUnittestTest(unittest.TestCase):
    def run_tree(self, second, *options):
        with tempfile.TemporaryDirectory() as root:
            tests = Path(root) / "tests"
            tests.mkdir()
            (tests / "__init__.py").touch()
            (tests / "test_first.py").write_text(
                "import unittest\n"
                "class First(unittest.TestCase):\n"
                "    def test_one(self): pass\n"
                "    def test_two(self): self.skipTest('fixture')\n", encoding="utf-8")
            (tests / "test_ocr_second.py").write_text(second, encoding="utf-8")
            return subprocess.run([sys.executable, "-I", str(SCRIPT), "--workers", "2", *options], cwd=root,
                                  capture_output=True, text=True, timeout=60)

    def test_discovery_preserves_imported_cases_and_skips(self):
        result = self.run_tree("from tests.test_first import First\n")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("Ran 4 tests", result.stdout)
        self.assertIn("2 skipped", result.stdout)

    def test_mac_shards_partition_discovery(self):
        second = "import unittest\nclass Second(unittest.TestCase):\n    def test_one(self): pass\n"
        for shard, module, count in (("1", "test_ocr_second", 1), ("2", "test_first", 2)):
            with self.subTest(shard=shard):
                result = self.run_tree(second, "--shard", shard)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn("tests." + module, result.stdout)
                self.assertIn(f"Ran {count} tests", result.stdout)

    def test_failure_is_reported_and_fails_the_job(self):
        result = self.run_tree("import unittest\nclass Second(unittest.TestCase):\n"
                               "    def test_failure(self): self.fail('expected failure')\n")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Ran 3 tests", result.stdout)
        self.assertIn("AssertionError: expected failure", result.stderr)

    def test_import_error_is_not_silently_skipped(self):
        result = self.run_tree("raise ImportError('discovery probe')\n")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("ImportError: discovery probe", result.stderr)
