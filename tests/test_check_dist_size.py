import importlib.util
import tempfile
import unittest
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "check_dist_size.py"
spec = importlib.util.spec_from_file_location("check_dist_size", SCRIPT)
check_dist_size = importlib.util.module_from_spec(spec)
spec.loader.exec_module(check_dist_size)


class CheckDistSizeTest(unittest.TestCase):
    def test_a_file_at_the_limit_passes_and_one_byte_over_fails(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            ok, big = Path(folder) / "ok.whl", Path(folder) / "big.whl"
            with ok.open("wb") as f:
                f.truncate(check_dist_size.LIMIT)
            with big.open("wb") as f:
                f.truncate(check_dist_size.LIMIT + 1)
            self.assertEqual(check_dist_size.main([str(ok)]), 0)
            self.assertEqual(check_dist_size.main([str(ok), str(big)]), 1)

    def test_a_file_over_60_mb_warns_but_passes(self) -> None:
        import contextlib
        import io

        with tempfile.TemporaryDirectory() as folder:
            big = Path(folder) / "heocr_models_x-1.0.0-py3-none-any.whl"
            with big.open("wb") as f:
                f.truncate(check_dist_size.WARN + 1)
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                self.assertEqual(check_dist_size.main([str(big)]), 0)
            self.assertIn("::warning title=Package over 60 MB::", out.getvalue())
            with big.open("wb") as f:
                f.truncate(check_dist_size.WARN)
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                self.assertEqual(check_dist_size.main([str(big)]), 0)
            self.assertNotIn("::warning", out.getvalue())

    def test_the_margin_is_below_pypis_limit(self) -> None:
        self.assertLess(check_dist_size.LIMIT, check_dist_size.PYPI_LIMIT)
        self.assertEqual(check_dist_size.main([]), 2)


if __name__ == "__main__":
    unittest.main()
