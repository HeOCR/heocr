import tomllib
import unittest
from pathlib import Path

import heocr


class VersionTest(unittest.TestCase):
    def test_import_version_matches_package(self) -> None:
        project = Path(__file__).resolve().parents[1] / "pyproject.toml"
        with project.open("rb") as stream:
            version = tomllib.load(stream)["project"]["version"]
        self.assertEqual(heocr.__version__, version)


if __name__ == "__main__":
    unittest.main()
