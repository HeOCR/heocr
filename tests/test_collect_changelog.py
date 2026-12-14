"""scripts/collect_changelog.py: fragments move into the Unreleased section, in the order git first saw them."""

import importlib.util
import subprocess
import tempfile
import unittest
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "collect_changelog.py"
spec = importlib.util.spec_from_file_location("collect_changelog", SCRIPT)
collect_changelog = importlib.util.module_from_spec(spec)
spec.loader.exec_module(collect_changelog)


def git(folder, *args):
    subprocess.run(["git", *args], cwd=folder, check=True, capture_output=True,
                   env={"GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@example.invalid", "GIT_COMMITTER_NAME": "t",
                        "GIT_COMMITTER_EMAIL": "t@example.invalid", "PATH": "/usr/bin:/bin:/usr/local/bin:/opt/homebrew/bin",
                        "GIT_CONFIG_GLOBAL": "/dev/null", "GIT_CONFIG_NOSYSTEM": "1"})


class CollectTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.folder = self.root / "changelog.d"
        self.folder.mkdir()
        (self.folder / "README.md").write_text("how to\n")
        self.changelog = self.root / "CHANGELOG.md"
        self.changelog.write_text("# Changelog\n\n## Unreleased\n\n- **Written directly.**\n\n## 1.0\n\n- **Old.**\n")
        git(self.root, "init", "-q")

    def add(self, name, text, when):
        (self.folder / name).write_text(text)
        git(self.root, "add", "-A")
        subprocess.run(["git", "commit", "-q", "-m", name, f"--date={when}"], cwd=self.root, check=True, capture_output=True,
                       env={"GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@example.invalid", "GIT_COMMITTER_NAME": "t",
                            "GIT_COMMITTER_EMAIL": "t@example.invalid", "GIT_COMMITTER_DATE": when,
                            "PATH": "/usr/bin:/bin:/usr/local/bin:/opt/homebrew/bin",
                            "GIT_CONFIG_GLOBAL": "/dev/null", "GIT_CONFIG_NOSYSTEM": "1"})

    def test_oldest_first_then_deleted(self):
        self.add("zeta.md", "- **First in.**\n", "2026-01-01T00:00:00")
        self.add("alpha.md", "- **Second in.**\n", "2026-01-02T00:00:00")
        moved = collect_changelog.collect(self.changelog, self.folder)
        self.assertEqual([p.name for p in moved], ["zeta.md", "alpha.md"])
        self.assertEqual(self.changelog.read_text(),
                         "# Changelog\n\n## Unreleased\n\n- **First in.**\n\n- **Second in.**\n\n- **Written directly.**\n\n"
                         "## 1.0\n\n- **Old.**\n")
        self.assertEqual(sorted(p.name for p in self.folder.iterdir()), ["README.md"])

    def test_check_changes_nothing(self):
        self.add("one.md", "- **One.**\n", "2026-01-01T00:00:00")
        before = self.changelog.read_text()
        collect_changelog.collect(self.changelog, self.folder, check=True)
        self.assertEqual(self.changelog.read_text(), before)
        self.assertTrue((self.folder / "one.md").exists())

    def test_entry_must_be_a_list_item(self):
        self.add("bad.md", "No dash.\n", "2026-01-01T00:00:00")
        with self.assertRaises(SystemExit):
            collect_changelog.collect(self.changelog, self.folder)


if __name__ == "__main__":
    unittest.main()
