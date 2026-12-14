"""Move the changelog fragments in changelog.d/ into the Unreleased section of CHANGELOG.md.

Fragments go in oldest first, by the date git first saw each (files git does not know yet go last, by name), at the
top of the section, in front of any entry written there directly. Each fragment is deleted once it is in.
With --check, print what would be added and change nothing."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HEADING = "## Unreleased\n"


def fragments(folder: Path) -> list[Path]:
    def first_seen(path: Path) -> tuple[int, str]:
        out = subprocess.run(["git", "log", "--diff-filter=A", "--format=%ct", "--", str(path)], cwd=folder,
                             capture_output=True, text=True, check=False).stdout.split()
        return (int(out[-1]) if out else sys.maxsize, path.name)

    return sorted((p for p in folder.glob("*.md") if p.name != "README.md"), key=first_seen)


def collect(changelog: Path, folder: Path, *, check: bool = False) -> list[Path]:
    found = fragments(folder)
    entries = [p.read_text(encoding="utf-8").strip() for p in found]
    for path, entry in zip(found, entries):
        if not entry.startswith("- "):
            raise SystemExit(f"{path.name}: an entry starts with '- '")
    if check or not found:
        for entry in entries:
            print(entry, end="\n\n")
        return found
    text = changelog.read_text(encoding="utf-8")
    if HEADING not in text:
        raise SystemExit(f"{changelog.name} has no '{HEADING.strip()}' section")
    head, rest = text.split(HEADING, 1)
    added = "\n\n".join(entries) + "\n"
    rest = rest.lstrip("\n")
    changelog.write_text(head + HEADING + "\n" + added + ("\n" + rest if rest else ""), encoding="utf-8")
    for path in found:
        path.unlink()
    return found


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true", help="print the entries, change nothing")
    args = parser.parse_args(argv)
    done = collect(ROOT / "CHANGELOG.md", ROOT / "changelog.d", check=args.check)
    print(f"{len(done)} fragment(s) {'found' if args.check else 'moved into CHANGELOG.md'}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
