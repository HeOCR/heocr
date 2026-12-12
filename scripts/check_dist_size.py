"""Fail the release build when a wheel or sdist is too big for PyPI, with a margin.

PyPI refuses a file over the project's upload limit (100 MiB, 104,857,600 bytes, by default: pypi/warehouse
``MAX_FILESIZE``). heocr bundles its models in the wheel and the sdist, so each bundled model brings a release
closer to that limit. This check fails at 98 MB (98,000,000 bytes), well before PyPI would refuse the upload, so
that the next model is a decision (fetch it on first need, or ask PyPI to raise the limit) and not a failed release.

    python scripts/check_dist_size.py dist/*.whl dist/*.tar.gz
"""

from __future__ import annotations

import sys
from pathlib import Path

LIMIT = 98_000_000  # bytes; PyPI's own default limit is 100 MiB (104,857,600)
PYPI_LIMIT = 100 * 1024 * 1024


def main(argv: list[str]) -> int:
    if not argv:
        print("check_dist_size: no files given", file=sys.stderr)
        return 2
    failed = False
    for name in argv:
        size = Path(name).stat().st_size
        over = size > LIMIT
        failed |= over
        print(f"check_dist_size: {Path(name).name} {size:,} bytes; {'OVER' if over else 'under'} the {LIMIT:,}-byte "
              f"limit by {abs(LIMIT - size):,} (PyPI refuses above {PYPI_LIMIT:,})")
    if failed:
        print("check_dist_size: a file is over 98 MB. Decide before releasing: fetch a model on first need, "
              "or ask PyPI for a higher upload limit.", file=sys.stderr)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
