"""Fail the release build when a wheel or sdist is too big for PyPI, with a margin.

PyPI refuses a file over the project's upload limit (100 MiB, 104,857,600 bytes, by default: pypi/warehouse
``MAX_FILESIZE``). Since 0.4.15 the bundled models are in five companion packages (heocr.models.COMPANIONS), each
planned to stay under 60 MB so that any one model can about double. This check warns above 60 MB (60,000,000 bytes),
the point to split a companion or plan a new one, and fails at 98 MB (98,000,000 bytes), well before PyPI would refuse
the upload, so that a growing model is a decision and not a failed release.

    python scripts/check_dist_size.py dist/*.whl dist/*.tar.gz dist-companions/*
"""

from __future__ import annotations

import sys
from pathlib import Path

LIMIT = 98_000_000  # bytes; PyPI's own default limit is 100 MiB (104,857,600)
WARN = 60_000_000  # bytes; the size each companion is planned to stay under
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
        if WARN < size <= LIMIT:
            # A GitHub Actions warning annotation, shown on the run's summary page.
            print(f"::warning title=Package over 60 MB::{Path(name).name} is {size:,} bytes, over the planned "
                  f"{WARN:,}. Plan a split or a new companion before it reaches {LIMIT:,}.")
    if failed:
        print("check_dist_size: a file is over 98 MB. Decide before releasing: fetch a model on first need, "
              "or ask PyPI for a higher upload limit.", file=sys.stderr)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
