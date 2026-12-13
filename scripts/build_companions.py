"""Build the five companion packages (heocr.models.COMPANIONS) from ``companions/``, after scripts/fetch_models.py staged them.

    python scripts/fetch_models.py && python scripts/build_companions.py --out dist-companions   # the release build
    python scripts/fetch_models.py --notices-only && python scripts/build_companions.py --wheel --out dist-companions
        # CI and development without the model files: the wheels install, and heocr falls back as without its models

heocr requires each companion at its exact version, so an install of heocr from a checkout needs them:
``pip install --find-links dist-companions -e .``. A release build checks every companion it uploads with
``fetch_models.py --check-wheel`` and ``--check-sdist``, which refuse one without all of its files.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from heocr.models import COMPANIONS  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=ROOT / "dist-companions")
    parser.add_argument("--wheel", action="store_true", help="wheels only, no source distributions")
    args = parser.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    for package, companion in sorted(COMPANIONS.items()):
        source = ROOT / "companions" / package
        if not (source / "src" / package / "manifest.json").is_file():
            raise SystemExit(f"build_companions: {package} is not staged; run scripts/fetch_models.py first")
        shutil.rmtree(source / "build", ignore_errors=True)
        command = [sys.executable, "-m", "build", "--outdir", str(args.out), *(["--wheel"] if args.wheel else []), str(source)]
        run = subprocess.run(command, capture_output=True, text=True)
        if run.returncode:
            raise SystemExit(f"build_companions: building {companion.name} failed:\n{run.stdout[-2000:]}{run.stderr[-2000:]}")
        shutil.rmtree(source / "build", ignore_errors=True)
        for info in (source / "src").glob("*.egg-info"):
            shutil.rmtree(info)
        print(f"build_companions: {companion.name} {companion.version}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
