"""Run only the page recognition step in the isolated HeOCR environment."""

import sys

from . import HeOcrEngine

if __name__ == "__main__":
    if sys.argv[1:] == ["--version"]:
        print(HeOcrEngine.version())
    else:
        source, hocr, sidecar = sys.argv[1:]
        HeOcrEngine.generate_hocr(source, hocr, sidecar, None)
