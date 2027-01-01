"""Filter Hebrew words on stdin through stock Tesseract. Run only as an isolated child."""

import ctypes as c
import ctypes.util
from pathlib import Path
import sys


def main():
    name = ctypes.util.find_library("tesseract") if sys.platform != "win32" else None
    if not name and sys.platform == "darwin":
        name = next((str(p) for p in (Path("/opt/homebrew/lib/libtesseract.dylib"),
                                      Path("/usr/local/lib/libtesseract.dylib")) if p.is_file()), None)
    if not name:
        return
    lib = c.CDLL(name)
    lib.TessBaseAPICreate.restype = c.c_void_p
    lib.TessBaseAPIInit3.argtypes = (c.c_void_p, c.c_char_p, c.c_char_p)
    lib.TessBaseAPIIsValidWord.argtypes = (c.c_void_p, c.c_char_p)
    lib.TessBaseAPIDelete.argtypes = (c.c_void_p,)
    lib.TessBaseAPIDelete.restype = None
    api = lib.TessBaseAPICreate()
    if not api:
        return
    try:
        if lib.TessBaseAPIInit3(api, None, b"heb") == 0:
            for word in sys.stdin.buffer:
                if lib.TessBaseAPIIsValidWord(api, word.strip()):
                    sys.stdout.buffer.write(word.strip() + b"\n")
    finally:
        lib.TessBaseAPIDelete(api)


if __name__ == "__main__":
    main()
