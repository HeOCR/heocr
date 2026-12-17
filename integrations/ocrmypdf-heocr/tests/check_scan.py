"""Manual integration check for pages 8–9 of the public-domain scan in README."""

import re
import subprocess
import sys
import unicodedata
from pathlib import Path
from tempfile import TemporaryDirectory

import pikepdf


def extract(path, *args):
    return subprocess.check_output(
        ["pdftotext", "-enc", "UTF-8", *args, str(path), "-"]
    ).decode("utf-8")


def tokens(text):
    # Poppler adds directional controls, and spacing around punctuation varies.
    text = "".join(c for c in text if unicodedata.category(c) not in ("Cf", "Mn"))
    return re.findall(r"[א-ת]+|\d+|[a-zA-Z]+", text)


def verify(pdf, sidecar):
    with pikepdf.open(pdf) as output:
        if "HeOCR" not in str(output.docinfo.get("/Creator", "")):
            raise ValueError("Unexpected OCR engine")
    pages = extract(pdf).rstrip("\f\n").split("\f")
    reference = sidecar.read_text(encoding="utf-8").rstrip("\f\n").split("\f")
    if len(pages) != 2 or len(reference) != 2:
        raise ValueError("Expected two output pages and two sidecar pages")
    phrases = ["כחפצך כן תעשה", "אני אינני מבין"]
    for n, (page, expected, phrase) in enumerate(zip(pages, reference, phrases), 1):
        found = tokens(page)
        if found != tokens(expected):
            raise ValueError(f"Page {n}: word sequence differs from the OCR sidecar")
        # At 92 dpi these bands enclose the two printed lines in this scan.
        y = (112, 132)[n - 1]
        band = extract(
            pdf,
            "-f",
            str(n),
            "-l",
            str(n),
            "-r",
            "92",
            "-x",
            "30",
            "-y",
            str(y),
            "-W",
            "330",
            "-H",
            "21",
        )
        if phrase not in " ".join(found) or phrase not in " ".join(tokens(band)):
            raise ValueError(f"Page {n}: Hebrew phrase missing or misplaced")
        print(f"Page {n}: {len(found)} tokens in order, found {phrase!r}")


def check(book):
    with TemporaryDirectory() as folder:
        work = Path(folder)
        source, pdf, sidecar = (
            work / name for name in ("in.pdf", "out.pdf", "ocr.txt")
        )
        with pikepdf.open(book) as original, pikepdf.new() as sample:
            sample.pages.extend(original.pages[7:9])
            sample.save(source)
        if extract(source).strip():
            raise ValueError("Expected an image-only input")
        subprocess.run(
            [
                "ocrmypdf",
                "--plugin",
                "ocrmypdf_heocr",
                "-l",
                "heb",
                "--sidecar",
                sidecar,
                source,
                pdf,
            ],
            check=True,
        )
        verify(pdf, sidecar)


if __name__ == "__main__":
    check(Path(sys.argv[1]))
