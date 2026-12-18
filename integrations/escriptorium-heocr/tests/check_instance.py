"""Opt-in write test against a disposable, two-page local eScriptorium document."""

import argparse
import os
import subprocess
from urllib.parse import urlsplit

from escriptorium_heocr.api import Client


def snapshot(api, base):
    parts = sorted(api.items(base + "parts/"), key=lambda p: p["order"])
    if len(parts) != 2:
        raise SystemExit("Prepare a two-page public-domain document.")
    layers = {item["pk"] for item in api.items(base + "transcriptions/")}
    pages = []
    for part in parts:
        path = base + f"parts/{part['pk']}/"
        lines = sorted(api.items(path + "lines/"), key=lambda row: row["order"])
        texts = {
            (row["transcription"], row["line"]): row["content"]
            for row in api.items(path + "transcriptions/")
        }
        pages.append((lines, texts))
    return layers, pages


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("site")
    parser.add_argument("document", type=int)
    args = parser.parse_args()
    if urlsplit(args.site).hostname not in ("localhost", "127.0.0.1", "::1"):
        parser.error("Use a disposable loopback server.")
    token = os.environ["ESCRIPTORIUM_TOKEN"]
    api = Client(args.site, token)
    base = f"api/documents/{args.document}/"
    before, pages = snapshot(api, base)
    if pages[0][0] or not pages[1][0] or not pages[1][1]:
        parser.error("Use a fresh first page and an already transcribed second page.")

    def invoke(*flags):
        result = subprocess.run(
            ["escriptorium-heocr", args.site, str(args.document), *flags],
            capture_output=True,
        )
        if token.encode() in result.stdout + result.stderr or result.returncode:
            raise SystemExit("Worker failed or exposed the API token. Output suppressed.")

    invoke("--dry-run")
    if (before, pages) != snapshot(api, base):
        raise SystemExit("Dry run changed the document.")
    invoke()
    after, saved = snapshot(api, base)
    if not before < after or len(after - before) != 1:
        raise SystemExit("Expected exactly one new layer.")
    layer = (after - before).pop()
    if not saved[0][0] or saved[1][0] != pages[1][0]:
        raise SystemExit("Missing new lines or existing segmentation changed.")
    for (_, old), (lines, texts) in zip(pages, saved):
        if any(texts.get(key) != value for key, value in old.items()):
            raise SystemExit("An earlier transcription changed.")
        if any(not texts.get((layer, line["pk"])) for line in lines):
            raise SystemExit("Missing transcription.")
    print("Dry run, new layer, line readback and existing content passed.")


if __name__ == "__main__":
    main()
