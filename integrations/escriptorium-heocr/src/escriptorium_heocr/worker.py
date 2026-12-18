"""One-shot worker. No writes until all pages have been read successfully."""

import argparse
import os
import sys
from uuid import uuid4

from .api import BridgeError, Client
from .recognize import recognize


def _ordered(items):
    rows = list(items)
    if any(type(row.get("pk")) is not int or row["pk"] < 1 for row in rows):
        raise BridgeError("Missing object ID.")
    if len({row["pk"] for row in rows}) != len(rows):
        raise BridgeError("Repeated object ID. Check for concurrent edits.")
    return sorted(rows, key=lambda row: row["order"])


def _layout(client, part):
    return _ordered(client.items(part + "lines/"))


def _post_page(client, base, pk, previous, rows, layer):
    path = base + f"parts/{pk}/"
    if _layout(client, path) != previous:
        raise BridgeError("Page segmentation changed during OCR.")
    if previous:
        batch = [dict(row, transcription=layer) for row in rows]
        client.post(path + "transcriptions/bulk_create/", {"lines": batch})
    else:
        batch = [
            {
                "document_part": pk,
                "order": order,
                "mask": row["mask"],
                "baseline": row["baseline"],
                "transcriptions": [{"transcription": layer, "content": row["content"]}],
            }
            for order, row in enumerate(rows)
        ]
        client.post(path + "lines/bulk_create/", {"lines": batch})
    lines = _layout(client, path)
    if previous:
        if lines != previous:
            raise BridgeError("Existing line layout changed while writing text.")
    else:
        geometry = [(line["mask"], line["baseline"]) for line in lines]
        if geometry != [(row["mask"], row["baseline"]) for row in rows]:
            raise BridgeError("Line geometry or reading order changed on the server.")

    saved = list(client.items(path + f"transcriptions/?transcription={layer}"))
    actual = {row["line"]: row["content"] for row in saved if row["transcription"] == layer}
    expected = {line["pk"]: row["content"] for line, row in zip(lines, rows, strict=True)}
    if len(saved) != len(rows) or actual != expected:
        raise BridgeError("Transcription readback differed from the local result.")


def run(client, document, *, dry_run=False):
    base = f"api/documents/{document}/"
    parts = _ordered(client.items(base + "parts/"))
    plans = []
    for part in parts:
        pk = part["pk"]
        path = base + f"parts/{pk}/"
        image = part.get("image")
        if not image or not image.get("uri"):
            raise BridgeError(f"Part {pk} has no page image.")
        lines = _layout(client, path)
        try:
            rows = recognize(client.image(image["uri"]), image.get("size"), lines)
        except BridgeError as exc:
            raise BridgeError(f"Part {pk}: {exc}") from None
        if rows:
            plans.append((pk, lines, rows))
        else:
            print(f"Part {pk} is blank.", file=sys.stderr)
    if not plans:
        raise BridgeError("No text pages to transcribe.")
    count = sum(len(rows) for _, _, rows in plans)
    if dry_run:
        print(f"Dry run found {count} lines on {len(plans)} text pages. No writes.")
        return
    # Some eScriptorium versions return the old layer on a name collision.
    # A unique name also avoids archived names omitted from the list endpoint.
    name = "HeOCR " + uuid4().hex
    endpoint = base + "transcriptions/"
    before = list(client.items(endpoint))
    if any(item["name"] == name for item in before):
        raise BridgeError("Layer already exists.")
    created = client.post(endpoint, {"name": name})
    layer = created["pk"]
    if (
        type(layer) is not int
        or layer < 1
        or created["name"] != name
        or created.get("archived")
        or any(item["pk"] == layer for item in before)
    ):
        raise BridgeError("Could not verify a new transcription layer.")
    print(f"Created layer {layer} ({name}).", flush=True)
    for pk, lines, rows in plans:
        _post_page(client, base, pk, lines, rows, layer)
    print(f"Verified {count} lines on {len(plans)} text pages.")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("site", help="eScriptorium site root, including any URL prefix")
    parser.add_argument("document", type=int, help="numeric document ID")
    parser.add_argument(
        "--dry-run", action="store_true", help="run OCR without writing to eScriptorium"
    )
    args = parser.parse_args(argv)
    if args.document <= 0:
        parser.error("document must be a positive ID")
    # Do not pass the API credential to local OCR subprocesses.
    token = os.environ.pop("ESCRIPTORIUM_TOKEN", None)
    os.environ["HEOCR_NO_UPDATE_CHECK"] = "1"
    os.environ["HF_HUB_OFFLINE"] = "1"
    try:
        run(Client(args.site, token), args.document, dry_run=args.dry_run)
    except BridgeError as exc:
        print(f"escriptorium-heocr: {exc}", file=sys.stderr)
        return 1
    except Exception as exc:
        # URLs, response bodies and third-party exceptions may contain secrets.
        print(
            f"escriptorium-heocr: {type(exc).__name__} while processing document.",
            file=sys.stderr,
        )
        return 1
    return 0
