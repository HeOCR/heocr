"""Opt-in test against a disposable, explicitly configured localhost Immich."""

import argparse
import io
import os
from pathlib import Path

import httpx
from PIL import Image, ImageChops, ImageDraw

from synth.scenes import scene


def upload(client, name, data):
    date = "2026-01-01T01:02:03.000Z"
    fields = dict(deviceAssetId=name, deviceId="synthetic", fileCreatedAt=date, fileModifiedAt=date)
    result = client.post("assets", data=fields, files={"assetData": (name + ".jpg", data, "image/jpeg")})
    return result.raise_for_status().json()["id"]


def polygon(row, size):
    return [(round(row[f"x{i}"] * size[0]), round(row[f"y{i}"] * size[1])) for i in range(1, 5)]


def verify(client, name, asset, data, word, ink, output):
    rows = client.get(f"assets/{asset}/ocr").raise_for_status().json()
    hits = client.post("search/metadata", json={"ocr": word}).raise_for_status().json()["assets"]["items"]
    if [item["id"] for item in hits] != [asset]:
        raise RuntimeError(f"Expected only {name} for {word}. Check that OCR jobs finished on the empty demo.")
    target, = [row for row in rows if row["text"] == word]
    mask = Image.new("L", ink.size)
    ImageDraw.Draw(mask).polygon(polygon(target, ink.size), fill=255)
    pixels = ink.width * ink.height
    covered = pixels - ImageChops.multiply(ink, mask).histogram()[0]
    coverage = covered / (pixels - ink.histogram()[0])
    left, top, right, bottom = ink.getbbox()
    area_ratio = (pixels - mask.histogram()[0]) / ((right - left) * (bottom - top))
    print(f"{name} {word} found, {coverage:.1%} ink covered, box / ink extent area {area_ratio:.2f}")
    if output:
        with Image.open(io.BytesIO(data)) as photo:
            for row in rows:
                ImageDraw.Draw(photo).polygon(polygon(row, photo.size), outline="red", width=4)
            photo.save(output / (name + "-overlay.png"))
    if coverage < 0.95 or area_ratio > 2:
        raise RuntimeError(f"{name} overlay missed the word or covered too much background")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("font", help="Hebrew TrueType font for Pillow with libraqm")
    parser.add_argument("--verify", nargs=2, metavar=("SIGN_ID", "RECEIPT_ID"))
    parser.add_argument("--overlays", type=Path, help="existing output directory")
    args = parser.parse_args()
    port = int(os.environ.get("IMMICH_PORT", "2283"))
    headers = {"x-api-key": os.environ["IMMICH_DEMO_KEY"]}
    with httpx.Client(base_url=f"http://127.0.0.1:{port}/api/", headers=headers, trust_env=False) as client:
        ids = []
        for index, name in enumerate(("sign", "receipt")):
            data, word, ink = scene(name, args.font)
            if args.verify:
                verify(client, name, args.verify[index], data, word, ink, args.overlays)
            else:
                ids.append(upload(client, name, data))
        if ids:
            print("After local OCR finishes, repeat with --verify", *ids)


if __name__ == "__main__":
    main()
