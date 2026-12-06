"""Generate the invented Hebrew form grids for the cell-ruling DEV gate.

From an outside retest: "a ruling crossing an empty cell; the cell’s own line
drawn a few points inside it; the outcome was a comment cell filled with
ruling marks on a 300 dpi rendering."

Run as ``python -m tests.synth.dev4_rulings`` from the checkout. Requires
Pango, Fontconfig and the checked Noto Sans Hebrew font. Input text is invented
here. Keep the ordered IDs and exact image and gold hashes with the run.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import random
import subprocess
import tempfile
from itertools import product
from pathlib import Path
from xml.sax.saxutils import escape

from PIL import Image, ImageDraw, ImageFilter

SEED = "tbl-dev4-20261206"
FONT = "Noto Sans Hebrew"
FONT_SHA = "7ef36a2c3593758cdb622e1bdef4f84523e92fbc3ccc667438dd80ff54c2de88"
DPI = 200
WIDTH, HEIGHT = 1654, 2339
XS = (90, 515, 805, WIDTH - 90)
ROW_HEIGHT = 144  # raster pixels at 200 dpi
TONES = {"dark": (30, 70), "light": (204, 229), "faint": (230, 242)}
NOISE = ("control", "crossing", "inset")


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class Glyphs:
    def __init__(self, scratch: Path, env: dict[str, str]):
        self.scratch = scratch
        self.env = env
        self.cache: dict[tuple[str, bool], Image.Image] = {}

    def render(self, text: str, reverse: bool) -> Image.Image:
        key = text, reverse
        if key not in self.cache:
            path = self.scratch / "glyphs.png"
            subprocess.run([
                "pango-view", "--no-display", "--margin=0", f"--dpi={DPI}",
                f"--font={FONT} Medium 12", "--background=transparent",
                "--foreground=white" if reverse else "--foreground=black", f"--text={text}", f"--output={path}",
            ], env=self.env, check=True, capture_output=True)
            with Image.open(path) as source:
                image = source.convert("RGBA")
            self.cache[key] = image.crop(image.getbbox())
        return self.cache[key]


def font_env(font: Path, guard_path: Path, scratch: Path) -> dict[str, str]:
    spec = importlib.util.spec_from_file_location("fonts_guard", guard_path)
    guard = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(guard)
    guard.check(FONT)
    guard.check(font)
    if sha(font) != FONT_SHA:
        raise ValueError("font SHA-256 mismatch")
    fonts = scratch / "fonts"
    fonts.mkdir()
    (fonts / font.name).symlink_to(font.resolve(strict=True))
    config = scratch / "fonts.conf"
    config.write_text(f"<?xml version='1.0'?><fontconfig><dir>{escape(str(fonts))}</dir>"
                      f"<cachedir>{escape(str(scratch / 'cache'))}</cachedir></fontconfig>\n", encoding="utf-8")
    env = dict(os.environ, FONTCONFIG_FILE=str(config))
    match = subprocess.check_output(["fc-match", "-f", "%{file}", FONT], env=env, text=True)
    if not match or Path(match).resolve() != font.resolve():
        raise ValueError("Pango font selection did not resolve the checked font")
    return env


def cells(rng: random.Random) -> list[list[str]]:
    return [
        ["נבדקו המתקנים", "כן", ""],
        ["מצב הציוד בחדר", "", "נדרש מעקב"],
        ["כמה פריטים חסרים", str(rng.choice([0, 2, 3, 7, 12])), ""],
        ["הערת הבודק", "", "ו ך ן"],
        ["נבדקה ערכת הכלים", "", "|"],
        ["סיכום קצר", "", "בדיקה חוזרת"],
        ["מספר ערכה אחת", "1234567", ""],
        ["מספר ערכה שנייה", "2400781", ""],
        ["מקום להערה נוספת", "", ""],
    ]


def sheet(rng: random.Random, tone: str, noise: str, grid: list[list[str]], glyphs: Glyphs) -> Image.Image:
    image = Image.new("RGB", (WIDTH, HEIGHT), "white")
    draw = ImageDraw.Draw(image)
    ys = [405 + row * ROW_HEIGHT for row in range(len(grid) + 1)]
    gray = rng.randint(*TONES[tone])
    stroke = (gray,) * 3
    for x in XS:
        draw.line((x, ys[0], x, ys[-1]), fill=stroke, width=2)
    for y in ys:
        draw.line((XS[0], y, XS[-1], y), fill=stroke, width=2)
    if noise == "crossing":
        y = ys[0] + ROW_HEIGHT // 2
        draw.line((XS[0], y, XS[1], y), fill=stroke, width=2)
    elif noise == "inset":
        x = XS[0] + rng.randrange(9, 16)
        draw.line((x, ys[0], x, ys[1]), fill=stroke, width=2)

    for row, values in enumerate(grid):
        for col, text in enumerate(values):
            if not text:
                continue
            x0, x1 = XS[2 - col], XS[3 - col]
            center = ys[row] + ROW_HEIGHT // 2
            highlighted = row in (6, 7) and col == 1
            if highlighted:
                # 0.20 and 0.35 of the row, either side of the 0.25 exemption.
                band = round(ROW_HEIGHT * (0.20 if row == 6 else 0.35))
                draw.rectangle((x0 + 3, center - band // 2, x1 - 3, center + band // 2), fill=(38,) * 3)
            inset = 8 if highlighted else rng.randrange(20, 37)
            ink = glyphs.render(text, highlighted)
            if row == 6 and col == 1:
                ink = ink.resize((round(ink.width * 0.73), round(ink.height * 0.73)), Image.Resampling.LANCZOS)
            if ink.width > x1 - x0 - inset:
                raise ValueError(f"text does not fit in cell ({row}, {col})")
            image.paste(ink, (x1 - inset - ink.width, center - ink.height // 2), ink)
            if row == 5 and col == 2:
                draw.line((x0 + 6, center + 23, x1 - 6, center + 23), fill=(38,) * 3, width=2)
    return image


def save(image: Image.Image, path: Path, capture: str, rng: random.Random) -> None:
    if capture == "scan":
        image.convert("L").save(path, dpi=(DPI, DPI))
        return
    w, h = image.size
    tilt = rng.uniform(3.0, 11.0)
    quad = (0, tilt, tilt, h - 7, w - tilt, h, w, 0)
    photographed = image.transform(image.size, Image.Transform.QUAD, quad, Image.Resampling.BICUBIC)
    shadow = Image.linear_gradient("L").resize(image.size).convert("RGB")
    photographed = Image.blend(photographed, shadow, rng.uniform(0.035, 0.095))
    photographed.filter(ImageFilter.GaussianBlur(rng.uniform(0.13, 0.43))).save(
        path, quality=rng.randint(83, 92), subsampling=0,
    )


def generate(output: Path, font: Path, guard: Path) -> None:
    output.mkdir()
    results = []
    with tempfile.TemporaryDirectory(dir=output) as tmp:
        scratch = Path(tmp)
        glyphs = Glyphs(scratch, font_env(font, guard, scratch))
        for capture, tone in product(("scan", "phone"), TONES):
            for index in range(40):
                noise = NOISE[0 if index < 20 else 1 + index % 2]
                page = f"{capture}-{tone}-{noise}-{index:02d}"
                rng = random.Random(f"{SEED}:{page}")
                grid = cells(rng)
                path = output / (page + (".png" if capture == "scan" else ".jpg"))
                save(sheet(rng, tone, noise, grid, glyphs), path, capture, rng)
                results.append({"page_id": page, "capture": capture, "tone": tone, "noise": noise,
                                "file": path.name, "sha256": sha(path), "rows": grid})
    (output / "ids.txt").write_text("".join(f"{row['page_id']}\n" for row in results), encoding="utf-8")
    (output / "gold.jsonl").write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in results),
                                      encoding="utf-8")
    metadata = {"seed": SEED, "font_family": FONT, "font_sha256": sha(font), "fonts_guard": "PASS",
                "fonts_guard_sha256": sha(guard), "fonts_excluded_sha256": sha(guard.with_name("fonts_excluded.json")),
                "pango_version": subprocess.check_output(["pango-view", "--version"], text=True).strip(),
                "generator_sha256": sha(Path(__file__)), "ids_sha256": sha(output / "ids.txt"),
                "gold_sha256": sha(output / "gold.jsonl")}
    (output / "generation.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--font", type=Path, required=True)
    parser.add_argument("--fonts-guard", type=Path, required=True)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    generate(args.output, args.font, args.fonts_guard)
