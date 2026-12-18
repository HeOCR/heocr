"""Manual installed-CLI check using an invented scan and an isolated METS file."""

import argparse
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

from ocrd import Resolver
from ocrd_models.ocrd_page import parse
from PIL import Image, ImageDraw, ImageFont

LINES = [
    "מסע בין הרים ובין שדות",
    "בבוקר יצאנו אל הדרך הארוכה",
    "השמש עלתה מעל ההרים",
    "רוח קלה נשבה בין עצי היער",
    "לצד השביל פרחו פרחים לבנים",
]


def generate(folder, font_path):
    font = ImageFont.truetype(str(font_path), 66)
    image = Image.new("RGB", (1700, 900), "white")
    draw = ImageDraw.Draw(image)
    for index, line in enumerate(LINES):
        draw.text(
            (1550, 110 + index * 126),
            line,
            font=font,
            anchor="ra",
            direction="rtl",
            fill="black",
        )
    image.info["dpi"] = (300, 300)
    workspace = Resolver().workspace_from_nothing(str(folder))
    workspace.mets.unique_identifier = "urn:example:heocr"
    workspace.save_image_file(image, "IMAGE_1", "IMAGE", page_id="PHYS_1")
    workspace.save_mets()


def check(folder, font_path):
    generate(folder, font_path)

    def run(*cmd):
        subprocess.run(cmd, cwd=folder, check=True)

    run("ocrd-dummy", "-I", "IMAGE", "-O", "PAGE")
    run("ocrd-heocr-recognize", "-I", "PAGE", "-O", "HE")
    run("ocrd-heocr-recognize", "-I", "HE", "-O", "AGAIN", "-P", "overwrite", "true")
    run(
        "ocrd",
        "workspace",
        "validate",
        "--page-strictness",
        "strict",
        "--page-coordinate-consistency",
        "both",
    )
    for group in ["HE", "AGAIN"]:
        page = parse(str(next((folder / group).glob("*.xml")))).get_Page()
        lines = [
            line
            for region in page.get_AllRegions(classes=["Text"], order="reading-order")
            for line in region.TextLine
        ]
        if [line.TextEquiv[0].Unicode for line in lines] != LINES:
            raise ValueError(f"Unexpected transcription or order in {group}")
        for line in lines:
            words = list(reversed(line.Word))
            if [w.TextEquiv[0].Unicode for w in words] != line.TextEquiv[
                0
            ].Unicode.split():
                raise ValueError("Word order differs from logical text")
            starts = [int(w.Coords.points.split(",")[0]) for w in words]
            if starts != sorted(starts, reverse=True):
                raise ValueError("Hebrew word boxes do not progress right to left")
        print(
            group, len(lines), "lines,", sum(len(line.Word) for line in lines), "words"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("font", type=Path)
    args = parser.parse_args()
    with TemporaryDirectory() as tmp:
        check(Path(tmp), args.font)
