"""Invented known form and ink occlusions. No fonts or external assets."""

import hashlib
import json
import random

from PIL import Image, ImageDraw


def printed_form(root, *, ambiguous=False):
    image = Image.new("L", (600, 800), 255)
    draw = ImageDraw.Draw(image)
    rng = random.Random(9)
    fields = []
    for row in range(12):
        for col in range(3):
            x, y = 60 + col * 160, 100 + row * 50
            box = [x, y, x + 160, y + 50]
            draw.rectangle(box, outline=0)
            fields.append({"id": f"r{row}c{col}", "box": box})
            # Distinct printed strokes separated by whitespace. One blank slot.
            if row or col:
                for j in range(12):
                    a, b = x + 12 + j * 11, y + rng.randint(10, 20)
                    draw.line((a, b, a + rng.randint(-4, 4), b + rng.randint(8, 19)), width=2, fill=0)
    file = root / "grid.png"
    image.save(file)
    record = {
        "id": "grid",
        "image": file.name,
        "sha256": hashlib.sha256(file.read_bytes()).hexdigest(),
        "fields": fields,
    }
    templates = [record, dict(record, id="clone")] if ambiguous else [record]
    manifest = root / "catalog.json"
    manifest.write_text(json.dumps({"templates": templates}), encoding="utf-8")
    return image, manifest
