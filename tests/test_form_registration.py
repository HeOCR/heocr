"""Known printed forms. Field acceptance never fills a form from its template."""

import io
import json
import os
from contextlib import redirect_stderr
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from PIL import Image, ImageDraw

import heocr
from heocr.cli import main
from heocr.form_registration import FormCatalog
from heocr.ocr.tesseract import OcrResult, Tesseract
from tests.synth.pdf import PdfPage, make_pdf
from tests.synth.printed_form import printed_form
from tests.test_ocr import FAKE


class FormRegistrationTest(TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.image, self.manifest = printed_form(self.root)
        self.catalog = FormCatalog(self.manifest)

    def test_preserves_clear_neighbors_with_cropped_or_covered_fields(self):
        image = self.image.crop((0, 130, 600, 800))
        draw = ImageDraw.Draw(image)
        draw.rectangle((250, 190, 300, 210), fill=28)
        # Erase only the interior. Repeated rules alone cannot confirm the field.
        draw.rectangle((61, 271, 219, 319), fill=255)
        result = self.catalog.register(image, 300, 335)
        self.assertEqual(result["template"], "grid")
        reasons = {f["id"]: f["reason"] for f in result["rejected"]}
        self.assertEqual(reasons["r0c1"], "clipped")
        self.assertEqual(reasons["r4c1"], "obstructed")
        self.assertEqual(reasons["r6c0"], "unverified")
        boxes = {f["id"]: f["quad"] for f in result["accepted"]}
        self.assertEqual(len(reasons) + len(boxes), 36)
        self.assertTrue(boxes.keys().isdisjoint(reasons))
        for position, expected in zip(boxes["r4c2"][0], (190, 85)):
            self.assertAlmostEqual(position, expected, delta=1)

    def test_all_turns_report_original_page_coordinates(self):
        image = self.image
        for turn, expected in enumerate(
            ((220, 100), (100, 379), (379, 699), (699, 220))
        ):
            with self.subTest(turn=turn):
                match = self.catalog.register(image, *image.size)
                fields = {f["id"]: f["quad"] for f in match["accepted"]}
                self.assertNotIn("r0c0", fields)
                for pos, value in zip(fields["r0c1"][0], expected):
                    self.assertAlmostEqual(pos, value, delta=1)
            image = image.transpose(Image.Transpose.ROTATE_90)

    def test_projection_follows_perspective(self):
        # Pillow maps output pixels back to input. Invert its two equations
        # independently to check where a corner of the original sheet landed.
        photo = self.image.transform(
            self.image.size,
            Image.Transform.PERSPECTIVE,
            (1, 0, -8, 0.01, 1, -4, 0.00004, 0, 1),
            resample=Image.Resampling.BILINEAR,
            fillcolor=255,
        )
        result = self.catalog.register(photo, *photo.size)
        fields = {f["id"]: f["quad"] for f in result["accepted"]}
        for key, x, y in (("r4c1", 220, 300), ("r9c2", 380, 550)):
            u = (x + 8) / (1 - x * 0.00004)
            v = y * (1 + u * 0.00004) + 4 - u * 0.01
            for a, b in zip(fields[key][0], (u, v)):
                self.assertAlmostEqual(a, b, delta=1.5)

    def test_batch_indexes_once_and_explicit_catalog_takes_precedence(self):
        from heocr.form_registration import _load

        with (
            patch.dict(
                os.environ, {"HEOCR_FORM_TEMPLATES": str(self.root / "missing.json")}
            ),
            patch("heocr.form_registration._load", wraps=_load) as load,
            patch(
                "heocr.api._extract_image",
                side_effect=lambda _, **kw: kw["form_templates"],
            ),
        ):
            catalogs = list(
                heocr.extract_images([b"a", b"b"], form_templates=self.manifest)
            )
        self.assertIsInstance(catalogs[0], FormCatalog)
        self.assertIs(catalogs[0], catalogs[1])
        load.assert_called_once()

    def test_ambiguous_catalog_and_featureless_pages_abstain(self):
        _, path = printed_form(self.root, ambiguous=True)
        self.assertIsNone(FormCatalog(path).register(self.image, *self.image.size))
        for size in ((100, 150), (1, 300)):
            self.assertIsNone(self.catalog.register(Image.new("L", size, 255), *size))

    def test_catalog_validates_input_before_matching(self):
        original = json.loads(self.manifest.read_bytes())
        for change in (
            {"id": "../file"},
            {"sha256": "0" * 64},
            {"image": "../grid.png"},
            {"fields": [{"id": "f", "box": [0, 0, 700, 20]}]},
            {"fields": [{"id": "f", "box": [0, 0, 12, 20]}] * 2},
        ):
            record = dict(original["templates"][0], **change)
            self.manifest.write_text(
                json.dumps({"templates": [record]}), encoding="utf-8"
            )
            with self.subTest(key=next(iter(change))), self.assertRaises(ValueError):
                FormCatalog(self.manifest)

    def test_default_image_pdf_cli_and_opt_out(self):
        (self.root / "heb.traineddata").write_bytes(b"invented")
        options = dict(tesseract=FAKE, ocr_model="heb", check_numbers=False)
        buf = io.BytesIO()
        self.image.save(buf, format="PNG")
        pdf = make_pdf(
            [PdfPage(width=144, height=192, rasters=[(0, 0, 144, 192, self.image)])]
        )
        env = {
            "FAKE_TESSDATA": str(self.root),
            "HEOCR_FORM_TEMPLATES": str(self.manifest),
        }
        with (
            patch.dict(os.environ, env),
            patch.object(Tesseract, "recognize", return_value=OcrResult([])),
            redirect_stderr(io.StringIO()),
        ):
            os.environ.pop("TESSDATA_PREFIX", None)
            for body in (buf.getvalue(), pdf):
                old = heocr.extract(body, form_acceptance=False, **options)
                new = heocr.extract(body, **options)
                record = new.to_dict()
                match = record["pages"][0]["signals"].pop("form_registration")
                self.assertEqual(match["template"], "grid")
                self.assertEqual(len(match["accepted"]), 35)
                self.assertEqual(record, old.to_dict())
                self.assertEqual(new.text, old.text)
                self.assertEqual(new.to_forms(), old.to_forms())
                self.assertIsNone(new._form_catalog)
            dst = self.root / "out.json"
            with patch(
                "heocr.cli.extract",
                side_effect=lambda path, **kw: heocr.extract(
                    path, **{**kw, "tesseract": FAKE}
                ),
            ):
                args = [
                    str(self.root / "grid.png"),
                    "--ocr-model",
                    "heb",
                    "--check-numbers",
                    "off",
                    "-f",
                    "json",
                    "-o",
                    str(dst),
                ]
                self.assertEqual(
                    main(args + ["--form-templates", str(self.manifest)]), 0
                )
                self.assertIn(
                    "form_registration",
                    json.loads(dst.read_bytes())["pages"][0]["signals"],
                )
                self.assertEqual(main(args + ["--no-form-acceptance"]), 0)
                self.assertNotIn(
                    "form_registration",
                    json.loads(dst.read_bytes())["pages"][0]["signals"],
                )
