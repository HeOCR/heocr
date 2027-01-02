import contextlib
import hashlib
import io
import json
import os
import struct
import subprocess
import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest import mock

import heocr
from heocr import models
from heocr.cli import main
from heocr.ocr import routes
from heocr.ocr import specialists
from tests.synth.pdf import PdfPage, lines_block, make_pdf

FAKE = [sys.executable, str(Path(__file__).parent / "synth" / "fake_tesseract.py")]
SCAN = make_pdf([PdfPage(images=[(0, 0, 595, 842)], image_gray=0xFF)])


class ModelRouteTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        root = Path(self.tmp.name)
        self.tessdata = root / "tessdata"
        (self.tessdata / "configs").mkdir(parents=True)
        (self.tessdata / "configs" / "tsv").write_text("tessedit_create_tsv 1\n", encoding="utf-8")
        (self.tessdata / "heb.traineddata").write_bytes(b"fake heb model")
        self.cache = root / "models"
        self.log = root / "calls.jsonl"
        env = {"FAKE_TESSDATA": str(self.tessdata), "FAKE_LOG": str(self.log), "HEOCR_MODELS": str(self.cache)}
        patcher = mock.patch.dict(os.environ, env)
        patcher.start()
        self.addCleanup(patcher.stop)
        os.environ.pop("TESSDATA_PREFIX", None)

    def recognition_call(self) -> list[str]:
        calls = [json.loads(line) for line in self.log.read_text(encoding="utf-8").splitlines()]
        return [c for c in calls if c and not c[0].startswith("--")][0]

    def test_model_by_path_runs_from_a_private_tessdata(self) -> None:
        body = b"a custom model"
        digest = hashlib.sha256(body).hexdigest()
        for name in ("custom_x", "custom-model", "print_v3-snapshot-12"):
            with self.subTest(name=name):
                self.log.unlink(missing_ok=True)
                model = Path(self.tmp.name) / f"{name}.traineddata"
                model.write_bytes(body)
                doc = heocr.extract(SCAN, tesseract=FAKE, ocr_model=str(model))
                self.assertEqual(doc.unread, [])
                call = self.recognition_call()
                self.assertEqual(call[call.index("-l") + 1], name)
                private = Path(call[call.index("--tessdata-dir") + 1])
                self.assertNotEqual(private, self.tessdata)
                self.assertEqual((private / model.name).read_bytes(), body)
                self.assertTrue((private / "configs" / "tsv").is_file())
                self.assertEqual(doc.components[f"tesseract:{model.name}"], f"sha256:{digest}")
                self.assertEqual(doc.blocks[0].ocr["lang"], name)
                payload = doc.to_json()
                self.assertNotIn(str(private), payload)
                self.assertNotIn(self.tmp.name, payload)
                self.assertEqual(doc.to_dict()["options"]["ocr"]["model"], model.name)

    def test_versioned_model_name_and_legacy_alias_read_the_same_scan(self) -> None:
        name = "heocr_modern_measured"
        public_id = "heocr-tess-modern-v1.0"
        self.cache.mkdir(exist_ok=True)
        old = self.cache / f"{name}.traineddata"
        old.write_bytes(b"invented measured file")
        pin = replace(models.MODELS[name], sha256=models.sha256_of(old), size=old.stat().st_size)
        with mock.patch.dict(models.MODELS, {name: pin}):
            with self.assertWarnsRegex(DeprecationWarning, public_id):
                legacy = heocr.extract(SCAN, tesseract=FAKE, ocr_model=name)
            with mock.patch("heocr.models.urllib.request.urlopen") as network:
                self.assertEqual(models.download(public_id), old)
            network.assert_not_called()
            body = old.read_bytes()
            old.unlink()
            with mock.patch("heocr.models.urllib.request.urlopen", return_value=io.BytesIO(body)):
                renamed = models.download(public_id)
            self.assertEqual(renamed.name, f"{public_id}.traineddata")
            current = heocr.extract(SCAN, tesseract=FAKE, ocr_model=public_id)
            self.assertEqual(models.resolve(str(renamed)), (renamed, name, pin))
            renamed.write_bytes(b"wrong bytes")
            with self.assertRaises(models.ModelError):
                models.resolve(str(renamed))
        self.assertEqual(current.text, legacy.text)
        components = current.to_dict()["producer"]["components"]
        self.assertEqual(components[f"tesseract:{name}.traineddata"], f"sha256:{pin.sha256}")
        self.assertEqual(components[f"tesseract:{public_id}.traineddata"], f"sha256:{pin.sha256}")
        self.assertEqual(heocr.validate(current.to_dict()), [])

    def test_released_name_must_be_downloaded_first(self) -> None:
        doc = heocr.extract(SCAN, tesseract=FAKE, ocr_model="heocr_r8b")
        self.assertEqual(doc.unread[0].reason, "ocr_route_unavailable")
        self.assertIn("run: heocr --download-model heocr_r8b", doc.unread[0].detail)

    def test_cli_missing_default_model_falls_back_to_stock(self) -> None:
        import contextlib
        from io import StringIO

        from heocr.cli import main

        source = Path(self.tmp.name) / "scan.pdf"
        source.write_bytes(SCAN)
        output = source.with_suffix(".json")
        err = StringIO()
        with mock.patch("heocr.cli.extract", side_effect=lambda src, **opts: heocr.extract(src, **(opts | {"tesseract": FAKE}))), contextlib.redirect_stderr(err):
            self.assertEqual(main([str(source), "-o", str(output), "--quiet"]), 0)
        result = json.loads(output.read_text(encoding="utf-8"))
        expected = {"mode": "fixed", "domain": "modern-documents", "model": "heb",
                    "reason": "default_model", "unavailable": "heocr_modern_measured",
                    "requested": "heocr_modern_measured", "effective": "heb", "switch_reason": "model_unavailable"}
        self.assertEqual(result["options"]["ocr"]["model_route"], expected)
        self.assertEqual(result["blocks"][0]["ocr"]["model_route"], expected)
        self.assertIn("routed_model_unavailable", result["flags"])
        self.assertIn("heocr_modern_measured is not installed", err.getvalue())

    def test_released_file_must_match_its_pin(self) -> None:
        self.cache.mkdir()
        (self.cache / "heocr_r8b.traineddata").write_bytes(b"not the released bytes")
        doc = heocr.extract(SCAN, tesseract=FAKE, ocr_model="heocr_r8b")
        self.assertIn("not the released file", doc.unread[0].detail)

    def test_released_model_records_its_doi(self) -> None:
        released = models.ReleasedModel("heocr_test", hashlib.sha256(b"released").hexdigest(), 8, "https://example.invalid/x", "10.0/test", "Apache-2.0")
        self.cache.mkdir()
        (self.cache / "heocr_test.traineddata").write_bytes(b"released")
        with mock.patch.dict(models.MODELS, {"heocr_test": released}):
            doc = heocr.extract(SCAN, tesseract=FAKE, ocr_model="heocr_test")
        self.assertEqual(doc.components["tesseract:heocr_test.doi"], "10.0/test")
        self.assertEqual(doc.components["tesseract:heocr_test.licence"], "Apache-2.0")

    def test_installation_without_tsv_config_is_unavailable(self) -> None:
        (self.tessdata / "configs" / "tsv").unlink()
        model = Path(self.tmp.name) / "custom_x.traineddata"
        model.write_bytes(b"m")
        doc = heocr.extract(SCAN, tesseract=FAKE, ocr_model=str(model))
        self.assertIn("configs/tsv", doc.unread[0].detail)

    def test_the_packaged_folder_of_the_tests_keeps_the_repositorys_own_files(self) -> None:
        folder = models.bundled_dir()
        self.assertTrue((folder / "orient-v1.onnx").is_file())
        self.assertFalse((folder / "heocr_modern_measured.traineddata").exists())
        self.assertFalse((folder / "ppocrv5_mobile_det.onnx").exists())

    def test_the_default_is_the_modern_measured_model(self) -> None:
        # The command line's default. One model for every document, no router. The model is not here, so
        # stock heb reads instead and the document says so.
        with mock.patch.object(models, "bundled_dir", return_value=self.cache / "none"):
            doc = heocr.extract(SCAN, tesseract=FAKE)
        self.assertEqual(doc.to_dict()["options"]["ocr"]["model"], "heocr_modern_measured")
        self.assertEqual(doc.blocks[0].ocr["model_route"],
                         {"mode": "fixed", "domain": "modern-documents", "model": "heb",
                          "reason": "default_model", "unavailable": "heocr_modern_measured",
                          "requested": "heocr_modern_measured", "effective": "heb", "switch_reason": "model_unavailable"})
        self.assertIn("routed_model_unavailable", doc.flags)
        self.assertEqual(doc.blocks[0].ocr["lang"], "heb")
        self.assertEqual(doc.unread, [])

    def test_the_default_reads_with_the_verified_default_model(self) -> None:
        body = b"invented default model"
        name = "heocr_modern_measured"
        self.cache.mkdir()
        (self.cache / f"{name}.traineddata").write_bytes(body)
        digest = hashlib.sha256(body).hexdigest()
        released = replace(models.MODELS[name], sha256=digest, size=len(body))
        with mock.patch.dict(models.MODELS, {name: released}):
            doc = heocr.extract(SCAN, tesseract=FAKE, check_numbers=False)
        call = self.recognition_call()
        self.assertEqual(call[call.index("-l") + 1], name)
        self.assertEqual(doc.components[f"tesseract:{name}.traineddata"], f"sha256:{digest}")
        self.assertEqual(doc.blocks[0].ocr["model_route"]["model"], name)
        self.assertNotIn("routed_model_unavailable", doc.flags)
        self.assertNotIn("bundled_model_unavailable", doc.flags)

    def test_the_names_typed_by_the_caller_are_explicit_choices(self) -> None:
        # The default falls back to stock Tesseract when its file is missing and says routed_model_unavailable.
        # The same words, typed, ask for the model by name: the model is in the wheel, so a missing file also
        # falls back, but the flag is bundled_model_unavailable. A model that is a download is reported unread.
        typed = heocr.extract(SCAN, tesseract=FAKE, ocr_model="modern-documents")
        self.assertEqual(typed.unread, [])
        self.assertIn("bundled_model_unavailable", typed.flags)
        self.assertNotIn("routed_model_unavailable", typed.flags)
        # A model that is not in the wheel is a download: asked for by name and not here, it is unread, with the way
        # to get it, and is never called bundled.
        explicit = heocr.extract(SCAN, tesseract=FAKE, ocr_model="heocr_modern_v1")
        self.assertEqual(explicit.unread[0].reason, "ocr_route_unavailable")
        self.assertIn("run: heocr --download-model heocr_modern_v1", explicit.unread[0].detail)
        self.assertNotIn("bundled_model_unavailable", explicit.flags)
        self.assertEqual(explicit.to_dict()["options"]["ocr"]["model"], "heocr_modern_v1")
        # One that is in the wheel and missing falls back to stock, flagged.
        wheel_model = heocr.extract(SCAN, tesseract=FAKE, ocr_model="heocr_modern_measured")
        self.assertIn("bundled_model_unavailable", wheel_model.flags)
        self.assertEqual(wheel_model.blocks[0].ocr["lang"], "heb")

    def test_the_default_with_another_language_list_is_stock(self) -> None:
        doc = heocr.extract(SCAN, tesseract=FAKE, ocr_lang="heb+eng")
        self.assertNotIn("model", doc.to_dict()["options"]["ocr"])
        self.assertNotIn("routed_model_unavailable", doc.flags)

    def test_the_default_with_a_profile_or_router_keeps_the_model_they_are_built_on(self) -> None:
        with mock.patch.dict(models.MODELS, self.capture_models()):
            routed = heocr.extract(SCAN, tesseract=FAKE, ocr_router="v2", ocr_capture_type="phone", check_numbers=False)
            self.assertEqual(routed.options["ocr"]["model"], "heocr_modern_v1")
            profiled = heocr.extract(SCAN, tesseract=FAKE, profile="fast-mix-v1", ocr_capture_type="issuer-render")
            self.assertEqual(profiled.options["ocr"]["model"], "heocr_modern_v1")
        with self.assertRaisesRegex(ValueError, "default model option"):  # a model chosen by name is still refused
            heocr.extract(SCAN, tesseract=FAKE, ocr_router="v2", ocr_model="heocr_modern_measured")

    def test_short_names_for_the_bundled_models(self) -> None:
        for alias, name in (("modern", "heocr_modern_v1"), ("oldprint", "heocr_oldprint_v1")):
            with self.subTest(alias=alias):
                doc = heocr.extract(SCAN, tesseract=FAKE, ocr_model=alias)
                self.assertEqual(doc.to_dict()["options"]["ocr"]["model"], name)

    def test_auto_is_opt_in(self) -> None:
        doc = heocr.extract(SCAN, tesseract=FAKE, ocr_model="auto")
        self.assertEqual(doc.to_dict()["options"]["ocr"]["model"], "auto")
        self.assertEqual(doc.blocks[0].ocr["model_route"]["mode"], "auto")

    def capture_models(self) -> dict[str, models.ReleasedModel]:
        self.cache.mkdir()
        desktop = b"fake Rivok Full"
        mobile = b"fake modern v1"
        for name, data in (("heb_rivok", desktop), ("heocr_modern_v1", mobile)):
            (self.cache / f"{name}.traineddata").write_bytes(data)
        modern = models.ReleasedModel("heocr_modern_v1", hashlib.sha256(mobile).hexdigest(), len(mobile),
                                      "https://example.invalid/model", "10.0/test", "Apache-2.0", bundled=True)
        rivok = models.ReleasedModel(routes.RIVOK_FULL, hashlib.sha256(desktop).hexdigest(), len(desktop),
                                     "https://example.invalid/rivok", None, "Apache-2.0")
        return {modern.name: modern, rivok.name: rivok}

    def test_specialist_categories_reuse_the_pinned_models_in_page_and_line_modes(self) -> None:
        pins = self.capture_models()
        name, data = "heocr_oldprint_v1", b"fake old print"
        (self.cache / f"{name}.traineddata").write_bytes(data)
        pins[name] = models.ReleasedModel(name, hashlib.sha256(data).hexdigest(), len(data),
                                          "https://example.invalid/old", None, "Apache-2.0")
        lite, data = "heb_rivok_lite", b"fake Rivok Lite"
        (self.cache / f"{lite}.traineddata").write_bytes(data)
        pins[lite] = models.ReleasedModel(lite, hashlib.sha256(data).hexdigest(), len(data),
                                         "https://example.invalid/lite", None, "Apache-2.0")
        cases = (("modern-unpointed", None, "heocr_modern_v1", 3), ("pointed", "pixel", lite, 7),
                 ("old-rabbinic", None, name, 3), (None, "iphone", "heocr_modern_v1", 3))
        with mock.patch.dict(models.MODELS, pins):
            for category, capture, model, psm in cases:
                with self.subTest(category=category, capture=capture, psm=psm):
                    self.log.unlink(missing_ok=True)
                    doc = heocr.extract(SCAN, ocr_router="specialist", ocr_category=category, ocr_capture_type=capture,
                                        ocr_psm=psm, tesseract=FAKE, check_numbers=False)
                    call = self.recognition_call()
                    self.assertEqual(call[call.index("-l") + 1], model)
                    self.assertEqual(call[call.index("--psm") + 1], str(psm))
                    route = doc.blocks[0].ocr["model_route"]
                    self.assertEqual((route["mode"], route["category"], route["model"]),
                                     ("specialist", category or "phone", model))
                    self.assertEqual(len(doc.options["ocr"]["router"]["config_sha256"]), 64)

    def test_specialist_abstention_and_missing_model_keep_the_default_text(self) -> None:
        with mock.patch.dict(models.MODELS, self.capture_models()):
            args = dict(tesseract=FAKE, check_numbers=False)
            baseline = heocr.extract(SCAN, **args)
            for category, reason in ((None, "default"), ("pointed", "specialist_unavailable")):
                doc = heocr.extract(SCAN, ocr_router="specialist", ocr_category=category, **args)
                self.assertEqual(doc.text, baseline.text)
                route = doc.blocks[0].ocr["model_route"]
                self.assertEqual((route["model"], route["reason"]), ("heocr_modern_v1", reason))
                self.assertEqual("ocr_specialist_unavailable" in doc.flags, category == "pointed")

    def test_specialist_config_checks_staged_codec_and_accepts_capture_override(self) -> None:
        root = Path(self.tmp.name)
        letters, recoder = b"invented unicharset", b"invented recoder"
        lstm = b"invented network"
        start = 4 + 23 * 8
        payload = (struct.pack("<I23q", 23, *([-1] * 17), start, -1, -1, -1,
                               start + len(lstm), start + len(lstm) + len(letters)) + lstm + letters + recoder)
        model = root / "private.traineddata"
        model.write_bytes(payload)
        config = root / "routes.json"
        config.write_text(json.dumps({"schema": "heocr.specialists.v1", "routes": [
            {"category": "pointed", "model": "heb_rivok"},
            {"category": "pointed", "capture": "scanner", "model": {
                "path": model.name, "sha256": hashlib.sha256(payload).hexdigest()}},
        ]}), encoding="utf-8")
        codec = tuple(hashlib.sha256(data).hexdigest() for data in (letters, recoder))
        args = dict(ocr_router="specialist", ocr_category="pointed", ocr_specialist_config=config,
                    ocr_capture_type="scanner", tesseract=FAKE, check_numbers=False)
        with mock.patch.dict(models.MODELS, self.capture_models()):
            with mock.patch.object(specialists, "RIVOK_CODEC", codec):
                doc = heocr.extract(SCAN, **args)
                self.assertEqual(doc.blocks[0].ocr["lang"], "heocr_specialist")
                self.assertEqual(doc.blocks[0].ocr["model_route"]["codec_parent_sha256"], specialists.RIVOK_FLOAT_SHA256)
                self.assertNotIn(model.name, doc.to_json())
            rejected = heocr.extract(SCAN, **args)
            self.assertEqual(rejected.blocks[0].ocr["lang"], "heocr_modern_v1")
            self.assertIn("ocr_specialist_unavailable", rejected.flags)

    def test_specialist_options_need_the_opt_in(self) -> None:
        with self.assertRaisesRegex(ValueError, "need specialist routing"):
            heocr.extract(SCAN, ocr_category="pointed")

    def test_fast_mix_uses_the_pinned_single_pass_models(self) -> None:
        with mock.patch.dict(models.MODELS, self.capture_models()):
            for capture, name in (("scanner", "heb_rivok"), ("issuer-render", "heocr_modern_v1")):
                with self.subTest(capture=capture):
                    self.log.unlink(missing_ok=True)
                    doc = heocr.extract(SCAN, profile="fast-mix-v1", ocr_capture_type=capture, tesseract=FAKE)
                    call = self.recognition_call()
                    self.assertEqual(call[call.index("-l") + 1], name)
                    self.assertEqual(doc.options["ocr"]["profile"]["name"], "fast-mix-v1")
                    self.assertEqual(doc.options["ocr"]["layout"], "v1")
                    self.assertFalse(doc.options["check_numbers"])
                    self.assertEqual(doc.unread, [])

    def test_fast_mix_missing_model_is_unread_without_stock_fallback(self) -> None:
        with mock.patch.object(models, "bundled_dir", return_value=self.cache):
            doc = heocr.extract(SCAN, profile="fast-mix-v1", ocr_capture_type="issuer-render", tesseract=FAKE)
        self.assertEqual(doc.unread[0].reason, "ocr_route_unavailable")
        self.assertNotIn("tesseract:heb.traineddata", doc.components)
        with self.assertRaisesRegex(ValueError, "ocr-capture-type"):
            heocr.extract(SCAN, profile="fast-mix-v1", tesseract=FAKE)
        with self.assertRaisesRegex(ValueError, "fixes"):
            heocr.extract(SCAN, profile="fast-mix-v1", ocr_capture_type="scanner", check_numbers="all")

    def test_capture_route_uses_the_declared_model(self) -> None:
        with mock.patch.dict(models.MODELS, self.capture_models()):
            modern = "heocr_modern_v1"
            choices = (("phone", modern), ("iphone", modern), ("pixel", modern),
                       ("scanner", "heb_rivok"), ("issuer-render", "heb_rivok"))
            for capture, expected in choices:
                with self.subTest(capture=capture):
                    self.log.unlink(missing_ok=True)
                    doc = heocr.extract(SCAN, tesseract=FAKE, ocr_capture_type=capture, check_numbers=False)
                    self.assertEqual(doc.unread, [])
                    call = self.recognition_call()
                    self.assertEqual(call[call.index("-l") + 1], expected)
                    self.assertEqual(doc.options["ocr"]["capture_type"], capture)
                    self.assertEqual(doc.blocks[0].ocr["model_route"], {
                        "mode": "capture", "capture_type": capture, "model": expected, "reason": "declared_capture",
                    })
                    if expected == routes.RIVOK_FULL:
                        self.assertEqual(doc.components["tesseract:heb_rivok.licence"], "Apache-2.0")
                        self.assertNotIn("tesseract:heb_rivok.doi", doc.components)
                    self.assertNotIn(self.tmp.name, doc.to_json())

    def test_v2_classifies_pdf_and_camera_and_accepts_overrides(self) -> None:
        from PIL import ExifTags, Image
        from PIL.TiffImagePlugin import IFDRational

        image = Image.new("RGB", (595, 842), "white")
        image.paste("black", (80, 80, 250, 100))
        exif = Image.Exif()
        exif[ExifTags.IFD.Exif] = {ExifTags.Base.FocalLength: IFDRational(5, 1)}
        jpeg = io.BytesIO()
        image.save(jpeg, format="JPEG", exif=exif)
        png = io.BytesIO()
        image.save(png, format="PNG")
        modern, rivok = "heocr_modern_v1", routes.RIVOK_FULL
        cases = (
            (SCAN, None, "pdf-render", "pdf_container", rivok),
            (SCAN, "pixel", "pixel", "declared_capture", modern),
            (jpeg.getvalue(), None, "camera-photo", "camera_exif", modern),
            (png.getvalue(), "scanner", "scanner", "declared_capture", rivok),
            (png.getvalue(), None, None, "no_capture_evidence", modern),
        )
        with mock.patch.dict(models.MODELS, self.capture_models()):
            for body, declared, capture, reason, model in cases:
                with self.subTest(capture=capture):
                    self.log.unlink(missing_ok=True)
                    doc = heocr.extract(body, tesseract=FAKE, ocr_router="v2", ocr_capture_type=declared,
                                        check_numbers=False)
                    self.assertEqual(doc.unread, [])
                    call = self.recognition_call()
                    self.assertEqual(call[call.index("-l") + 1], model)
                    self.assertEqual(doc.options["ocr"]["router"], {"version": "v2", "reason": reason})
                    self.assertEqual(doc.options["ocr"].get("capture_type"), capture)
                    self.assertEqual(doc.blocks[0].ocr.get("model_route"), {"mode": "fixed", "model": model} if capture is None else {
                        "mode": "capture", "capture_type": capture, "reason": reason, "model": model,
                    })
                    self.assertEqual(heocr.validate(doc.to_dict()), [])

            self.log.unlink(missing_ok=True)
            default = heocr.extract(SCAN, tesseract=FAKE, check_numbers=False)
            self.assertNotIn("router", default.options["ocr"])  # no router unless asked for

    def test_phone_profile_uses_current_model_when_legacy_weights_are_missing(self) -> None:
        from tests.test_phone_geometry import phone_page

        image, _ = phone_page()
        picture = io.BytesIO()
        image.save(picture, format="PNG")
        name, = models.files_for("phone-specialist")
        self.assertEqual(name, routes.model_for(routes.DEFAULT_DOMAIN))
        payload = b"synthetic modern document model"
        self.cache.mkdir()
        cached = self.cache / f"{name}.traineddata"
        cached.write_bytes(payload)
        pin = models.ReleasedModel(name, hashlib.sha256(payload).hexdigest(), len(payload), "https://example.invalid/model", None, "Apache-2.0")
        options = dict(tesseract=FAKE, profile="phone-specialist", ocr_capture_type="phone", check_numbers=False)
        with mock.patch.dict(models.MODELS, {name: pin}), mock.patch.object(models, "bundled_dir", return_value=self.cache / "empty"):
            with self.assertWarnsRegex(RuntimeWarning, "phone profile's model .* is not installed"):
                doc = heocr.extract(picture.getvalue(), **options)
            self.assertTrue(doc.text.strip())
            self.assertIn("phone_model_fallback", doc.flags)
            self.assertEqual(doc.components["tesseract:lang"], name)
            self.assertEqual(doc.options["ocr"]["profile"]["line_model_sha256"], pin.sha256)
            cached.unlink()
            with self.assertRaisesRegex(ValueError, "heocr --download-model phone-specialist"):
                heocr.extract(picture.getvalue(), **options)

    def test_v2_routes_a_metadata_free_photo_with_page_perspective(self) -> None:
        from tests.test_phone_geometry import phone_page

        image, _ = phone_page()
        capture_models = self.capture_models()
        for image_format in ("PNG", "JPEG"):
            buffer = io.BytesIO()
            image.convert("RGB").save(buffer, format=image_format)
            payload = buffer.getvalue()
            with self.subTest(image_format=image_format), mock.patch.dict(models.MODELS, capture_models):
                options = dict(tesseract=FAKE, ocr_router="v2", profile="phone-specialist", check_numbers=False)
                photo = heocr.extract(payload, **options)
                self.assertEqual(heocr.validate(photo.to_dict()), [])
                self.assertEqual(photo.options["ocr"]["router"]["reason"], "camera_perspective")
                self.assertEqual(photo.options["ocr"]["capture_type"], "camera-photo")
                self.assertEqual(photo.options["ocr"]["profile"]["name"], "phone-specialist")
                self.assertEqual(photo.options["ocr"]["model"], "heocr_modern_v1")
                scanner = heocr.extract(payload, **options, ocr_capture_type="scanner")
                self.assertEqual(scanner.options["ocr"]["router"]["reason"], "declared_capture")
                self.assertEqual(scanner.options["ocr"]["model"], routes.RIVOK_FULL)
                self.assertNotIn("profile", scanner.options["ocr"])

    def test_phone_specialist_replaces_only_the_rectified_line_reader(self) -> None:
        from heocr.ocr.phone_profile import SPECIALIST_LANG
        from heocr.ocr.tesseract import OcrLine, OcrResult, OcrWord, Tesseract
        from tests.test_phone_geometry import phone_page

        raster, native = phone_page()
        payload = io.BytesIO()
        raster.save(payload, format="PNG")
        model = Path(self.tmp.name) / "private name.traineddata"
        model.write_bytes(b"local specialist model")
        digest = hashlib.sha256(model.read_bytes()).hexdigest()
        staged = []

        def recognize(engine, image, dpi, psm=None):
            self.assertEqual((engine.lang, engine.psm, psm), ("heocr_modern_v1", 3, None))
            return native

        def batch(engine, images, dpi):
            self.assertEqual((engine.lang, dpi), (SPECIALIST_LANG, 300))
            path = engine.tessdata / f"{SPECIALIST_LANG}.traineddata"
            self.assertEqual(path.read_bytes(), model.read_bytes())
            staged.append(path)
            text = "קריאת מומחה"
            return [OcrResult([OcrLine(text, [16, 14, 45, 22], [91],
                                       words=[OcrWord(text, [16, 14, 45, 22], 91)])])
                    for _ in images]

        with (
            mock.patch.dict(models.MODELS, self.capture_models()),
            mock.patch.object(Tesseract, "recognize", recognize),
            mock.patch.object(Tesseract, "recognize_line_batch", batch),
            mock.patch("heocr.pdf.reader.table_rows", return_value=[]),
            mock.patch("heocr.pdf.reader.skew_angle", return_value=0),
        ):
            doc = heocr.extract(payload.getvalue(), profile="phone-specialist", ocr_capture_type="pixel",
                                phone_model=model, phone_model_sha256=digest.upper(),
                                tesseract=FAKE, check_numbers=False)

        self.assertEqual(len(staged), 1)
        self.assertEqual(staged[0].parent.parent, Path(os.environ["HEOCR_TESSDATA_CACHE"]))  # staged once, in the cache
        self.assertEqual(doc.components["phone_specialist:line_model_sha256"], f"sha256:{digest}")
        self.assertEqual(doc.components["tesseract:lang"], "heocr_modern_v1")
        self.assertEqual(doc.pages[0].signals["ocr_phone_geometry_line_sha256"], digest)
        self.assertIn("קריאת מומחה", doc.text)
        self.assertNotIn(str(model), doc.to_json())
        self.assertNotIn(model.name, doc.to_json())
        self.assertEqual(heocr.validate(doc.to_dict()), [])

    def test_photo_preprocess_with_router_is_scoped_to_standalone_photos(self) -> None:
        from PIL import ExifTags, Image
        from PIL.TiffImagePlugin import IFDRational

        image = Image.new("RGB", (595, 842), "white")
        image.paste("black", (80, 80, 250, 100))
        exif = Image.Exif()
        exif[ExifTags.IFD.Exif] = {ExifTags.Base.ExposureTime: IFDRational(1, 10)}
        jpg, png = io.BytesIO(), io.BytesIO()
        image.save(jpg, format="JPEG", exif=exif)
        image.save(png, format="PNG")
        cases = (
            (jpg.getvalue(), None, True),
            (png.getvalue(), "phone", True),
            (jpg.getvalue(), "scanner", False),
            (png.getvalue(), None, False),
            (SCAN, None, False),
            (SCAN, "phone", False),
        )
        with mock.patch.dict(models.MODELS, self.capture_models()):
            for source, capture, active in cases:
                with self.subTest(capture=capture, active=active):
                    options = dict(tesseract=FAKE, ocr_router="v2", ocr_capture_type=capture, check_numbers=False)
                    base = heocr.extract(source, **options).to_dict()
                    self.assertNotIn("thresholding_method=0", self.recognition_call())
                    self.log.unlink()
                    for mode in ("gray-otsu", "gray-otsu-dpi-retry"):
                        new = heocr.extract(source, photo_preprocess=mode, **options).to_dict()
                        self.assertEqual("thresholding_method=0" in self.recognition_call(), active)
                        self.log.unlink()
                        self.assertEqual(new["options"]["ocr"].pop("photo_preprocess", None), mode if active else None)
                        self.assertEqual(base, new)
        with self.assertRaisesRegex(ValueError, "needs OCR"):
            heocr.extract(SCAN, photo_preprocess="gray-otsu", ocr=False)

    def test_v2_preserves_text_layers_and_checks_settings(self) -> None:
        source = make_pdf([PdfPage(lines=lines_block(["שלום עולם"]))])
        with mock.patch.dict(models.MODELS, self.capture_models()):
            native = heocr.extract(source, tesseract=FAKE, ocr_router="v2", check_numbers=False)
            self.assertEqual(native.text, heocr.extract(source, ocr=False).text)
            self.assertFalse(self.log.exists())
            forced = heocr.extract(source, tesseract=FAKE, ocr_router="v2", force_ocr=True, check_numbers=False)
            call = self.recognition_call()
            self.assertEqual(call[call.index("-l") + 1], routes.RIVOK_FULL)
            self.assertIn("ocr_forced", forced.pages[0].flags)
        for kwargs in ({"ocr_model": "auto"}, {"ocr_lang": "heb+eng"}, {"ocr": False}):
            with self.subTest(kwargs=kwargs), self.assertRaisesRegex(ValueError, "needs Hebrew Tesseract"):
                heocr.extract(SCAN, ocr_router="v2", **kwargs)
        with self.assertRaisesRegex(ValueError, "must be 'v2'"):
            heocr.extract(SCAN, ocr_router="unknown")

    def test_line_v6_rereads_prose_and_keeps_layout(self) -> None:
        self.cache.mkdir()
        rivok_bytes, v6_bytes = b"Rivok fixture", b"v6 fixture"
        rivok_sha = hashlib.sha256(rivok_bytes).hexdigest()
        v6_sha = hashlib.sha256(v6_bytes).hexdigest()
        (self.cache / "heb_rivok.traineddata").write_bytes(rivok_bytes)
        model = Path(self.tmp.name) / "v6.traineddata"
        model.write_bytes(v6_bytes)
        rivok = models.ReleasedModel("heb_rivok", rivok_sha, len(rivok_bytes),
                                     "https://example.invalid/rivok", None, "Apache-2.0")
        options = {"tesseract": FAKE, "ocr_capture_type": "scanner", "check_numbers": False, "repairs": False}
        with mock.patch.dict(models.MODELS, {rivok.name: rivok}), mock.patch(
            "heocr.ocr.line_models.V6_SHA256", v6_sha
        ), mock.patch("heocr.ocr.line_models._read_line", return_value=("שלום כולם", 95)) as reread:
            base = heocr.extract(SCAN, **options)
            self.assertFalse(reread.called)
            opted_in = heocr.extract(SCAN, **options, ocr_line_v6=model)
            self.assertTrue(reread.called)
            routed = heocr.extract(SCAN, tesseract=FAKE, ocr_router="v2", ocr_line_v6=model,
                                   check_numbers=False, repairs=False)
            self.assertEqual(routed.blocks[0].ocr["line_router"], opted_in.blocks[0].ocr["line_router"])
            reread.reset_mock()
            phone = heocr.extract(SCAN, tesseract=FAKE, ocr_router="v2", ocr_capture_type="phone",
                                  ocr_line_v6=model, check_numbers=False)
            self.assertNotIn("line_v6_sha256", phone.options["ocr"])
            reread.assert_not_called()
            model.write_bytes(b"wrong model")
            fallback = heocr.extract(SCAN, **options, ocr_line_v6=model)

        self.assertEqual(opted_in.blocks[0].lines[0].text, "שלום כולם")
        self.assertEqual(opted_in.blocks[0].ocr["line_router"]["changes"],
                         [{"line": 1, "selection": "rivok_agreement"}])
        self.assertEqual(opted_in.components["tesseract:line_v6.traineddata"], f"sha256:{v6_sha}")
        self.assertEqual(opted_in.components["tesseract:heb_rivok.traineddata"], f"sha256:{rivok_sha}")
        for old, new in zip(base.blocks, opted_in.blocks, strict=True):
            self.assertEqual(old.bbox, new.bbox)
            self.assertEqual([line.bbox for line in old.lines], [line.bbox for line in new.lines])
        self.assertEqual(base.text, fallback.text)
        self.assertIn("ocr_line_v6_unavailable", fallback.flags)
        self.assertNotIn(self.tmp.name, opted_in.to_json())
        self.assertEqual(heocr.validate(opted_in.to_dict()), [])

    def test_line_router_keeps_original_digits_and_complete_lines(self) -> None:
        from heocr.ocr.line_models import choose_line

        self.assertIsNone(choose_line("שלום 123", ("שלום 124", 98), ("שלום 124", 98)))
        self.assertIsNone(choose_line("שלום עולם", ("שלום", 98), ("שלום", 98)))
        self.assertIsNone(choose_line("שלום עולם", ("שלום כולם", 97), ("שלום כולם", 50)))

    def test_batched_line_route_preserves_complete_records_and_retries_invalid_output(self) -> None:
        from PIL import Image

        from heocr.ocr.tesseract import Tesseract
        from tests.synth.fake_tesseract import DEFAULT_TSV

        capture_models = self.capture_models()
        v6 = Path(self.tmp.name) / "v6.traineddata"
        v6.write_bytes(b"v6 fixture")
        v6_hash = hashlib.sha256(v6.read_bytes()).hexdigest()
        options = dict(tesseract=FAKE, ocr_router="v2", ocr_capture_type="scanner",
                       ocr_line_v6=v6, check_numbers=False, repairs=False)
        original = Tesseract._recognize_call
        batches = []

        def call(engine, source, base, dpi, psm):
            if source.suffix != ".txt":
                return original(engine, source, base, dpi, psm)
            batches.append(engine.lang)
            self.assertEqual(psm, 7)
            paths = source.read_text(encoding="utf-8").splitlines()
            self.assertGreaterEqual(len(paths), 2)
            rows = [DEFAULT_TSV.splitlines()[0]]
            for page, path in enumerate(paths, start=1):
                with Image.open(path) as crop:
                    width, height = crop.size
                rows.append(f"1\t{page}\t0\t0\t0\t0\t0\t0\t{width}\t{height}\t-1\t")
                for index, word in enumerate(("שלום", "כולם"), start=1):
                    rows.append(f"5\t{page}\t1\t1\t1\t{index}\t0\t0\t30\t10\t95\t{word}")
            if corrupt and engine.lang == "v6":
                rows.pop(1)
            base.with_suffix(".tsv").write_text("\n".join(rows), encoding="utf-8")
            return subprocess.CompletedProcess([], 0)

        with mock.patch.dict(models.MODELS, capture_models), mock.patch.dict(os.environ, {"FAKE_LINE": "שלום כולם"}), mock.patch(
            "heocr.ocr.line_models.V6_SHA256", v6_hash
        ), mock.patch.object(Tesseract, "_recognize_call", call):
            baseline = heocr.extract(SCAN, **options).to_json(indent=None)
            for corrupt in (False, True):
                with self.subTest(corrupt=corrupt):
                    result = heocr.extract(SCAN, **options, ocr_line_batch=True)
                    self.assertEqual(result.to_json(indent=None), baseline)
                    self.assertEqual(batches, ["heb_rivok", "v6"])
                    self.assertIn("שלום כולם", result.text)
                    batches.clear()
            deadline = heocr.extract(SCAN, **options, time_limit=60)
            deadline_batched = heocr.extract(SCAN, **options, time_limit=60, ocr_line_batch=True)
            self.assertEqual(deadline_batched.to_json(indent=None), deadline.to_json(indent=None))
            self.assertEqual(batches, [])

    def test_line_v6_needs_explicit_rivok_and_a_traineddata_path(self) -> None:
        with self.assertRaisesRegex(ValueError, "needs Rivok Full"):
            heocr.extract(SCAN, ocr_capture_type="phone", ocr_line_v6="v6.traineddata")
        with self.assertRaisesRegex(ValueError, "needs a local"):
            heocr.extract(SCAN, ocr_model="heb_rivok", ocr_line_v6="v6")
        with self.assertRaisesRegex(ValueError, "needs ocr_line_v6"):
            heocr.extract(SCAN, ocr_line_batch=True)

    def test_capture_route_reports_missing_or_mismatched_models_without_ocr(self) -> None:
        for capture in ("phone", "scanner"):
            with self.subTest(capture=capture):
                doc = heocr.extract(SCAN, tesseract=FAKE, ocr_capture_type=capture)
                self.assertEqual(doc.unread[0].reason, "ocr_route_unavailable")
        self.cache.mkdir()
        (self.cache / "heb_rivok.traineddata").write_bytes(b"different model")
        doc = heocr.extract(SCAN, tesseract=FAKE, ocr_capture_type="issuer-render")
        self.assertIn("sha256 differs", doc.unread[0].detail)
        routed = heocr.extract(SCAN, tesseract=FAKE, ocr_router="v2")
        self.assertIn("sha256 differs", routed.unread[0].detail)
        calls = [json.loads(line) for line in self.log.read_text(encoding="utf-8").splitlines()]
        self.assertTrue(all(call[0].startswith("--") for call in calls))

    def test_capture_route_rejects_conflicting_settings(self) -> None:
        for kwargs in ({"ocr_model": "auto"}, {"ocr_lang": "heb+eng"}, {"ocr": False}):
            with self.subTest(kwargs=kwargs), self.assertRaisesRegex(ValueError, "needs Hebrew Tesseract"):
                heocr.extract(SCAN, ocr_capture_type="phone", **kwargs)
        with self.assertRaisesRegex(ValueError, "must be one of"):
            heocr.extract(SCAN, ocr_capture_type="unknown")

    def test_heb_and_stock_read_with_stock_tesseract(self) -> None:
        for model in ("heb", "stock", None):
            with self.subTest(model=model):
                doc = heocr.extract(SCAN, tesseract=FAKE, ocr_model=model)
                self.assertEqual(doc.blocks[0].ocr["lang"], "heb")
                self.assertNotIn("model_route", doc.blocks[0].ocr)
                self.assertNotIn("model", doc.to_dict()["options"]["ocr"])
                self.assertNotIn("routed_model_unavailable", doc.flags)
                self.assertNotIn("bundled_model_unavailable", doc.flags)

    def literature_scan(self) -> Path:
        """Redraw the short lines from the invented literature-scan case."""
        from PIL import Image, ImageDraw

        image = Image.new("L", (1400, 1250), 255)
        pen = ImageDraw.Draw(image)
        for y, start in ((130, 610), (210, 240), (290, 340), (370, 310), (450, 290)):
            for x in range(start, 1200, 40):
                pen.rectangle((x, y, x + 22, y + 28), fill=30)
        path = Path(self.tmp.name) / "literature.png"
        image.save(path, dpi=(300, 300))
        return path

    def test_another_language_list_reads_with_stock_and_records_the_switch(self) -> None:
        (self.tessdata / "eng.traineddata").write_bytes(b"fake eng model")
        image = self.literature_scan()
        doc = heocr.extract(image, tesseract=FAKE, ocr_lang="heb+eng")
        opts = doc.to_dict()["options"]["ocr"]
        self.assertEqual(opts["lang"], "heb+eng")
        self.assertNotIn("model", opts)
        self.assertEqual(opts["model_route"], {
            "mode": "fixed", "model": "heb+eng", "requested": "heocr_modern_measured",
            "effective": "heb+eng", "reason": "language_requires_stock",
        })
        self.assertEqual(doc.blocks[0].ocr["model_route"], opts["model_route"])
        self.assertEqual(heocr.validate(doc.to_dict()), [])
        self.assertNotIn("routed_model_unavailable", doc.flags)
        self.assertNotIn("bundled_model_unavailable", doc.flags)
        output = Path(self.tmp.name) / "multilingual.json"
        with mock.patch("heocr.cli.extract", side_effect=lambda src, **opts: heocr.extract(src, **(opts | {"tesseract": FAKE}))):
            self.assertEqual(main([str(image), "--ocr-lang", "heb+eng", "-o", str(output), "--quiet"]), 0)
        self.assertEqual(json.loads(output.read_text(encoding="utf-8"))["options"]["ocr"]["model_route"], opts["model_route"])

    def test_explicit_hebrew_model_rejects_a_mixed_language_list(self) -> None:
        image = self.literature_scan()
        for model in ("auto", "modern", "modern-literature"):
            with self.subTest(model=model), self.assertRaisesRegex(ValueError, "requires ocr_lang='heb'"):
                heocr.extract(image, tesseract=FAKE, ocr_lang="heb+eng", ocr_model=model)
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            status = main([str(image), "--ocr-lang", "heb+eng", "--ocr-model", "auto"])
        self.assertNotEqual(status, 0)
        self.assertIn("ocr_model='auto' requires ocr_lang='heb'", err.getvalue())


class DownloadTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        patcher = mock.patch.dict(os.environ, {"HEOCR_MODELS": self.tmp.name})
        patcher.start()
        self.addCleanup(patcher.stop)

    def released(self, data: bytes) -> models.ReleasedModel:
        return models.ReleasedModel("heocr_test", hashlib.sha256(data).hexdigest(), len(data), "https://example.invalid/x", "10.0/x", "Apache-2.0")

    def test_download_checks_the_pin(self) -> None:
        with mock.patch.dict(models.MODELS, {"heocr_test": self.released(b"good bytes")}), mock.patch(
            "urllib.request.urlopen", return_value=io.BytesIO(b"good bytes")
        ):
            path = models.download("heocr_test")
        self.assertEqual(path.read_bytes(), b"good bytes")

    def test_mismatch_keeps_nothing(self) -> None:
        with mock.patch.dict(models.MODELS, {"heocr_test": self.released(b"good bytes")}), mock.patch(
            "urllib.request.urlopen", return_value=io.BytesIO(b"tampered")
        ):
            with self.assertRaises(models.ModelError):
                models.download("heocr_test")
        self.assertEqual(list(Path(self.tmp.name).iterdir()), [])

    def test_unavailable_legacy_phone_download_points_to_the_supported_selector(self) -> None:
        from urllib.error import HTTPError

        failure = HTTPError(models.MODELS["heocr_modern_v1"].url, 401, "Unauthorized", {}, None)
        with mock.patch("urllib.request.urlopen", side_effect=failure):
            with self.assertRaisesRegex(models.ModelError, "heocr --download-model phone-specialist"):
                models.download("heocr_modern_v1")
        self.assertEqual(list(Path(self.tmp.name).iterdir()), [])

    def test_registry_pins(self) -> None:
        r8b = models.MODELS["heocr_r8b"]
        self.assertEqual(r8b.sha256, "8cb22dbeb195c3c0ffbe9c66cf956d8c2052d3b1c4a872234a85c975c4526117")
        self.assertEqual((r8b.size, r8b.licence, r8b.doi), (3_633_477, "Apache-2.0", "10.5281/zenodo.24372346"))
        rivok = models.MODELS[routes.RIVOK_FULL]
        self.assertEqual(rivok.sha256, "09ef1830f3393c590791abf9c18deca14450c8e5d3b556249d63b0183cf7a426")
        self.assertEqual((rivok.size, rivok.licence, rivok.bundled), (5_678_607, "Apache-2.0", False))
        self.assertEqual(rivok.url, "https://huggingface.co/Rivok/tesseract-heb-rivok/resolve/"
                         "9253cacf097ab396a2fc36d633737c43af5c28a3/tessdata/heb_rivok.traineddata")

    def test_cli(self) -> None:
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            self.assertEqual(main(["--download-model", "no_such_model"]), 1)
        self.assertIn("unknown model", err.getvalue())
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            main([])


if __name__ == "__main__":
    unittest.main()


class BundledAndRoutesTest(unittest.TestCase):
    """D6 plumbing: models bundled in the package, and the route table for ``ocr_model="auto"``."""

    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        root = Path(self.tmp.name)
        self.cache, self.bundled = root / "cache", root / "bundled"
        self.cache.mkdir()
        self.bundled.mkdir()
        body = b"an invented model file"
        self.model = models.ReleasedModel("heocr_test", hashlib.sha256(body).hexdigest(), len(body), "https://example.invalid/m", "10.0/none", "Apache-2.0", bundled=True)
        self.body = body
        for patch in (mock.patch.dict(os.environ, {"HEOCR_MODELS": str(self.cache)}),
                      mock.patch.dict(models.MODELS, {"heocr_test": self.model}),
                      mock.patch("heocr.models.bundled_dir", return_value=self.bundled)):
            patch.start()
            self.addCleanup(patch.stop)

    def add_own_model(self, wheel, body=None) -> None:
        """The repository's own model and its notice, which every wheel holds: the real files."""
        from tests import PACKAGED_DIR

        wheel.writestr("heocr/models_data/orient-v1.onnx", (PACKAGED_DIR / "orient-v1.onnx").read_bytes() if body is None else body)
        wheel.writestr("heocr/models_data/NOTICE.orient-v1", b"a notice")
        wheel.writestr("heocr/models_data/order.onnx", (PACKAGED_DIR / "order.onnx").read_bytes())
        wheel.writestr("heocr/models_data/NOTICE.order", b"a notice")
        wheel.writestr("heocr/models_data/scan_tables.onnx", (PACKAGED_DIR / "scan_tables.onnx").read_bytes())
        wheel.writestr("heocr/models_data/NOTICE.scan_tables", b"a notice")
        wheel.writestr("heocr/models_data/heocr_line_router.onnx", (PACKAGED_DIR / "heocr_line_router.onnx").read_bytes())
        wheel.writestr("heocr/models_data/NOTICE.heocr_line_router", b"a notice")
        for name in ("heocr_lines_handwriting.alphabet.json", "heocr_lines_handwriting.priors.json.gz"):
            wheel.writestr(f"heocr/models_data/{name}", (PACKAGED_DIR / name).read_bytes())
        wheel.writestr("heocr/models_data/NOTICE.heocr_lines_handwriting", b"a notice")

    def add_own_model_tar(self, sdist) -> None:
        from tests import PACKAGED_DIR

        for name in ("orient-v1.onnx", "NOTICE.orient-v1", "order.onnx", "NOTICE.order", "scan_tables.onnx", "NOTICE.scan_tables",
                     "heocr_line_router.onnx", "NOTICE.heocr_line_router",
                     "heocr_lines_handwriting.alphabet.json",
                     "heocr_lines_handwriting.priors.json.gz", "NOTICE.heocr_lines_handwriting"):
            sdist.add(PACKAGED_DIR / name, arcname=f"heocr-0.0/src/heocr/models_data/{name}")

    def test_the_repositorys_own_model_is_checked_in_the_wheel_and_the_sdist(self) -> None:
        import tarfile
        from zipfile import ZipFile

        from scripts.fetch_models import main as fetch_models

        wheel_path = self.cache / "own.whl"
        args = ["--check-wheel", str(wheel_path), "--model", self.model.name]
        member = f"heocr/models_data/{self.model.name}.traineddata"
        for own, message in ((None, None), (b"another file", "is not the pinned file"), ("absent", "expected exactly one")):
            with ZipFile(wheel_path, "w") as wheel:
                wheel.writestr(member, self.body)
                if own != "absent":
                    self.add_own_model(wheel, own)
            if message is None:
                with contextlib.redirect_stdout(io.StringIO()):
                    self.assertEqual(fetch_models(args), 0)
            else:
                with self.assertRaisesRegex(SystemExit, message):
                    fetch_models(args)
        path = self.cache / "own.tar.gz"  # an sdist without it
        source = self.cache / "payload"
        source.write_bytes(self.body)
        with tarfile.open(path, "w:gz") as sdist:
            sdist.add(source, arcname=f"heocr-0.0/src/heocr/{member[len('heocr/'):]}")
        with self.assertRaisesRegex(SystemExit, "expected exactly one"):
            fetch_models(["--check-sdist", str(path), "--model", self.model.name])

    def test_a_wheel_without_the_handwriting_decoder_files_is_refused(self) -> None:
        from zipfile import ZipFile

        from scripts.fetch_models import main as fetch_models

        wheel_path = self.cache / "decoder.whl"
        args = ["--check-wheel", str(wheel_path), "--model", self.model.name]
        for missing in ("heocr_lines_handwriting.alphabet.json", "heocr_lines_handwriting.priors.json.gz"):
            with self.subTest(missing=missing):
                with ZipFile(wheel_path, "w") as wheel:
                    wheel.writestr(f"heocr/models_data/{self.model.name}.traineddata", self.body)
                    self.add_own_model(wheel)
                with ZipFile(wheel_path) as wheel:
                    members = {name: wheel.read(name) for name in wheel.namelist() if not name.endswith("/" + missing)}
                with ZipFile(wheel_path, "w") as wheel:
                    for name, body in members.items():
                        wheel.writestr(name, body)
                with self.assertRaisesRegex(SystemExit, f"expected exactly one models_data/{missing}"):
                    fetch_models(args)

    def test_the_model_fetcher_runs_without_the_package_dependencies(self) -> None:
        """The publish job runs scripts/fetch_models.py with only build and twine installed: importing heocr must not need
        defusedxml or the other run-time dependencies (#491 imported defusedxml at import time)."""
        root = Path(__file__).resolve().parents[1]
        code = ("import sys\nfor name in ('defusedxml', 'numpy', 'onnxruntime', 'PIL', 'pypdfium2'):\n    sys.modules[name] = None\n"
                "sys.path[:0] = ['src', '.']\nimport heocr, heocr.models\nfrom scripts import fetch_models\n")
        run = subprocess.run([sys.executable, "-I", "-c", code], cwd=root, capture_output=True, text=True, timeout=120)
        self.assertEqual(run.returncode, 0, run.stderr[-800:])

    def test_the_handwriting_reader_is_named_and_sized_alike_everywhere(self) -> None:
        """One version, sha and size for the bundled handwriting reader in the pin, its notice and the docs (a swap touches all)."""
        import re

        from heocr import api
        from heocr.ocr import handwriting_lines, handwriting_reader

        root = Path(__file__).resolve().parents[1]
        data = root / "src" / "heocr" / "models_data"
        model = models.HANDWRITING_READER
        version = models.MODEL_IDENTITIES["heocr_lines_handwriting"][1]
        name = f"heocr-reader-handwriting {version}"
        notice = (data / "NOTICE.heocr_lines_handwriting").read_text(encoding="utf-8")
        self.assertIn(name, notice.splitlines()[0])
        self.assertIn(f"sha256 {model.sha256}, {model.size:,} bytes.", notice)
        self.assertEqual(model.url, f"https://huggingface.co/HeOCR/heocr-reader-handwriting/resolve/{model.hf_revision}/"
                                    f"heocr-reader-handwriting-{version}.onnx")
        self.assertEqual(handwriting_lines.TOOL, name)
        guide = (root / "docs" / "guide.md").read_text(encoding="utf-8")
        for text in (handwriting_lines.__doc__, handwriting_reader.__doc__, api.extract.__doc__,
                     (data / "README.md").read_text(encoding="utf-8"), guide):
            self.assertEqual(set(re.findall(r"heocr-reader-handwriting (v\d+\.\d+)", text)), {version})
        self.assertIn(f"{name} (Apache-2.0, {round(model.size / 2**20)} MB, int8 ONNX)", guide)

    def test_the_decoder_files_are_the_pinned_bytes_on_every_checkout(self) -> None:
        """Git must not rewrite the decoder files' line endings (Windows broke the alphabet's pin once, #490)."""
        from heocr.models import sha256_of
        from heocr.ocr.handwriting_lines import ALPHABET_SHA256, PRIORS_SHA256

        root = Path(__file__).resolve().parents[1]
        data = root / "src" / "heocr" / "models_data"
        attributes = (root / ".gitattributes").read_text(encoding="utf-8").splitlines()
        for name, pin in (("heocr_lines_handwriting.alphabet.json", ALPHABET_SHA256),
                          ("heocr_lines_handwriting.priors.json.gz", PRIORS_SHA256)):
            self.assertIn(f"src/heocr/models_data/{name} -text", attributes)
            self.assertEqual(sha256_of(data / name), pin, name)

    def test_the_print_reader_is_bundled_and_named_and_sized_alike_everywhere(self) -> None:
        """The line reader of old print ships in the wheel (0.4.10): one version, sha and size in the pin, its notice and the docs."""
        from scripts.fetch_models import bundled_models

        root = Path(__file__).resolve().parents[1]
        model = models.PRINT_LINE_READER
        version = models.MODEL_IDENTITIES["heocr_lines_print"][1]
        self.assertTrue(model.bundled)
        self.assertIn(model.name, bundled_models())
        self.assertEqual(model.url, f"https://huggingface.co/HeOCR/heocr-reader-print/resolve/{model.hf_revision}/"
                                    f"heocr-reader-print-{version}.onnx")
        notice = (root / "src" / "heocr" / "models_data" / "NOTICE.heocr_lines_print").read_text(encoding="utf-8")
        self.assertIn(f"heocr-reader-print {version}", notice.splitlines()[0])
        self.assertIn(f"sha256 {model.sha256}, {model.size:,} bytes.", notice)
        self.assertTrue((root / "src" / "heocr" / "models_data" / "LICENSE.heocr_lines_print").is_file())
        guide = (root / "docs" / "guide.md").read_text(encoding="utf-8")
        self.assertIn(f"`heocr-reader-print-{version}` ({model.size / 1e6:.1f} MB", guide)
        self.assertIn(f"(heocr-reader-print {version}", (root / "src" / "heocr" / "models_data" / "README.md").read_text(encoding="utf-8"))

    def test_package_data_ships_every_tracked_decoder_file(self) -> None:
        """pyproject's package-data must name each data file the installed code opens (lost once on a carry to main)."""
        import tomllib
        from pathlib import Path

        root = Path(__file__).resolve().parents[1]
        patterns = tomllib.loads((root / "pyproject.toml").read_text())["tool"]["setuptools"]["package-data"]["heocr"]
        for name in ("heocr_lines_handwriting.alphabet.json", "heocr_lines_handwriting.priors.json.gz"):
            self.assertTrue(any(Path(f"models_data/{name}").match(p) for p in patterns), name)

    def test_wheel_check_requires_the_selected_model_bytes(self) -> None:
        from zipfile import ZipFile

        from scripts.fetch_models import main as fetch_models

        wheel_path = self.cache / "test.whl"
        args = ["--check-wheel", str(wheel_path), "--model", self.model.name]
        member = f"heocr/models_data/{self.model.name}.traineddata"
        with ZipFile(wheel_path, "w") as wheel:
            wheel.writestr("heocr/models_data/README.md", b"source-built wheel")
            self.add_own_model(wheel)
        with self.assertRaisesRegex(SystemExit, "expected exactly one"):
            fetch_models(args)
        for payload in (self.body + b"x", self.body):
            with ZipFile(wheel_path, "w") as wheel:
                self.add_own_model(wheel)
                wheel.writestr(member, payload)
            if payload == self.body:
                with contextlib.redirect_stdout(io.StringIO()):
                    self.assertEqual(fetch_models(args), 0)
            else:
                with self.assertRaisesRegex(SystemExit, "does not match the pinned hash and size"):
                    fetch_models(args)

    def test_a_bundled_model_resolves_without_a_download(self) -> None:
        with self.assertRaises(models.ModelError):
            models.resolve("heocr_test")
        (self.bundled / "heocr_test.traineddata").write_bytes(self.body)
        path, name, released = models.resolve("heocr_test")
        self.assertEqual((path.parent, name, released), (self.bundled, "heocr_test", self.model))

    def test_the_download_cache_comes_before_the_bundled_copy(self) -> None:
        (self.bundled / "heocr_test.traineddata").write_bytes(self.body)
        (self.cache / "heocr_test.traineddata").write_bytes(self.body)
        self.assertEqual(models.resolve("heocr_test")[0].parent, self.cache)

    def test_a_wrong_file_in_the_cache_does_not_hide_the_packaged_copy(self) -> None:
        (self.bundled / "heocr_test.traineddata").write_bytes(self.body)
        (self.cache / "heocr_test.traineddata").write_bytes(b"a partial download")
        path, name, released = models.resolve("heocr_test")
        self.assertEqual((path.parent, name, released), (self.bundled, "heocr_test", self.model))
        self.assertEqual(models.locate(self.model).parent, self.bundled)

    def test_wrong_files_in_both_places_are_refused(self) -> None:
        (self.bundled / "heocr_test.traineddata").write_bytes(b"another file")
        (self.cache / "heocr_test.traineddata").write_bytes(b"a partial download")
        with self.assertRaisesRegex(models.ModelError, "not the released file"):
            models.resolve("heocr_test")

    def test_an_explicit_path_is_never_replaced_by_another_copy(self) -> None:
        (self.bundled / "heocr_test.traineddata").write_bytes(self.body)
        elsewhere = self.cache / "elsewhere"
        elsewhere.mkdir()
        (elsewhere / "heocr_test.traineddata").write_bytes(b"not the released file")
        with self.assertRaisesRegex(models.ModelError, "not the released file"):
            models.resolve(str(elsewhere / "heocr_test.traineddata"))

    def test_only_a_bundled_model_is_looked_for_in_the_package(self) -> None:
        other = replace(self.model, name="heocr_other", bundled=False)
        (self.bundled / "heocr_other.traineddata").write_bytes(self.body)
        with mock.patch.dict(models.MODELS, {"heocr_other": other}):
            with self.assertRaisesRegex(models.ModelError, "download-model heocr_other"):
                models.resolve("heocr_other")

    def test_the_bundled_files_are_the_route_recognizers_and_the_photo_files(self) -> None:
        with mock.patch.dict(models.MODELS, clear=False):
            models.MODELS.pop("heocr_test")
            bundled = {m.name for m in (*models.MODELS.values(), models.PHOTO_DETECTOR, models.SHEET_FLATTENER, models.LINE_READER) if m.bundled}
        # 0.4.14: the old-print, literature and pointed recognizers ship too, so the default reading of those kinds of
        # print needs no download.
        self.assertEqual(bundled, {"heocr_modern_measured", "heocr_phist_measured", "heocr_literature", "heocr_pointed",
                                   "ppocrv5_mobile_det", "uvdoc_flat_int8", "heocr_lines_modern"})
        self.assertEqual(models.PHOTO_DETECTOR.suffix, ".onnx")
        for old in ("heocr_modern_v1", "heocr_oldprint_v1"):
            self.assertFalse(models.MODELS[old].bundled, old)

    def test_the_files_in_the_source_tree_are_the_pinned_ones_or_absent(self) -> None:
        from tests import PACKAGED_DIR

        for model in (models.MODELS["heocr_modern_measured"], models.PHOTO_DETECTOR):
            path = PACKAGED_DIR / f"{model.name}{model.suffix}"
            if path.is_file():
                self.assertEqual((path.stat().st_size, models.sha256_of(path)), (model.size, model.sha256), path.name)

    def test_the_wheel_check_covers_the_detector_and_refuses_stray_files(self) -> None:
        from zipfile import ZipFile

        from scripts.fetch_models import main as fetch_models

        wheel_path = self.cache / "test.whl"
        detector = replace(models.PHOTO_DETECTOR, sha256=hashlib.sha256(self.body).hexdigest(), size=len(self.body))
        args = ["--check-wheel", str(wheel_path), "--model", "ppocrv5_mobile_det"]
        with mock.patch.object(models, "PHOTO_DETECTOR", detector), \
                mock.patch("scripts.fetch_models.PHOTO_DETECTOR", detector):
            with ZipFile(wheel_path, "w") as wheel:
                self.add_own_model(wheel)
                wheel.writestr("heocr/models_data/ppocrv5_mobile_det.onnx", self.body)
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(fetch_models(args), 0)
            with ZipFile(wheel_path, "w") as wheel:
                self.add_own_model(wheel)
                wheel.writestr("heocr/models_data/ppocrv5_mobile_det.onnx", self.body + b"x")
            with self.assertRaisesRegex(SystemExit, "does not match the pinned hash and size"):
                fetch_models(args)
            with ZipFile(wheel_path, "w") as wheel:
                self.add_own_model(wheel)
                wheel.writestr("heocr/models_data/ppocrv5_mobile_det.onnx", self.body)
                wheel.writestr("heocr/models_data/heocr_stale.traineddata", b"left over")
            with self.assertRaisesRegex(SystemExit, "is not a bundled file"):
                fetch_models(args)

    def test_the_sdist_check_reads_the_source_distribution(self) -> None:
        import tarfile

        from scripts.fetch_models import main as fetch_models

        path = self.cache / "heocr-0.0.tar.gz"
        member = f"heocr-0.0/src/heocr/models_data/{self.model.name}.traineddata"
        args = ["--check-sdist", str(path), "--model", self.model.name]
        for payload in (self.body, self.body + b"x"):
            source = self.cache / "payload"
            source.write_bytes(payload)
            with tarfile.open(path, "w:gz") as sdist:
                sdist.add(source, arcname=member)
                self.add_own_model_tar(sdist)
            if payload == self.body:
                with contextlib.redirect_stdout(io.StringIO()):
                    self.assertEqual(fetch_models(args), 0)
            else:
                with self.assertRaisesRegex(SystemExit, "does not match the pinned hash and size"):
                    fetch_models(args)

    def test_a_bundled_copy_must_match_its_pin(self) -> None:
        (self.bundled / "heocr_test.traineddata").write_bytes(b"not the released file")
        with self.assertRaises(models.ModelError):
            models.resolve("heocr_test")

    def test_the_route_table_names_revision_pinned_models_of_its_domains(self) -> None:
        from heocr.ocr import routes

        self.assertEqual(set(routes.ROUTES), set(routes.DOMAINS))
        self.assertIn(routes.DEFAULT_DOMAIN, routes.DOMAINS)
        for domain in routes.DOMAINS:
            model = models.MODELS[routes.model_for(domain)]
            self.assertEqual((model.domain, model.bundled, model.licence), (domain, True, "Apache-2.0"))  # all in the wheel
            self.assertRegex(model.sha256, r"^[0-9a-f]{64}$")
            self.assertRegex(model.hf_revision, r"^[0-9a-f]{40}$")
            self.assertIn(f"/resolve/{model.hf_revision}/", model.url)
        with self.assertRaises(ValueError):
            routes.model_for("handwriting")


class AutoRouteTest(unittest.TestCase):
    """``ocr_model="auto"`` (D6): one model per document, from the route table and, when it offers more than
    one, a probe of a few of the first OCR page's lines. The text and the models are invented."""

    setUp = ModelRouteTest.setUp  # the same fake Tesseract and tessdata, without rerunning that class's tests

    def page_tsv(self, conf: str) -> dict:
        rows = ["level\tpage_num\tblock_num\tpar_num\tline_num\tword_num\tleft\ttop\twidth\theight\tconf\ttext"]
        for ln, words in enumerate([["שורה", "ראשונה", "של", "דף"], ["שורה", "שנייה", "של", "דף"], ["שורה", "שלישית", "של", "דף"]], 1):
            for n, w in enumerate(words, 1):
                rows.append(f"5\t1\t1\t1\t{ln}\t{n}\t{1800 - 300 * n}\t{100 * ln}\t250\t60\t{conf}\t{w}")
        path = Path(self.tmp.name) / "page.tsv"
        path.write_text("\n".join(rows) + "\n", encoding="utf-8")
        return {"FAKE_TSV": str(path)}

    def measured_models(self):
        self.cache.mkdir(exist_ok=True)
        pins = {}
        for name in routes.candidates().values():
            body = ("an invented model " + name).encode()
            (self.cache / f"{name}.traineddata").write_bytes(body)
            pins[name] = replace(models.MODELS[name], sha256=hashlib.sha256(body).hexdigest(), size=len(body))
        return pins

    def line_reads(self, *, confidence="80", old="20", literature="20", pointed="שורה של דפוס חדש"):
        return {**self.page_tsv(confidence),
                "FAKE_LINE_HEOCR_PHIST_MEASURED": "שורה של דפוס ישן",
                "FAKE_CONF_HEOCR_PHIST_MEASURED": old,
                "FAKE_LINE_HEOCR_LITERATURE": "קטע מתוך סיפור קצר",
                "FAKE_CONF_HEOCR_LITERATURE": literature,
                "FAKE_LINE_HEOCR_POINTED": pointed}

    def route(self, doc):
        record = doc.to_dict()["options"]["ocr"]["model_route"]
        self.assertTrue(doc.blocks)
        self.assertEqual(doc.blocks[0].ocr["model_route"], record)
        self.assertEqual(heocr.validate(doc.to_dict()), [])
        return record

    def recognition_langs(self) -> list[tuple[str, str]]:
        calls = [json.loads(line) for line in self.log.read_text(encoding="utf-8").splitlines()]
        return [(c[c.index("-l") + 1], c[c.index("--psm") + 1]) for c in calls if c and "-l" in c and "--psm" in c]

    def test_one_candidate_needs_no_probe(self) -> None:
        stock_routes = dict.fromkeys(routes.DOMAINS)
        with mock.patch.dict(os.environ, self.page_tsv("80")), mock.patch.dict(routes.ROUTES, stock_routes):
            doc = heocr.extract(SCAN, tesseract=FAKE, ocr_model="auto")
        self.assertEqual(self.route(doc), {"domain": routes.DEFAULT_DOMAIN, "model": "heb",
                                         "mode": "auto", "reason": "single_candidate"})
        self.assertEqual({lang for lang, _ in self.recognition_langs()}, {"heb"})

    def test_confidence_routes_to_old_print_or_literature(self) -> None:
        pins = self.measured_models()
        for domain, env in (("old-print", self.line_reads(old="95")),
                            ("modern-literature", self.line_reads(literature="95"))):
            with self.subTest(domain=domain), mock.patch.dict(models.MODELS, pins), mock.patch.dict(os.environ, env):
                self.log.unlink(missing_ok=True)
                doc = heocr.extract(SCAN, tesseract=FAKE, ocr_model="auto", check_numbers=False)
                route = self.route(doc)
                self.assertEqual((route["domain"], route["reason"]), (domain, "probe"))
                self.assertGreater(route["scores"][domain], route["scores"][routes.DEFAULT_DOMAIN])
                name = routes.model_for(domain)
                self.assertEqual(route["model"], name)
                self.assertIn((name, "3"), self.recognition_langs())
                self.assertEqual(doc.components[f"tesseract:{name}.hf_revision"], pins[name].hf_revision)

    def test_pointing_wins_before_the_other_line_probes(self) -> None:
        pins = self.measured_models()
        env = self.line_reads(pointed="דָּג קָטָן שָׂחָה בַּנָּהָר")
        with mock.patch.dict(models.MODELS, pins), mock.patch.dict(os.environ, env):
            doc = heocr.extract(SCAN, tesseract=FAKE, ocr_model="auto", check_numbers=False)
        route = self.route(doc)
        self.assertEqual((route["domain"], route["reason"], route["model"]),
                         ("pointed", "probe_niqqud", "heocr_pointed"))
        self.assertGreaterEqual(route["niqqud_density"], routes.POINTED_MIN_DENSITY)
        self.assertIn(("heocr_pointed", "3"), self.recognition_langs())
        self.assertNotIn(("heocr_phist_measured", "7"), self.recognition_langs())
        self.assertNotIn(("heocr_literature", "7"), self.recognition_langs())

    def pointed_scan(self) -> bytes:
        """Redraw the outside retest's invented layout with ink and vowel dots."""
        from PIL import Image, ImageDraw

        image = Image.new("L", (1400, 1250), 255)
        pen = ImageDraw.Draw(image)
        for y in (130, 225, 320, 415, 510):
            for x in range(360, 1200, 44):
                pen.rectangle((x, y, x + 23, y + 30), fill=25)
                pen.ellipse((x + 9, y + 37, x + 13, y + 41), fill=25)
        buffer = io.BytesIO()
        image.save(buffer, "PNG", dpi=(300, 300))
        return buffer.getvalue()

    def test_auto_attaches_the_final_readers_once_per_scan(self) -> None:
        image = self.pointed_scan()
        pins = self.measured_models()
        for model, env in (
            ("heocr_pointed", self.line_reads(pointed="דָּג קָטָן שָׂחָה בַּנָּהָר")),
            ("heocr_modern_measured", self.line_reads(old="60", literature="70")),
        ):
            with self.subTest(model), mock.patch.dict(models.MODELS, pins), mock.patch.dict(os.environ, env), \
                    mock.patch("heocr.ocr.crnn.line_reader_for", return_value=object()) as load, \
                    mock.patch("heocr.ocr.crnn.read_page_lines", return_value=0) as read:
                doc = heocr.extract(image, tesseract=FAKE, ocr_model="auto", ocr_line_reader=True,
                                    check_numbers=False, ocr_photo_pieces=False)
                self.assertEqual(doc.options["ocr"]["model_route"]["model"], model)
                load.assert_called_once_with(doc, model)
                read.assert_called_once()
                self.assertNotIn("ocr_line_reader_refused", doc.pages[0].signals)
                self.assertIsNone(doc._crnn)

    def test_auto_attaches_a_matching_line_reader_to_each_rtl_continuation_scan(self) -> None:
        from tests.synth.inspection import EXPECTED, continuation

        golden = EXPECTED["rtl-blank-scan.pdf"]
        pins = self.measured_models()
        with mock.patch.dict(models.MODELS, pins), mock.patch.dict(os.environ, self.line_reads()), \
                mock.patch("heocr.ocr.crnn.line_reader_for", return_value=object()) as load, \
                mock.patch("heocr.ocr.crnn.read_page_lines", return_value=0) as read:
            doc = heocr.extract(continuation(scan=True), tesseract=FAKE, ocr_model="auto", ocr_line_reader=True,
                                check_numbers=False, ocr_photo_pieces=False)
        self.assertEqual([page.route for page in doc.pages], ["ocr", "ocr"])
        tables = [block for block in doc.blocks if block.cells]
        self.assertEqual([block.page for block in tables], [0, 1])
        self.assertEqual(len(tables[0].cells), golden["continued_after_row"])
        self.assertEqual(
            [[bool(cell.text) for cell in row] for block in tables for row in block.cells],
            [[bool(value) for value in row] for row in golden["rows"]],
        )
        self.assertEqual(load.call_args_list, [mock.call(doc, "heocr_modern_measured")] * 2)
        self.assertEqual(read.call_count, 2)
        for page in doc.pages:
            self.assertNotIn("ocr_line_reader_refused", page.signals)

    def test_auto_records_the_reason_if_the_selected_reader_is_missing(self) -> None:
        image = self.pointed_scan()
        pins = self.measured_models()
        env = self.line_reads(pointed="דָּג קָטָן שָׂחָה בַּנָּהָר")
        with mock.patch.dict(models.MODELS, pins), mock.patch.dict(os.environ, env), \
                mock.patch("heocr.ocr.crnn.line_reader_for", return_value=None), \
                mock.patch("heocr.ocr.crnn.read_page_lines") as read:
            doc = heocr.extract(image, tesseract=FAKE, ocr_model="auto", ocr_line_reader=True,
                                check_numbers=False, ocr_photo_pieces=False)
        read.assert_not_called()
        self.assertEqual(doc.pages[0].signals["ocr_line_reader_refused"],
                         {"model": "heocr_pointed", "reason": "line_reader_unavailable"})

    def test_density_counts_attached_vowels_and_meteg_once(self) -> None:
        self.assertEqual(routes.point_density("־ ְ א בּ שׁ גָֽ"), (4, 0.25))
        self.assertEqual(routes.point_density("123 ־"), (0, 0.0))
        self.assertEqual(routes.point_density("בּשׁ"), (2, 0.0))

    def test_a_routed_model_that_is_not_here_falls_back_to_stock_and_says_so(self) -> None:
        with mock.patch.dict(os.environ, self.page_tsv("80")), mock.patch("heocr.models.bundled_dir", return_value=self.cache / "none"):
            doc = heocr.extract(SCAN, tesseract=FAKE, ocr_model="auto", check_numbers=False)
        route = self.route(doc)
        self.assertIn("routed_model_unavailable", doc.flags)
        self.assertEqual(route["model"], "heb")
        self.assertEqual(route["unavailable"], "heocr_modern_measured")

    def test_a_missing_tesseract_is_not_called_a_missing_model(self) -> None:
        # No model can read without Tesseract, whether or not its file is here.
        for folder in (models.bundled_dir(), self.cache / "none"):
            with self.subTest(folder=folder.name), mock.patch("heocr.models.bundled_dir", return_value=folder):
                doc = heocr.extract(SCAN, tesseract=str(self.cache / "no-such-program"), ocr_model="auto", check_numbers=False)
                self.assertIn("tesseract_unavailable", doc.flags)
                self.assertNotIn("routed_model_unavailable", doc.flags)
                self.assertIn("tesseract not found", doc.unread[0].detail)
                self.assertEqual(heocr.validate(doc.to_dict()), [])

    def test_tesseract_that_starts_the_second_time_still_reads(self) -> None:
        from heocr.ocr import tesseract

        run, calls = tesseract._run, []

        def slow_start(argv, timeout):
            calls.append(argv)
            if len(calls) == 1:
                raise tesseract.OcrUnavailable("tesseract timed out")
            return run(argv, timeout)

        with mock.patch.dict(os.environ, self.page_tsv("80")), mock.patch.object(tesseract, "_run", slow_start):
            doc = heocr.extract(SCAN, tesseract=FAKE, ocr_model="auto", check_numbers=False)
        self.assertEqual(calls[0][-1], "--version")
        self.assertEqual(doc.blocks[0].ocr["lang"], "heb")
        self.assertIn("routed_model_unavailable", doc.flags)
        self.assertNotIn("tesseract_unavailable", doc.flags)

    def test_close_scan_can_select_any_of_the_three_score_profiles(self) -> None:
        pins = self.measured_models()
        cases = (
            ("93.51", "92.54", "92.97", "modern-documents"),
            ("92.46", "91.97", "92.57", "modern-literature"),
            ("92.74", "92.69", "93.38", "old-print"),
        )
        for confidence, old, literature, domain in cases:
            with self.subTest(domain=domain):
                env = self.line_reads(confidence=confidence, old=old, literature=literature)
                with mock.patch.dict(models.MODELS, pins), mock.patch.dict(os.environ, env):
                    self.log.unlink(missing_ok=True)
                    doc = heocr.extract(SCAN, tesseract=FAKE, ocr_model="auto", check_numbers=False)
                route = self.route(doc)
                self.assertEqual((route["domain"], route["reason"]), (domain, "probe_nearest"))
                self.assertIn((routes.model_for(domain), "3"), self.recognition_langs())

    def test_partial_probe_uses_the_best_available_score(self) -> None:
        self.assertEqual(routes._choose_scan_domain({routes.DEFAULT_DOMAIN: 0.8, "old-print": 0.81}),
                         ("old-print", "probe"))

    def test_close_scan_with_repeated_administrative_fields_stays_modern(self) -> None:
        from types import SimpleNamespace

        fields = ("טופס בדיקה מספר 812/34", "תאריך קבלת המסמך 04/05/2026", "אין הערות נוספות")
        literature_score, old_score = 93.38, 92.69

        def route_for(texts, modern_score):
            doc = SimpleNamespace(_route={"crops": [(None, 300, text, [modern_score]) for text in texts]})
            responses = [([], []), (list(texts), [literature_score]), (list(texts), [old_score])]
            with mock.patch.object(routes, "_reread", side_effect=responses), \
                    mock.patch("heocr.pdf.reader.misspelt_share", return_value=0):
                routes._decide(doc)
            return doc._route

        office = route_for(fields, 92.74)
        self.assertEqual((office["domain"], office["reason"], office["office_probe_rows"]),
                         ("modern-documents", "probe_office_fields", 2))
        for controls in (fields[:1] * 3, ("צללים ירדו על הגבעה", "טל השכים על פני האדמה", "קול נשמע בין העצים")):
            with self.subTest(controls=controls):
                self.assertEqual(route_for(controls, 92.74)["domain"], "old-print")
        self.assertNotEqual(route_for(fields, 85)["domain"], "modern-documents")

    def test_numbered_scan_uses_office_structure_outside_the_four_probe_crops(self) -> None:
        from types import SimpleNamespace

        lines = [
            "המסמך הועבר לבדיקה ביום ראשון",
            "יש לשמור עותק במקום נגיש",
            "התשובות נבדקות על ידי האחראי",
            "פרטים נוספים יישלחו בהמשך",
            "טופס הרשמה מספר 174/28",
            "1. ההצעה כוללת ערבות זמנית",
            "2. הספק אחראי על האספקה",
        ]
        doc = SimpleNamespace(_route={"pages": 0, "crops": []})
        image = mock.Mock()
        page = SimpleNamespace(lines=[
            SimpleNamespace(text=text, bbox=[0, 0, 120, 15], confidences=[88]) for text in lines
        ])
        probes = [([], []), (lines[:4], [93]), (lines[:4], [85])]
        with mock.patch.object(routes, "_reread", side_effect=probes), \
                mock.patch("heocr.pdf.reader.misspelt_share", return_value=0):
            self.assertFalse(routes.observe(doc, image, page, 300))
        self.assertEqual(image.crop.call_count, 4)
        self.assertEqual((doc._route["domain"], doc._route["reason"], doc._route["office_probe_numbered_rows"]),
                         ("modern-documents", "probe_office_structure", 2))

    def test_office_structure_survives_when_row_numbers_are_lost(self) -> None:
        from types import SimpleNamespace

        lines = ["טופס בדיקה מספר 267/19", "הצעת הספק כוללת 22 יחידות", "ערבות זמנית מכסה 9 יחידות", "האספקה כוללת 5 ארגזים"]
        sample = [(None, 300, text, [88]) for text in lines]
        for context, expected in ((lines, "modern-documents"), (lines[:2], "modern-literature")):
            with self.subTest(expected=expected):
                doc = SimpleNamespace(_route={"crops": sample, "office_lines": context})
                probes = [([], []), (lines, [93]), (lines, [85])]
                with mock.patch.object(routes, "_reread", side_effect=probes), \
                        mock.patch("heocr.pdf.reader.misspelt_share", return_value=0):
                    routes._decide(doc)
                self.assertEqual(doc._route["domain"], expected)

    def test_scan_with_clear_modern_evidence_keeps_the_document_model(self) -> None:
        pins = self.measured_models()
        with mock.patch.dict(models.MODELS, pins), mock.patch.dict(os.environ, self.line_reads(old="60", literature="70")):
            doc = heocr.extract(SCAN, tesseract=FAKE, ocr_model="auto", check_numbers=False)
        route = self.route(doc)
        self.assertEqual((route["domain"], route["reason"]), (routes.DEFAULT_DOMAIN, "probe"))
        self.assertEqual(self.recognition_langs().count(("heocr_modern_measured", "3")), 1)

    def test_empty_print_probes_leave_only_the_documents_score(self) -> None:
        from tests.synth.fake_tesseract import NOTHING

        pins = self.measured_models()
        env = {**self.line_reads(confidence="0"),
               "FAKE_LINE_HEOCR_LITERATURE": NOTHING, "FAKE_LINE_HEOCR_PHIST_MEASURED": NOTHING}
        with mock.patch.dict(models.MODELS, pins), mock.patch.dict(os.environ, env):
            doc = heocr.extract(SCAN, tesseract=FAKE, ocr_model="auto", check_numbers=False)
        route = self.route(doc)
        self.assertEqual((route["domain"], route["reason"]), (routes.DEFAULT_DOMAIN, "probe"))
        self.assertEqual(set(route["scores"]), {routes.DEFAULT_DOMAIN})

    def test_born_digital_pdf_is_modern_even_on_forced_ocr(self) -> None:
        pins = self.measured_models()
        body = make_pdf([PdfPage(lines=lines_block(["מסמך מקורי קצר"]))])
        with mock.patch.dict(models.MODELS, pins), mock.patch.dict(os.environ, self.line_reads(old="99")):
            native = heocr.extract(body, tesseract=FAKE, ocr_model="auto", check_numbers=False)
            self.assertFalse(self.log.exists())
            forced = heocr.extract(body, tesseract=FAKE, ocr_model="auto", force_ocr=True, check_numbers=False)
        expected = {"mode": "auto", "domain": routes.DEFAULT_DOMAIN, "model": "heocr_modern_measured",
                    "reason": "born_digital"}
        self.assertEqual(native.options["ocr"]["model_route"], expected)
        self.assertEqual(native.blocks[0].source, "text_layer")
        self.assertEqual(self.route(forced), expected)
        self.assertTrue(all(lang == "heocr_modern_measured" for lang, _ in self.recognition_langs()))

    def test_an_explicit_domain_bypasses_the_probe(self) -> None:
        pins = self.measured_models()
        with mock.patch.dict(models.MODELS, pins), mock.patch.dict(os.environ, self.line_reads(old="99")):
            doc = heocr.extract(SCAN, tesseract=FAKE, ocr_model="modern-literature", check_numbers=False)
        self.assertEqual(self.route(doc), {"mode": "fixed", "domain": "modern-literature",
                                          "model": "heocr_literature", "reason": "manual_override"})
        self.assertEqual(self.recognition_langs(), [("heocr_literature", "3")])

    def test_a_wrong_name_lists_the_kinds_of_print_too(self) -> None:
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            self.assertEqual(main(["--download-model", "oldprint"]), 1)
        for kind in ("old-print", "modern-literature", "pointed"):
            self.assertIn(kind, err.getvalue())

    def test_a_kind_of_print_needs_only_its_model_since_its_line_reader_is_bundled(self) -> None:
        for asked, files in (("old-print", ["heocr_phist_measured"]), ("modern-literature", ["heocr_literature"]),
                             ("modern-documents", ["heocr_modern_measured"]), ("heocr_lines_print", ["heocr_lines_print"]), ("heocr_r7", ["heocr_r7"])):
            err = io.StringIO()
            with self.subTest(asked), mock.patch("heocr.models.download", side_effect=lambda name: Path(f"{name}.traineddata")) as download, contextlib.redirect_stderr(err):
                self.assertEqual(main(["--download-model", asked]), 0)
                self.assertEqual([call.args[0] for call in download.call_args_list], files)
                self.assertNotIn("also fetching", err.getvalue())

    def test_pointed_print_fetches_its_line_reader_too(self) -> None:
        for asked in ("pointed", "heocr_pointed"):
            with self.subTest(asked), mock.patch("heocr.models.download", side_effect=lambda name: Path(f"{name}.traineddata")) as download, \
                    contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(main(["--download-model", asked]), 0)
                self.assertEqual([call.args[0] for call in download.call_args_list], ["heocr_pointed", "heocr_lines_pointed"])

    def test_cli_can_install_all_measured_models_explicitly(self) -> None:
        with mock.patch("heocr.models.download", side_effect=lambda name: Path(f"{name}.traineddata")) as download:
            with contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(main(["--download-model", "auto"]), 0)
        self.assertEqual(download.call_args_list, [mock.call(name) for name in (*routes.candidates().values(), "ppocrv5_mobile_det", "uvdoc_flat_int8", "heocr_lines_modern", "heocr_lines_print", "heocr_lines_pointed", "heocr_lines_handwriting", "numeric_lattice", "heocr_lines_table", "heocr_seg_handwriting", "heocr_seg_handwriting_onnx", "heocr_lines_handwriting_v1_2")])
