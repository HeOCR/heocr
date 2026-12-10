"""Invented baselines and ink for the photo gap reader."""

from dataclasses import replace
from io import BytesIO
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from PIL import Image, ImageDraw

import heocr
from heocr.ocr.tesseract import OcrLine, OcrResult, OcrUnavailable, OcrWord, Tesseract
from heocr.pdf.ocrlines import recover_photo_lines, retry_photo_dpi
from tests.test_ocr import FAKE
from tests.test_plain_reread import without_plain_reread


RECOVERED = ("השביל נפתח מחדש", "אפשר להמתין בחצר", "הכניסה ליד המגדל")


def fixture(slope=0.024):
    image = Image.new("L", (800, 600), 235)
    draw = ImageDraw.Draw(image)

    def shift(x):
        return round(slope * (x - 430))

    # Ink marks provide known row geometry. The fake OCR supplies invented text.
    for top in (177, 209, 240):
        for x in range(220, 666, 13):
            y = top + shift(x)
            draw.rectangle((x, y, x + 5, y + 14), fill=0)

    lines = []
    for i, top in enumerate((80, 140, 280, 325)):
        words = [
            OcrWord("כיתוב", [x, top + shift(x), x + 48, top + shift(x) + 20], 90)
            for x in range(210, 651, 52)
        ]
        box = [
            words[0].bbox[0],
            min(w.bbox[1] for w in words),
            words[-1].bbox[2],
            max(w.bbox[3] for w in words),
        ]
        lines.append(
            OcrLine("שורה קיימת", box, [90] * len(words), (str(i), "1"), words)
        )
    return image, OcrResult(lines)


class Probe:
    psm = 3

    def __init__(self, native, *, disagree=False, first_line=None):
        self.native = native
        self.disagree = disagree
        self.first_line = first_line
        self.calls = 0

    def recognize(self, image, dpi, psm=None):
        if psm is None:
            return self.native
        if psm != 7:
            return OcrResult([])
        index = self.calls // 2
        text = self.first_line if self.first_line and index == 0 else RECOVERED[index]
        if self.disagree and self.calls % 2:
            text = "כיתוב אחר לגמרי"
        self.calls += 1
        y = image.height / 2
        words = [
            OcrWord(word, [30 + n * 50, y - 5, 65 + n * 50, y + 5], 91)
            for n, word in enumerate(text.split())
        ]
        if self.first_line and index == 0:
            words[0].bbox[2] = 36
        return OcrResult(
            [OcrLine(text, [30, y - 5, 165, y + 5], [91] * len(words), words=words)]
        )


class PhotoDpiRetryTest(unittest.TestCase):
    def test_retry_requires_better_ink_coverage_without_losing_words_or_confidence(self):
        image, native = fixture(slope=0)
        recovered = OcrLine("שורה נוספת", [215, 173, 670, 195], [90, 90])
        candidate = OcrResult([*native.lines, recovered])
        engine = Mock()
        engine.recognize.return_value = candidate
        self.assertIs(retry_photo_dpi(engine, image, native), candidate)
        engine.recognize.assert_called_once_with(image, dpi=300)

        for other in (native, OcrResult([recovered]),
                      OcrResult([*native.lines, replace(recovered, confidences=[30, 30])])):
            with self.subTest(candidate=other):
                engine.recognize.return_value = other
                self.assertIs(retry_photo_dpi(engine, image, native), native)
        engine.recognize.side_effect = OcrUnavailable("test failure")
        self.assertIs(retry_photo_dpi(engine, image, native), native)

    @without_plain_reread
    def test_jpeg_entry_point_retries_the_same_pixels_and_preserves_page_size(self):
        from PIL import ExifTags
        from PIL.TiffImagePlugin import IFDRational

        image, native = fixture(slope=0)
        recovered = OcrLine("שורה נוספת", [215, 173, 670, 195], [90, 90], ("4", "1"))
        candidate = OcrResult([*native.lines, recovered])
        exif = Image.Exif()
        exif[ExifTags.IFD.Exif] = {ExifTags.Base.ExposureTime: IFDRational(1, 10)}
        for declared_dpi, expected in ((72, [72, 300]), (150, [150])):
            with self.subTest(declared_dpi=declared_dpi), TemporaryDirectory() as tmp:
                (Path(tmp) / "heb.traineddata").write_bytes(b"invented OCR model")
                encoded = BytesIO()
                image.save(encoded, format="JPEG", dpi=(declared_dpi, declared_dpi), exif=exif)
                calls = []

                def recognize(engine, raster, dpi=300, psm=None):
                    if psm is None:
                        calls.append((raster.mode, raster.tobytes(), dpi))
                        return native if dpi == declared_dpi else candidate
                    return OcrResult([])

                with (
                    patch.dict(os.environ, {"FAKE_TESSDATA": tmp}),
                    patch.object(Tesseract, "recognize", recognize),
                    patch("heocr.pdf.reader.skew_angle", return_value=0),
                ):
                    os.environ.pop("TESSDATA_PREFIX", None)
                    doc = heocr.extract(encoded.getvalue(), tesseract=FAKE, ocr_model="heb", check_numbers=False,
                                        photo_preprocess="gray-otsu-dpi-retry")
                self.assertEqual([dpi for _, _, dpi in calls], expected)
                self.assertTrue(all(mode == "L" and pixels == calls[0][1] for mode, pixels, _ in calls))
                self.assertEqual(doc.pages[0].width, image.width * 72 / declared_dpi)
                self.assertEqual(doc.pages[0].signals["render_dpi"], declared_dpi)
                self.assertEqual("ocr_photo_dpi_retry_accepted" in doc.pages[0].flags, declared_dpi == 72)
                self.assertEqual(heocr.validate(doc.to_dict()), [])


class PhotoGapTest(unittest.TestCase):
    def test_sheared_gap_restores_three_rows_without_replacing_native(self):
        image, native = fixture()
        probe = Probe(native)
        out = recover_photo_lines(probe, image, native, 72)
        self.assertEqual([line.text for line in out.lines[2:5]], list(RECOVERED))
        self.assertEqual(probe.calls, 6)
        for actual, original in zip(out.lines[:2] + out.lines[5:], native.lines):
            self.assertIs(actual, original)
        for row, line in zip((177, 209, 240), out.lines[2:5]):
            self.assertAlmostEqual((line.bbox[1] + line.bbox[3]) / 2, row + 7, delta=10)
            self.assertGreater(line.words[0].bbox[0], 150)

    def test_disagreeing_reread_retains_the_original_result(self):
        image, native = fixture()
        probe = Probe(native, disagree=True)
        self.assertIs(recover_photo_lines(probe, image, native, 72), native)
        self.assertEqual(probe.calls, 2)

    def test_a_line_emitted_elsewhere_in_the_page_blocks_insertion(self):
        image, native = fixture()
        already_read = replace(native.lines[0], bbox=[200, 170, 700, 197])
        native.lines.append(already_read)
        self.assertIs(recover_photo_lines(Probe(native), image, native, 72), native)

    def test_horizontal_gap_does_not_trigger_recovery(self):
        image, native = fixture(slope=0)
        probe = Probe(native)
        self.assertIs(recover_photo_lines(probe, image, native, 72), native)
        self.assertEqual(probe.calls, 0)

    def test_standalone_formats_recover_the_same_gap_and_log_attempts(self):
        image, native = fixture()
        jpeg = BytesIO()
        # Lossless transcodes of the decoded JPEG keep the working pixels and DPI equal.
        image.save(jpeg, format="JPEG", dpi=(150, 150))
        image = Image.open(jpeg).convert("L")
        with TemporaryDirectory() as tmp, patch.dict(os.environ, {"FAKE_TESSDATA": tmp}):
            (Path(tmp) / "heb.traineddata").write_bytes(b"invented OCR model")
            os.environ.pop("TESSDATA_PREFIX", None)
            texts = []
            for fmt in ("JPEG", "PNG", "TIFF"):
                for opt_out, disagree in ((False, False), (False, True), (True, False)):
                    with self.subTest(format=fmt, opt_out=opt_out, disagree=disagree):
                        encoded = jpeg if fmt == "JPEG" else BytesIO()
                        if fmt != "JPEG":
                            # Avoid the legacy low-DPI scan upsampling on these fixtures.
                            image.save(encoded, format=fmt, dpi=(150, 150))
                        probe = Probe(native, disagree=disagree)

                        def recognize(engine, raster, dpi=300, psm=None):
                            return probe.recognize(raster, dpi, psm)

                        opts = {"ocr_recover_lines": False} if opt_out else {}
                        with (
                            patch.object(Tesseract, "recognize", recognize),
                            patch("heocr.pdf.reader.skew_angle", return_value=0),
                        ):
                            doc = heocr.extract(encoded.getvalue(), tesseract=FAKE, ocr_model="heb",
                                                check_numbers=False, **opts)
                        visited = not opt_out or fmt == "JPEG"
                        added = 3 if visited and not disagree else 0
                        self.assertEqual(doc.pages[0].coverage.get("ocr_photo_gap_lines_recovered", 0), added)
                        self.assertEqual(bool(probe.calls), visited)
                        self.assertEqual(doc.pages[0].signals.get("ocr_line_recovery"),
                                         {"gaps_retried": 1, "lines_added": added} if not opt_out else None)
                        self.assertNotIn("image_ocr_upsampled", doc.pages[0].flags)
                        self.assertEqual(heocr.validate(doc.to_dict()), [])
                        if not opt_out and not disagree:
                            texts.append(doc.text)
            self.assertEqual(len(set(texts)), 1)

    def jpeg_with_native_fragments(self, first_line, fragment_count):
        image, native = fixture()
        encoded = BytesIO()
        image.save(encoded, format="JPEG", dpi=(72, 72))
        data = encoded.getvalue()
        with Image.open(BytesIO(data)) as decoded:
            initial = recover_photo_lines(
                Probe(native, first_line=first_line), decoded.convert("L"), native, 72
            )
        first = initial.lines[2]
        self.assertEqual(first.text, first_line)
        for i, word in enumerate(first.words[:fragment_count]):
            native.lines.append(
                OcrLine(
                    word.text, word.bbox, [word.confidence], ("late", str(i)), [word]
                )
            )

        with TemporaryDirectory() as tmp:
            (Path(tmp) / "heb.traineddata").write_bytes(b"invented OCR model")
            with patch.dict(os.environ, {"FAKE_TESSDATA": tmp}):
                os.environ.pop("TESSDATA_PREFIX", None)

                def extract():
                    probe = Probe(native, first_line=first_line)

                    def recognize(engine, raster, dpi=300, psm=None):
                        return probe.recognize(raster, dpi, psm)

                    with (
                        patch.object(Tesseract, "recognize", recognize),
                        patch("heocr.pdf.reader.skew_angle", return_value=0),
                    ):
                        doc = heocr.extract(
                            data, tesseract=FAKE, ocr_model="heb", check_numbers=False
                        )
                    return doc, probe.calls

                with (
                    patch(
                        "heocr.pdf.reader.recover_photo_lines",
                        side_effect=lambda engine, image, result, dpi, **options: result,
                    ),
                    patch(  # 0.4.9: the pixel-line pass for image files, too
                        "heocr.pdf.reader.recover_pixel_lines",
                        side_effect=lambda engine, gray, result, *args, **options: result,
                    ),
                ):
                    baseline, baseline_calls = extract()
                doc, candidate_calls = extract()
        self.assertEqual(baseline_calls, 0)
        self.assertEqual(candidate_calls, 6)
        return baseline, doc

    def test_jpeg_drops_a_narrow_word_already_emitted_in_a_native_fragment(self):
        baseline, doc = self.jpeg_with_native_fragments("גן נפתח מחדש", 1)
        self.assertEqual(baseline.text.split().count("גן"), 1)
        self.assertEqual(doc.text.split().count("גן"), 1)
        self.assertIn(
            "נפתח מחדש", [line.text for block in doc.blocks for line in block.lines]
        )
        self.assertEqual(doc.pages[0].coverage["ocr_photo_gap_lines_recovered"], 3)
        baseline_words = sum(block.ocr["words"] for block in baseline.blocks)
        self.assertEqual(
            sum(block.ocr["words"] for block in doc.blocks), baseline_words + 8
        )
        self.assertEqual(heocr.validate(doc.to_dict()), [])

    def test_jpeg_rejects_strip_when_dedup_leaves_a_lone_numeral(self):
        baseline, doc = self.jpeg_with_native_fragments("גן נפתח 37", 2)
        self.assertNotIn("37", doc.text.split())
        self.assertEqual(doc.pages[0].signals.pop("ocr_line_recovery"), {"gaps_retried": 1, "lines_added": 0})
        self.assertEqual(doc.to_dict(), baseline.to_dict())
        self.assertEqual(heocr.validate(doc.to_dict()), [])
