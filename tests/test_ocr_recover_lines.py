"""The recovery option uses the same working raster across image containers."""

from hashlib import sha256
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, mock

from PIL import Image, ImageDraw

import heocr
from tests.test_ocr import FAKE


def encode(image, kind, exif=None):
    sink = BytesIO()
    options = {"dpi": (96, 96)}
    if exif is not None:
        options["exif"] = exif
    image.save(sink, format=kind, **options)
    return sink.getvalue()


class ImageLineRecoveryTest(TestCase):
    def inputs(self, camera):
        image = Image.new("L", (600, 800), 255)
        draw = ImageDraw.Draw(image)
        draw.rectangle((180, 100, 520, 109), fill=48)
        draw.rectangle((180, 200, 520, 209), fill=13)
        exif = Image.Exif()
        if camera:
            exif[271] = "Invented camera"
        jpeg = encode(image, "JPEG", exif)
        with Image.open(BytesIO(jpeg)) as decoded:
            decoded.load()
            return [jpeg, encode(decoded, "PNG", exif), encode(decoded, "TIFF", exif)]

    def test_same_pixels_select_the_same_scan_or_photo_recovery(self):
        for camera in (False, True):
            with self.subTest(camera=camera), TemporaryDirectory() as root:
                tessdata = Path(root)
                (tessdata / "heb.traineddata").write_bytes(b"fake model")
                visits = []

                def recovery(engine, working, result, scale, *unused):
                    visits.append((working.size, sha256(working.tobytes()).hexdigest(), scale))
                    return result

                with (
                    mock.patch.dict("os.environ", {"FAKE_TESSDATA": root}),
                    mock.patch("heocr.pdf.reader.recover_scan_lines", side_effect=recovery) as scan,
                    mock.patch("heocr.pdf.reader.recover_photo_lines", side_effect=recovery) as photo,
                ):
                    for data in self.inputs(camera):
                        doc = heocr.extract(data, tesseract=FAKE, ocr_model="heb", check_numbers=False,
                                            ocr_recover_lines=True)
                        self.assertTrue(doc.options["ocr"]["recover_lines"])
                        self.assertEqual(doc.pages[0].signals["ocr_line_recovery"], "photo" if camera else "scan")
                self.assertEqual((scan.call_count, photo.call_count), (0, 3) if camera else (3, 0))
                self.assertEqual(len(set(visits)), 1)
                self.assertEqual(visits[0][0], (600, 800) if camera else (1200, 1600))

    def test_default_keeps_the_legacy_png_route(self):
        data = self.inputs(False)[1]
        with TemporaryDirectory() as root:
            (Path(root) / "heb.traineddata").write_bytes(b"fake model")
            with (
                mock.patch.dict("os.environ", {"FAKE_TESSDATA": root}),
                mock.patch("heocr.pdf.reader.recover_scan_lines") as scan,
                mock.patch("heocr.pdf.reader.recover_photo_lines") as photo,
            ):
                doc = heocr.extract(data, tesseract=FAKE, ocr_model="heb", check_numbers=False)
        self.assertNotIn("ocr_line_recovery", doc.pages[0].signals)
        scan.assert_not_called()
        photo.assert_not_called()
