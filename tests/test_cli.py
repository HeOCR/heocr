import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import heocr
from heocr import validate
from heocr.api import DEFAULT_MODEL
from heocr.cli import _parser, _tesseract_warning, main
from tests.synth.pdf import PdfPage, TextLine, make_pdf


class HelpTest(unittest.TestCase):
    def test_help_groups_and_common_options(self):
        help_text = _parser().format_help()
        headings = ['Common options', 'Document formats and conversion', 'Forms and tables', 'OCR engines and models', 'Handwriting', 'Reading order and text repairs', 'Photos and scans', 'Hybrid OCR and costs', 'Whole-page VLM (opt-in']
        positions = [help_text.index("\n" + heading) for heading in headings]
        self.assertEqual(positions, sorted(positions))
        common = help_text[positions[0]:positions[1]]
        for flag in ("\n  -o", "--output", "\n  -f", "--format", "--no-ocr", "--force-ocr", "--ocr-lang", "\n  -q", "--quiet"):
            self.assertIn(flag, common)

    def test_quick_examples_and_csv_names(self):
        parser = _parser()
        self.assertLessEqual(len(parser.format_usage().splitlines()), 3)
        help_text = " ".join(parser.format_help().split())
        self.assertIn("heocr page.pdf -o page.txt", help_text)
        self.assertIn("NAME.csv for one table", help_text)
        self.assertIn("NAME-1.csv, NAME-2.csv", help_text)

    def test_ocr_switches_remain_mutually_exclusive(self):
        parser = _parser()
        for name in ("ink-gap-split", "numeric-alternatives", "print-dot-leaders", "wrapped-rule-tables", "official-order"):
            with self.subTest(name=name), contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as error:
                parser.parse_args(["--ocr-" + name, "--no-ocr-" + name])
            self.assertEqual(error.exception.code, 2)


class CliTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.input = Path(self.tmp.name) / "input.bin"
        self.input.write_bytes(b"not a document")

    def test_one_input_needs_an_output_file(self):
        new = self.input.parent / "new"
        for output in (str(self.input.parent), str(new) + "/"):
            with self.subTest(output=output), contextlib.redirect_stderr(io.StringIO()) as err:
                self.assertEqual(main([str(self.input), "-o", output]), 1)
                self.assertIn("-o out/page.txt", err.getvalue())
                self.assertFalse(new.exists())

    def test_unread_hints_only_on_stderr(self):
        doc = heocr.extract(b"not a document")
        for reason, hint in [("pdf_encrypted", "unlocked copy"), ("pdf_unreadable", "viewer"),
                             ("ocr_found_no_text", "--ocr-lang")]:
            doc.unread[0].reason = reason
            for quiet in (False, True):
                with self.subTest(reason=reason, quiet=quiet), mock.patch("heocr.cli.extract", return_value=doc):
                    out, err = io.StringIO(), io.StringIO()
                    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                        self.assertEqual(main([str(self.input), "-f", "json"] + (["-q"] if quiet else [])), 0)
                    self.assertEqual(json.loads(out.getvalue())["unread"][0]["reason"], reason)
                    self.assertNotIn(hint, out.getvalue())
                    if quiet:
                        self.assertEqual(err.getvalue(), "")
                    else:
                        self.assertIn(hint, err.getvalue())

    def test_json_to_file_by_suffix(self) -> None:
        out = Path(self.tmp.name) / "out.json"
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            self.assertEqual(main([str(self.input), "-o", str(out)]), 0)
        payload = json.loads(out.read_text(encoding="utf-8"))
        self.assertEqual(validate(payload), [])
        self.assertNotIn("input.bin", out.read_text(encoding="utf-8"))
        self.assertIn("unread: format_not_supported", err.getvalue())

    def test_unrecognized_input_gives_a_next_step(self) -> None:
        for data, hint in (
            (b"", "empty"),
            (b"\x00\xff", "open the file"),
            (b"some plain text", "plain text"),
        ):
            with self.subTest(data=data):
                self.input.write_bytes(data)
                out, err = io.StringIO(), io.StringIO()
                with contextlib.redirect_stderr(err), contextlib.redirect_stdout(out):
                    self.assertEqual(main([str(self.input), "-f", "json"]), 0)
                payload = json.loads(out.getvalue())
                self.assertEqual(payload["blocks"], [])
                self.assertIn("not_read", payload["flags"])
                item = payload["unread"][0]
                self.assertEqual(item["reason"], "format_not_supported")
                self.assertIn(hint, item["detail"].lower())
                self.assertIn(item["detail"], err.getvalue())
                self.assertNotIn(self.input.name, item["detail"])

    def test_pdf_from_standard_input(self) -> None:
        from unittest import mock

        from tests.synth.pdf import PdfPage, lines_block, make_pdf

        pdf = make_pdf([PdfPage(lines=lines_block(["מסמך לדוגמה"]))])
        with io.TextIOWrapper(io.BytesIO(pdf)) as stdin, mock.patch("sys.stdin", stdin), \
                contextlib.redirect_stdout(io.StringIO()) as out:
            self.assertEqual(main(["-", "--no-ocr"]), 0)
        self.assertEqual(out.getvalue(), "מסמך לדוגמה\n")

    def test_oversized_standard_input_stops_at_the_limit_plus_one(self) -> None:
        from unittest import mock

        with io.TextIOWrapper(io.BytesIO(b"abcdefgh")) as stdin, mock.patch("sys.stdin", stdin), \
                mock.patch("heocr.api.MAX_FILE_BYTES", 4), contextlib.redirect_stderr(io.StringIO()) as err:
            self.assertEqual(main(["-"]), 1)
            self.assertEqual(stdin.buffer.tell(), 5)
        self.assertIn("limit", err.getvalue())

    def test_max_pages(self) -> None:
        from tests.synth.pdf import PdfPage, lines_block, make_pdf

        source = Path(self.tmp.name) / "three.pdf"
        source.write_bytes(make_pdf([PdfPage(lines=lines_block([f"עמוד {n}"])) for n in range(1, 4)]))
        out = Path(self.tmp.name) / "out.json"
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            self.assertEqual(main([str(source), "--no-ocr", "--max-pages", "1", "-o", str(out)]), 0)
        payload = json.loads(out.read_text(encoding="utf-8"))
        self.assertEqual(payload["options"]["max_pages"], 1)
        self.assertIn("page_limit_reached", payload["flags"])
        self.assertIn("unread: page_limit", err.getvalue())

    def test_cli_uses_modern_measured_unless_a_reader_is_selected(self) -> None:
        out = Path(self.tmp.name) / "out.json"
        cases = (
            ([], "heocr_modern_measured"),
            (["--ocr-model", "auto"], "auto"),
            (["--ocr-model", "old-print"], "heocr_phist_measured"),
            (["--ocr-lang", "heb+eng"], None),
        )
        for options, expected in cases:
            with self.subTest(options=options), contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(main([str(self.input), *options, "-o", str(out)]), 0)
                ocr = json.loads(out.read_text(encoding="utf-8"))["options"]["ocr"]
                self.assertEqual(ocr.get("model"), expected)
                if expected is None:
                    self.assertEqual(ocr["lang"], "heb+eng")

    def test_cli_profile_uses_its_required_page_model(self) -> None:
        from unittest import mock

        import heocr.cli

        doc = heocr.cli.extract(self.input, ocr=False)
        with mock.patch.object(heocr.cli, "extract", return_value=doc) as extract:
            self.assertEqual(main([str(self.input), "--profile", "phone-specialist", "-q"]), 0)
        # The command line passes the default; extract gives a profile the model it is built on (test_models).
        self.assertEqual(extract.call_args.kwargs["ocr_model"], DEFAULT_MODEL)

    def test_declared_capture_reaches_extract(self) -> None:
        out = Path(self.tmp.name) / "out.json"
        with contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(main([str(self.input), "--ocr-capture-type", "issuer-render", "-o", str(out)]), 0)
        ocr = json.loads(out.read_text(encoding="utf-8"))["options"]["ocr"]
        self.assertEqual((ocr["capture_type"], ocr["model"]), ("issuer-render", "heb_rivok"))

    def test_opt_in_router_reaches_extract(self) -> None:
        out = Path(self.tmp.name) / "out.json"
        with contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(main([str(self.input), "--ocr-router", "v2", "-o", str(out)]), 0)
        ocr = json.loads(out.read_text(encoding="utf-8"))["options"]["ocr"]
        self.assertEqual(ocr["router"], {"version": "v2", "reason": "no_capture_evidence"})
        self.assertEqual(ocr["model"], "heocr_modern_v1")

    def test_photo_preprocessing_cli_forwards_the_mode(self) -> None:
        from unittest import mock

        import heocr.cli

        doc = heocr.cli.extract(self.input, ocr=False)
        for mode in ("gray-otsu", "gray-otsu-dpi-retry"):
            with self.subTest(mode=mode), mock.patch.object(heocr.cli, "extract", return_value=doc) as extract:
                with contextlib.redirect_stderr(io.StringIO()):
                    self.assertEqual(main([str(self.input), "--photo-preprocess", mode]), 0)
                self.assertEqual(extract.call_args.kwargs["photo_preprocess"], mode)

    def test_line_batch_cli_forwards_the_switch(self) -> None:
        from unittest import mock

        import heocr.cli

        doc = heocr.cli.extract(self.input, ocr=False)
        with mock.patch.object(heocr.cli, "extract", return_value=doc) as extract, contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(main([str(self.input), "--ocr-line-v6", "v6.traineddata", "--ocr-line-batch"]), 0)
        self.assertTrue(extract.call_args.kwargs["ocr_line_batch"])
        self.assertEqual(extract.call_args.kwargs["ocr_line_v6"], "v6.traineddata")

    def test_number_batch_cli_forwards_the_switch(self) -> None:
        from unittest import mock

        import heocr.cli

        doc = heocr.cli.extract(self.input, ocr=False)
        with mock.patch.object(heocr.cli, "extract", return_value=doc) as extract, contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(main([str(self.input), "--ocr-number-batch"]), 0)
        self.assertTrue(extract.call_args.kwargs["ocr_number_batch"])

    def test_official_order_cli_records_only_an_explicit_choice(self) -> None:
        out = Path(self.tmp.name) / "out.json"
        for args, recorded in (([], None), (["--ocr-official-order"], True), (["--no-ocr-official-order"], False)):
            with self.subTest(args=args), contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(main([str(self.input), *args, "-o", str(out)]), 0)
            ocr = json.loads(out.read_text(encoding="utf-8"))["options"]["ocr"]
            self.assertEqual(ocr.get("official_order"), recorded)

    def test_quiet_text_to_stdout(self) -> None:
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            self.assertEqual(main([str(self.input), "-q"]), 0)
        self.assertEqual(out.getvalue(), "")
        self.assertEqual(err.getvalue(), "")

    def test_a_missing_photo_detector_is_reported_with_the_way_to_get_it(self) -> None:
        from unittest import mock

        import heocr.cli

        doc = heocr.extract(self.input, ocr=False)
        doc.flags.append("photo_detector_unavailable")
        err = io.StringIO()
        with mock.patch.object(heocr.cli, "extract", return_value=doc), contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(err):
            self.assertEqual(main([str(self.input), "-q"]), 0)
        self.assertIn("ppocrv5_mobile_det.onnx", err.getvalue())
        self.assertIn("could not be opened", err.getvalue())
        self.assertIn("heocr --download-model ppocrv5_mobile_det", err.getvalue())
        self.assertNotIn("download-model auto", err.getvalue())

    def test_a_missing_line_reader_of_older_print_is_reported_once_with_the_way_to_get_it(self) -> None:
        from unittest import mock

        import heocr.cli

        doc = heocr.extract(self.input, ocr=False)
        doc.flags.append("print_line_reader_unavailable")
        err = io.StringIO()
        with mock.patch.object(heocr.cli, "extract", return_value=doc), contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(err):
            self.assertEqual(main([str(self.input), "-q"]), 0)
        self.assertEqual(err.getvalue().count("heocr --download-model heocr_lines_print"), 1)
        self.assertIn("17 MB", err.getvalue())

    def test_a_missing_ocr_model_is_reported_even_when_quiet(self) -> None:
        # An install from the repository has no bundled models: stock Tesseract reads instead, and says so.
        from unittest import mock

        import heocr.cli

        doc = heocr.extract(self.input, ocr=False)
        doc.options["ocr"] = {"engine": "tesseract", "lang": "heb", "psm": 3, "model": "heocr_modern_v1"}
        doc.flags.append("bundled_model_unavailable")
        for quiet in ([], ["-q"]):
            with self.subTest(quiet=bool(quiet)):
                err = io.StringIO()
                with mock.patch.object(heocr.cli, "extract", return_value=doc), contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(err):
                    self.assertEqual(main([str(self.input), *quiet]), 0)
                self.assertIn("heocr_modern_v1 is not installed", err.getvalue())
                self.assertIn("falls back to stock Tesseract", err.getvalue())
                self.assertNotIn("scripts/fetch_models.py", err.getvalue())
                self.assertNotIn("PyPI", err.getvalue())

    def _without_tesseract(self, *arguments: str) -> tuple[int, str]:
        err = io.StringIO()
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(err):
            status = main([*arguments, "--tesseract", str(self.input.parent / "no-such-program")])
        return status, err.getvalue()

    def test_a_scan_without_tesseract_is_an_error_that_names_it(self) -> None:
        scan = self.input.parent / "scan.pdf"
        scan.write_bytes(make_pdf([PdfPage(images=[(0, 0, 595, 842)])]))
        for quiet in ([], ["-q"]):
            with self.subTest(quiet=bool(quiet)):
                status, err = self._without_tesseract(str(scan), *quiet)
                self.assertEqual(status, 1)
                self.assertIn("nothing was read, because OCR could not start (tesseract not found)", err)
                self.assertNotIn("the OCR model", err)
        for platform, words in (("darwin", "brew install tesseract tesseract-lang"), ("win32", "UB-Mannheim"),
                                ("linux", "sudo apt install tesseract-ocr tesseract-ocr-heb")):
            with self.subTest(platform=platform):
                doc = heocr.extract(scan, tesseract=str(self.input.parent / "no-such-program"))
                with mock.patch("heocr.cli.sys.platform", platform):
                    self.assertIn(words, _tesseract_warning(doc))
        self.assertEqual(self._without_tesseract(str(scan), "--no-ocr")[0], 0)

    def test_a_document_with_some_text_or_a_blank_page_is_no_error_without_tesseract(self) -> None:
        text = PdfPage(lines=[TextLine("A made up sentence.", 50, 700, rtl=False)])
        scan = PdfPage(images=[(0, 0, 595, 842)])
        for name, pages, warned in (("mixed", [text, scan], 1), ("text", [text], 0), ("blank", [PdfPage()], 0)):
            with self.subTest(name=name):
                path = self.input.parent / f"{name}.pdf"
                path.write_bytes(make_pdf(pages))
                status, err = self._without_tesseract(str(path))
                self.assertEqual(status, 0)
                self.assertEqual(err.count("heocr: warning: Tesseract"), warned)
                self.assertNotIn("nothing was read", err)

    def test_the_tesseract_warning_is_printed_once_for_several_files(self) -> None:
        paths = [self.input.parent / f"scan{i}.pdf" for i in (1, 2)]
        for path in paths:
            path.write_bytes(make_pdf([PdfPage(images=[(0, 0, 595, 842)])]))
        status, err = self._without_tesseract(*map(str, paths), "-o", str(self.input.parent / "out") + "/")
        self.assertEqual(status, 1)
        self.assertEqual((err.count("heocr: warning: Tesseract"), err.count("nothing was read")), (1, 2))

    def test_pointed_hint_is_written_once_to_stderr(self) -> None:
        from unittest import mock

        import heocr.cli

        doc = heocr.cli.extract(self.input, ocr=False)
        hint = "This looks like pointed print. Install it with heocr --download-model pointed."
        doc.options["ocr"] = {"model_route": {"suggestion": {"message": hint}}}
        out, err = io.StringIO(), io.StringIO()
        with (mock.patch.object(heocr.cli, "extract", return_value=doc),
              contextlib.redirect_stdout(out), contextlib.redirect_stderr(err)):
            self.assertEqual(main([str(self.input)]), 0)
        self.assertEqual(err.getvalue().count(hint), 1)
        self.assertNotIn(hint, out.getvalue())

    def test_no_model_warning_when_the_model_is_there(self) -> None:
        err = io.StringIO()
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(err):
            self.assertEqual(main([str(self.input), "--no-ocr"]), 0)
        self.assertNotIn("warning", err.getvalue())

    def test_missing_file(self) -> None:
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            self.assertEqual(main([str(Path(self.tmp.name) / "missing.pdf")]), 1)
        self.assertIn("heocr:", err.getvalue())

    def _pdf(self, name: str, text: str) -> Path:
        from tests.synth.pdf import PdfPage, lines_block, make_pdf

        source = Path(self.tmp.name) / name
        source.parent.mkdir(parents=True, exist_ok=True)
        source.write_bytes(make_pdf([PdfPage(lines=lines_block([text]))]))
        return source

    def test_several_files_write_one_output_each_into_the_folder(self) -> None:
        first = self._pdf("one.pdf", "מסמך ראשון")
        second = self._pdf("two.pdf", "מסמך שני")
        out = Path(self.tmp.name) / "out"
        with contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(main([str(first), str(second), "--no-ocr", "-o", str(out)]), 0)
        self.assertEqual((out / "one.txt").read_text(encoding="utf-8"), "מסמך ראשון\n")
        self.assertEqual((out / "two.txt").read_text(encoding="utf-8"), "מסמך שני\n")

    def test_several_files_in_json_use_the_format_suffix(self) -> None:
        first = self._pdf("one.pdf", "מסמך ראשון")
        second = self._pdf("two.pdf", "מסמך שני")
        out = Path(self.tmp.name) / "out"
        with contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(main([str(first), str(second), "--no-ocr", "-f", "json", "-o", str(out)]), 0)
        self.assertEqual(validate(json.loads((out / "one.json").read_text(encoding="utf-8"))), [])
        self.assertTrue((out / "two.json").exists())

    def test_several_files_without_an_output_folder_is_an_error(self) -> None:
        first = self._pdf("one.pdf", "מסמך ראשון")
        second = self._pdf("two.pdf", "מסמך שני")
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            main([str(first), str(second), "--no-ocr"])

    def test_several_files_with_the_same_stem_is_an_error(self) -> None:
        first = self._pdf("a/same.pdf", "מסמך ראשון")
        second = self._pdf("b/same.pdf", "מסמך שני")
        out = Path(self.tmp.name) / "out"
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            main([str(first), str(second), "--no-ocr", "-o", str(out)])

    def test_one_missing_file_does_not_stop_the_others(self) -> None:
        good = self._pdf("good.pdf", "מסמך טוב")
        missing = Path(self.tmp.name) / "missing.pdf"
        out = Path(self.tmp.name) / "out"
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            self.assertEqual(main([str(missing), str(good), "--no-ocr", "-o", str(out)]), 1)
        self.assertEqual((out / "good.txt").read_text(encoding="utf-8"), "מסמך טוב\n")
        self.assertIn("missing.pdf", err.getvalue())

    def test_an_output_that_is_an_input_is_an_error(self) -> None:
        first = self._pdf("in/one.txt", "מסמך ראשון")  # a PDF, named as the text it would be read into
        second = self._pdf("in/two.txt", "מסמך שני")
        before = first.read_bytes()
        for args in ([str(first), str(second), "--no-ocr", "-o", str(first.parent)], [str(first), "--no-ocr", "-o", str(first)]):
            with self.subTest(args=len(args)), contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                main(args)
        self.assertEqual(first.read_bytes(), before)

    def test_a_conversion_time_limit_must_be_positive(self) -> None:
        for value in ("0", "-1", "nan", "inf"):
            err = io.StringIO()
            with self.subTest(value=value), contextlib.redirect_stderr(err):
                self.assertEqual(main([str(self.input), f"--convert-timeout={value}"]), 1)
                self.assertIn("convert_timeout must be a positive number", err.getvalue())

    def test_outputs_that_differ_only_in_case_are_an_error(self) -> None:
        first = self._pdf("a/Same.pdf", "מסמך ראשון")
        second = self._pdf("b/same.pdf", "מסמך שני")
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            main([str(first), str(second), "--no-ocr", "-o", str(Path(self.tmp.name) / "out")])

    def test_an_output_that_cannot_be_written_is_an_error_for_its_file_only(self) -> None:
        first = self._pdf("one.pdf", "מסמך ראשון")
        second = self._pdf("two.pdf", "מסמך שני")
        out = Path(self.tmp.name) / "out"
        (out / "one.txt").mkdir(parents=True)  # a folder where the first output goes
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            self.assertEqual(main([str(first), str(second), "--no-ocr", "-o", str(out)]), 1)
            self.assertEqual(main([str(first), "--no-ocr", "-o", str(out / "missing" / "one.txt")]), 1)
        self.assertEqual((out / "two.txt").read_text(encoding="utf-8"), "מסמך שני\n")
        self.assertIn(f"heocr: {first}: ", err.getvalue())  # the name as given, on every platform


if __name__ == "__main__":
    unittest.main()


class DefaultsAgreeTest(unittest.TestCase):
    """``heocr.extract()`` and the command line read a document the same way when no option is given.

    The test runs the command line with only a file name and compares each argument it gives ``extract`` with
    that parameter's default in the signature, so a new option, or a default changed on one side, is caught here
    with no change to this test."""

    # Parameters whose default is meant to differ from what the command line passes, with the reason. Empty:
    # there is none today. A new entry needs a reason that is not "it was easier".
    INTENDED_DIFFERENCES: dict[str, str] = {}

    def run_cli(self) -> dict:
        from unittest import mock

        import heocr
        import heocr.cli

        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / "input.bin"
            source.write_bytes(b"not a document")
            doc = heocr.extract(source, ocr=False)
            with mock.patch.object(heocr.cli, "extract", return_value=doc) as extract, \
                    contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(main([str(source)]), 0)
        self.assertEqual(len(extract.call_args.args), 1)
        return extract.call_args.kwargs

    def test_every_default_is_the_command_lines(self) -> None:
        import inspect

        import heocr

        defaults = {name: p.default for name, p in inspect.signature(heocr.extract).parameters.items()
                    if p.kind is p.KEYWORD_ONLY}
        passed = self.run_cli()
        self.assertEqual(sorted(set(passed) - set(defaults)), [], "the command line passes what extract does not take")
        different = {name: (passed[name], defaults[name]) for name in passed
                     if name not in self.INTENDED_DIFFERENCES and passed[name] != defaults[name]}
        self.assertEqual(different, {}, "command line value, extract default")
        for name, reason in self.INTENDED_DIFFERENCES.items():
            self.assertTrue(reason)
            self.assertNotEqual(passed.get(name), defaults[name], f"{name} no longer differs: drop it from the list")

    def test_the_default_model_is_the_modern_documents_domain(self) -> None:
        self.assertEqual(self.run_cli()["ocr_model"], "modern-documents")
        self.assertEqual(DEFAULT_MODEL, "modern-documents")
