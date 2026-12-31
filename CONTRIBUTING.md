# Contributing to heocr

`heocr` is part of [HeOCR](https://github.com/HeOCR), an open Hebrew OCR project. Contributions are welcome: bug reports with a way to reproduce them, documents heocr reads badly (see "Test data" first), and pull requests.

## Your first contribution

1. Pick an issue labelled [good first issue](https://github.com/HeOCR/heocr/issues?q=is%3Aissue+is%3Aopen+label%3A%22good+first+issue%22). Each one says what to change and where. Comment on it to say you're working on it, so two people don't do the same work.
2. Set up the code and run the tests (see "Working on the code" below). You don't need an OCR engine: the suite uses a fake Tesseract.
3. Make the change on a branch, with a test that fails before it and passes after.
4. Open a pull request that links the issue. CI runs the suite, and a maintainer reviews and merges it.

Questions are welcome in the issue itself. To report a bug, describe what you ran, what you expected and what heocr printed. Use an invented document, never a real one (see "Test data").

HeOCR is a community project that makes heavy use of AI coding agents. A person reviews every pull request, and people decide on data, rights, evaluation and releases.

## Licences

- **heocr is Apache-2.0.** By contributing you agree your contribution is licensed the same way.
- **The core installs only permissive dependencies** (see the dependencies in [pyproject.toml](pyproject.toml)).
  - A copyleft or non-commercial dependency never enters the default install or a default route.
  - A tool under such a licence may only be an optional, external program that heocr finds and calls (as with Tesseract and LibreOffice), never bundled.
  - Any new dependency is added to the audit in [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md).
- **Ported code** is credited in NOTICE.

## Test data

- **No document files are committed.**
  - Every test fixture is built in code, from invented text (`tests/synth/`).
  - A test enforces this (`tests/test_repo_rules.py`): no PDF, DOCX, image or other document file may be tracked.
- **Real documents stay out of the repository**, out of issues and out of pull request text.
  - If a real document shows a bug, describe it, or build a synthetic fixture that reproduces it.
  - Never paste its text.
- **Tuning uses development data only.** Any threshold or rule tuned on real documents is tuned on the evaluation corpus's `dev` split or on synthetic sets. The `test` split is held out for the release gate and is never inspected.

## Working on the code

From the root of your clone, use Python 3.11 or newer. On macOS and Linux,
use `python3` in the first command if your shell has no `python` command.

```sh
python -m venv .venv && .venv/bin/pip install -e ".[test]"
.venv/bin/python -m unittest discover -s tests -t .
```

The checkout omits models that ship in the PyPI wheel. You can run the
tests without downloading them. To try OCR on a scan yourself, see the
[install guide](docs/guide.md#install) for the difference between a
checkout and the wheel.

- **Run the suite in a fresh virtual environment** with the declared dependencies only before a pull request; that is how CI runs it.
- **With the `test` extra installed** (`jsonschema`), every record the suite produces is also checked against the record's JSON Schema.
- **The OCR tests use a fake Tesseract** (`tests/synth/fake_tesseract.py`), so the suite needs no OCR engine.
  - A few tests need the real Tesseract. The grainy-paper tests in `tests/test_ocr_tables.py` run whenever Tesseract with `heb` is installed.
  - The others, and the LibreOffice tests, are opt-in (`HEOCR_TEST_TESSERACT=1`, `HEOCR_TEST_SOFFICE=1`).
  - All of them are skipped otherwise, so CI without an OCR engine still passes. Before a release they all run (D5f).
- **A change to what heocr reads** should come with:
  - a test that fails before it;
  - numbers before and after on the synthetic sets, or on `dev` as aggregate counts only.
- **The record** (`heocr_document.v1`) changes only as [docs/contract-v1.md](docs/contract-v1.md) allows: additive fields within v1, anything else is v2. Update the schema, `contract.validate`, [docs/record.md](docs/record.md) and CHANGELOG.md together.
- **Text that could not be read is never dropped silently.** It goes into `unread` or a flag. A new limit or route says what it leaves out.

## Release candidate checks

Releases follow [docs/releasing.md](docs/releasing.md). Run the [local regression harness](docs/release-regress.md) alongside the opt-in suite before each release candidate. Keep its bundle and reports private. Reproduce defects in issues and PRs with invented fixtures.

## Pull requests

- **Branches:** work on a branch, never directly on `main`. `main` is squash-merged.
- **Commit messages** are [conventional](https://www.conventionalcommits.org/): `fix(pdf): …`, `feat(ocr): …`, `docs: …`, `test: …`.
- **Review:** every pull request is reviewed and needs green CI before it is merged. Authors do not merge their own pull requests.
