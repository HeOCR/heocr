# D5 — Release readiness: the first PyPI release, after the D-bench gate

- Status: planned
- Owner: `pipeline[claude/claude-code#shay-macbook-m4]@heocr/opensource`; the lead reviews and merges (heocr-engine decision 0001)
- Serves: heocr-engine decisions 0019 and 0020; proposal `document-pipeline-package.md` §7 (release)
- Builds on: D1–D4
- GitHub: milestone `D5 - Release`, label `roadmap:D5`

## The gate

**The release gate is eval's D-bench report.** It covers heocr at `ed96cc7` or later, against the baselines, on:
- CER/WER in reading order;
- table cells;
- exact numbers;
- silent loss.

**Pre-registration.** Eval pre-registers the release gate (proposal §5.4) before using it: the measures, the baselines and the thresholds are fixed first, and only then is heocr scored. D5f waits on that pre-registered gate and on the report against it.

Nothing is published before the report and before the lead's and Shay's go-ahead. Every other slice below can be done before the gate. None of them is the gate.

## Where D5 starts (2026-11-17, dev split, counts only)

- **Timing** (M4 Max, Tesseract 5.5.3), with the load recorded during the run. Seconds per page, median / p95:
  - text-layer PDF pages: 0.024 / 0.058 without OCR, 0.026 / 0.065 with it;
  - text-layer pages with region OCR: 0.156 / 0.368;
  - whole-page OCR: 0.81 / 0.83.
  - Per document: DOCX 0.02 s without OCR and 0.15 s with it; DOC through LibreOffice 2.8 s.
- **Packaging dry run:**
  - the sdist and the wheel build (the Python code is pure; the release build adds the two bundled model files);
  - a fresh install, from either, pulls only defusedxml, pypdfium2 and Pillow;
  - the CLI reads the synthetic DOCX, PDF, HTML, XLSX, PPTX and PNG fixtures;
  - NOTICE ships in the wheel.
  - There are no pip extras: Tesseract and LibreOffice are separate programs.

## Slices

Each slice is its own PR from main.

| Slice | Content |
|---|---|
| **D5a** | **Packaging in CI.** A job builds the sdist and the wheel, installs the wheel into a fresh venv on Linux, macOS and Windows, runs the CLI on the synthetic fixtures, and runs `twine check`. Metadata: classifiers for Python 3.11–3.13, project URLs, and a version scheme starting at `0.1.0`.<br>**A licence audit**, recorded in the repository: each runtime dependency and every binary it bundles (pypdfium2 ships PDFium; Pillow ships its image libraries), with its licence, so the wheel's licence story is checked rather than assumed. |
| **D5a1** | Run Mac package and test checks independently on hosted Intel Macs. Distribute offline unittest modules within each runner and keep Apple Silicon checks available by manual dispatch. |
| **D5b** | **The contract, frozen.** `heocr_document.v1` becomes a JSON Schema file in the repository. A test checks that every record from the test suite validates against it, as well as against `validate()`. A short rule says what a v1 change may be (adding optional fields only), and when v2 is needed. |
| **D5c** | **Before the release:**<br>• **rotated pages:** the displayed frame (#52);<br>• **a per-document time limit**, as a safety net: an option and a flag, with the rest of the document in `unread`;<br>• **T6's cost:** if it shows in the timing, a cheap check before the full cell OCR. Today it costs 0.16 s per page median on dev. |
| **D5d** | **Hostile input.** One test module gathers the probes from the D4 reviews: deep nesting in HTML and PPTX, huge spans and merges, ZIP and size limits, page limits, a converter that hangs, and text outside the page. Each one must end with a bounded time and a record.<br>**No corpus text in the repository.** A check that no file or test fixture holds text from the private corpus: fixtures stay synthetic, and their text is invented.<br>**The ported-code rule, enforced in CI** (Shay's decision, 2026-11-18): no file names the ported code's sources or the volunteer's project, and the institute's name appears only in NOTICE's general line (`tests/test_repo_rules.py`). |
| **D5e** | **Docs.** The README is done (#50). Still to come: a CHANGELOG from D1 to D4; a short reference for the record (fields, roles, sources, flags, unread reasons) next to the schema; and CONTRIBUTING (licences, synthetic fixtures only, tuning on dev only). |
| **D5f** | **The release**, after eval's pre-registered gate and its report: a tag, GitHub release notes, TestPyPI first, then PyPI.<br>**Before the tag:** the full suite runs on the candidate on a machine with Tesseract (`heb`, `eng`) and LibreOffice installed and every opt-in set (`HEOCR_TEST_TESSERACT=1`, `HEOCR_TEST_SOFFICE=1`). Then the tests CI skips, such as the grainy-paper regression for #95, are run before every release. Run the [local regression harness](../../docs/release-regress.md) on the release candidate with its frozen manifest. **The publishing accounts (TestPyPI, PyPI) and the publish itself are Shay's go-ahead.** The accounts come through the Codex helper. |
| **D5g** | Daily pip upgrade notice for CLI and Python users, with an offline opt-out. |
| **D5h** | **Prepare 0.4.16.** Align the package and import versions and collect the release notes. Keep the scan-table finder on with OCR as merged in #602. Before tagging, check paired outcomes on every reported type for the exact candidate, including table accuracy and Office coverage. Leave the new experimental routes opt-in. |
| **D5i** | **Prepare 0.4.17.** Align the package and import versions and collect the release notes. The table reader (#633) is on by default; handwriting stays on reader v1.2 (#634 reverts #622 after the paired gate). Before tagging, check paired outcomes on every reported type against 0.4.16 for the exact candidate, and score every benchmark set on the site. |
| **D5j** | **Prepare 0.4.18.** Align the package and import versions and collect the release notes. The table reader stays on by default; no photo gate is added. Before tagging, check paired outcomes on every reported type against 0.4.17 for the exact candidate, and score every benchmark set on the site. |
| **D5j** | Build and validate the OCRmyPDF and Docling plugins independently on pull requests. Publish each through its own PyPI trusted publisher on a matching version tag. |

## Local package preparation

Build the wheel and source distribution with `python -m build`. Record SHA-256
hashes for both files in `dist/SHA256SUMS` and retain its digest for review.
Use the same two files for the dry run and the approved upload.

```sh
bash -e -o pipefail scripts/release_upload.sh check dist <manifest-sha256>
```

This checks each local artifact against the reviewed manifest and runs
`twine check --strict`. After the publication gate and approval, use the
`publish` subcommand with the same directory and manifest digest. It checks
the two artifacts again before invoking Twine against production PyPI.

## Exit criteria

- Eval's D-bench report passes the gate the lead sets with eval.
- The wheel installs and runs the CLI smoke test on Linux, macOS and Windows in CI.
- The schema file, the CHANGELOG and the record reference are in.
- No known way, among the D4 probes, to make heocr hang, crash or lose text silently.

## Not in D5

- **D2g (the VLM route)** waits for eval's registration of the bake-off.
- **EPUB, email and archives** are identified but not read. Each would need its own plan.
