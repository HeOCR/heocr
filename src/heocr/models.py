"""HeOCR's OCR models: a pinned registry, an explicit download, and resolution.

Each model is an openly released file pinned by SHA-256.
The registry includes HeOCR's releases and optional upstream components.

- **Release installs work offline.** A source install missing the small numeric table classifier can
  fetch that file on its first supported grid. Modern tables and pointed print can fetch specialist readers on first use.
  Offline mode and time limits suppress these fetches. Other models are files
  supplied by path or downloaded explicitly with ``heocr --download-model NAME``
  (``download()``). The download is checked against the pinned sha256 and size before it is
  kept.
- **Bundled files.** These ship inside the wheel (``heocr/models_data/``) and need no download:
  the four Tesseract recognizers of the routes (``heocr_modern_measured``, the default; ``heocr_phist_measured``,
  old print; ``heocr_literature``; ``heocr_pointed``), the photo detector ``ppocrv5_mobile_det``, the
  network that flattens photographed sheets ``uvdoc_flat_int8``, the line readers of scans, print and handwriting,
  and the numeric lattice for dense tables.
  They are the ones flagged ``bundled``; every other model is a download. The release build fetches
  them by their pins (``scripts/fetch_models.py``); they are never committed, so a source
  install (for example from GitHub) has none of them and falls back as documented.
  ``ocr_model="heb"`` (or ``"stock"``) reads with stock Tesseract ``heb``.
"""

from __future__ import annotations

import hashlib
import os
import re
import sys
import tempfile
import urllib.error
import urllib.request
import warnings
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class ReleasedModel:
    name: str  # the Tesseract language name: the file name without .traineddata
    sha256: str
    size: int
    url: str  # the published weight file
    doi: str | None  # the release DOI, when one exists
    licence: str
    domain: str = "unassigned"  # the print it is meant for (heocr.ocr.routes); set from evaluation's default-model study
    bundled: bool = False  # shipped inside the release wheel (heocr/models_data/), so it needs no download; only true for what the wheel holds
    hf_revision: str | None = None  # immutable Hugging Face release revision, when pinned
    suffix: str = ".traineddata"  # of the file in the cache

    @property
    def public_id(self) -> str:
        return public_model_id(self.name)


NUMERIC_LATTICE_SHA256 = "2c3f55c0131a3337ad1da993ebc96e6e5e884c36b4f7fc1599f6a871669d836b"
TABLE_MODELS_REVISION = "069f766fab0d69ae2c92e4ecac8c37d57f938918"
NUMERIC_LATTICE = ReleasedModel(
    name="numeric_lattice",
    sha256=NUMERIC_LATTICE_SHA256,
    size=6252,
    url=f"https://huggingface.co/HeOCR/heocr-table-models/resolve/{TABLE_MODELS_REVISION}/numeric_lattice.json",
    doi=None, licence="Apache-2.0", bundled=True, hf_revision=TABLE_MODELS_REVISION, suffix=".json",
)


# Public names are versioned independently from the engine and bundle filenames.
MODEL_IDENTITIES = {
    "heocr_modern_measured": ("heocr-tess-modern", "v1.0", "heocr-modern-measured"),
    "heocr_phist_measured": ("heocr-tess-oldprint", "v1.2", "heocr-p-hist-measured"),
    "heocr_literature": ("heocr-tess-literature", "v1.1", "heocr-literature-measured"),
    "heocr_pointed": ("heocr-tess-pointed", "v1.0", "heocr-pointed-measured"),
    "heocr_lines_table": ("heocr-reader-table", "v1.2", "heocr-lines-table"),
    "heocr_lines_modern": ("heocr-reader-modern", "v1.1", "heocr-lines-modern"),
    "heocr_lines_print": ("heocr-reader-print", "v1.1", "heocr-lines-print"),
    "heocr_lines_n2": ("heocr-reader-literature", "v1.0", "heocr-lines-n2"),
    "uvdoc_flat_int8": ("heocr-flatten-uvdoc", "v1.0", "heocr-uvdoc-int8"),
    "order.onnx": ("heocr-order", "v1.0", "order.onnx"),
    "orient-v1.onnx": ("heocr-orient", "v1.0", "orient-v1.onnx"),
    "scan_tables.onnx": ("heocr-scan-table-detector", "v1.3", "scan_tables.onnx"),
    "heocr_lines_handwriting": ("heocr-reader-handwriting", "v1.7", "heocr_lines_handwriting"),
    "heocr_lines_handwriting_v1_2": ("heocr-reader-handwriting", "v1.2", "heocr_lines_handwriting_v1_2"),
    "heocr_lines_fullypointed": ("heocr-reader-fullypointed", "v1.0", "heocr-lines-fullypointed"),
    "heocr_lines_pointed": ("heocr-reader-pointed", "v2.0", "heocr-lines-pointed"),
    "heocr_seg_handwriting": ("heocr-seg-handwriting", "v1", "heocr_seg_handwriting"),
    "heocr_seg_handwriting_onnx": ("heocr-seg-handwriting-onnx", "v1", "heocr_seg_handwriting_onnx"),
}
_MODEL_NAMES = {
    alias: name
    for name, (slug, version, former_slug) in MODEL_IDENTITIES.items()
    for alias in (slug, f"{slug}-{version}", former_slug)
}


def internal_model_name(name: str) -> str:
    return _MODEL_NAMES.get(name, name)


def public_model_id(name: str) -> str:
    """Versioned product name, for help, downloads and records."""
    identity = MODEL_IDENTITIES.get(internal_model_name(name))
    return f"{identity[0]}-{identity[1]}" if identity else name


def deprecated_model_alias(name: str) -> str | None:
    """The user-facing notice for old names during the 0.4.6 and 0.4.7 transition."""
    identity = MODEL_IDENTITIES.get(internal_model_name(name))
    if identity and name in (internal_model_name(name), identity[2]):
        return f"model name {name!r} is deprecated; use {public_model_id(name)!r}"
    return None


def warn_model_alias(name: str) -> None:
    if notice := deprecated_model_alias(name):
        warnings.warn(notice, DeprecationWarning, stacklevel=3)


def component_aliases(components: dict[str, str]) -> dict[str, str]:
    """Add public identities beside any recorded legacy component name."""
    out = components.copy()
    for key, value in components.items():
        family, _, name = key.partition(":")
        if family == "tesseract":
            name, separator, detail = name.partition(".")
            ending = separator + detail
        else:
            ending = ""
        if name in MODEL_IDENTITIES:
            public_id = public_model_id(name)
            out[f"{family}:{public_id}{ending}"] = value
    return out


def _measured(name: str, domain: str, repo: str, revision: str, filename: str, sha256: str, doi: str | None,
              bundled: bool = False) -> ReleasedModel:
    return ReleasedModel(name=name, sha256=sha256, size=5_678_607,
                         url=f"https://huggingface.co/HeOCR/{repo}/resolve/{revision}/{filename}.traineddata",
                         doi=f"10.5281/zenodo.{doi}" if doi else None, licence="Apache-2.0", domain=domain, hf_revision=revision,
                         bundled=bundled)


# The text detector of the photo reader (heocr.ocr.pieces): PaddlePaddle's own ONNX release of PP-OCRv5 mobile detection.
# Bundled in the release wheel, like the default recognizer.
PHOTO_DETECTOR = ReleasedModel(
    name="ppocrv5_mobile_det", sha256="a431985659dc921974177a95adcfbb90fd9e51989a5e04d70d0b75f597b6e61d", size=4_826_518,
    url="https://huggingface.co/PaddlePaddle/PP-OCRv5_mobile_det_onnx/resolve/e6f4fa85f00e168c862bc462aebca69eef9b3d3d/inference.onnx",
    doi=None, licence="Apache-2.0", bundled=True, hf_revision="e6f4fa85f00e168c862bc462aebca69eef9b3d3d", suffix=".onnx")

# The network that tells how a photographed sheet lies (heocr.ocr.flatsheet): UVDoc, with its weights packed as int8.
# Bundled in the release wheel, like the detector.
SHEET_FLATTENER = ReleasedModel(
    name="uvdoc_flat_int8", sha256="a09e0eb4b4f1c046408b9c92c059c9c56cf6f15ab1ea454593b42ad86f558803", size=7_966_657,
    url="https://huggingface.co/HeOCR/heocr-flatten-uvdoc/resolve/0ba4107b4c4fbd58336e398a102c027c9e6276af/heocr-flatten-uvdoc-v1.0.onnx",
    doi=None, licence="MIT", bundled=True, hf_revision="0ba4107b4c4fbd58336e398a102c027c9e6276af", suffix=".onnx")

# The line reader of scans of modern documents (heocr.ocr.crnn): HeOCR's own. Tesseract finds the lines, this model reads them.
# Bundled in the release wheel, like the default recognizer. v1.1 is trained without any image of Rivok Labs' benchmark; v1.0 had seen some.
LINE_READER_REVISION = "7ca65fcb8852730958cdcaa22084f0a135b40292"
LINE_READER = ReleasedModel(
    name="heocr_lines_modern", sha256="e046c16fda0c3e34742eb8c97c26761621a1771e260a321ff3771068a0fe0a87", size=16_933_302,
    url=f"https://huggingface.co/HeOCR/heocr-reader-modern/resolve/{LINE_READER_REVISION}/heocr-reader-modern-v1.1.onnx",
    doi=None, licence="Apache-2.0", bundled=True, hf_revision=LINE_READER_REVISION, suffix=".onnx")

# Cell-only companion for modern tables. The page reader remains the bundled scan model.
# v1.2 is on Hugging Face at tag v1.2; this is its commit.
TABLE_READER_REVISION = "823f29079553903ebbebc3d8dff60ea280f7d646"
TABLE_LINE_READER = ReleasedModel(
    name="heocr_lines_table", sha256="86a1fa32c2577c47ef88a48432130165a488af6215089cd29b9843c80f5c1622", size=16_933_302,
    url=f"https://huggingface.co/HeOCR/heocr-reader-table/resolve/{TABLE_READER_REVISION}/heocr-reader-table-v1.2.onnx",
    doi=None, licence="Apache-2.0", hf_revision=TABLE_READER_REVISION, suffix=".onnx")

# The line reader of old, pointed and literary print, used when one of their Tesseract models is asked for. Bundled in the
# release wheel since 0.4.10 as v1.1, an int8 copy of v1.0 (30.6 MB, weights in 16 bits) that reads the same.
PRINT_LINE_READER = ReleasedModel(
    name="heocr_lines_print", sha256="5575f751902fc9095c83d5ea8aaff2692ae770585e180a789f901690e8b9796d", size=16_630_109,
    url="https://huggingface.co/HeOCR/heocr-reader-print/resolve/b273382ed4cdfe4c8939ed9f3192dbf9f1c366af/heocr-reader-print-v1.1.onnx",
    doi=None, licence="Apache-2.0", bundled=True, hf_revision="b273382ed4cdfe4c8939ed9f3192dbf9f1c366af", suffix=".onnx")

# The line reader of pointed print (heocr.ocr.crnn), with the print convention (modern, biblical, liturgical) as a second
# input. v2.0 replaces v1.0 and v1.1, which never stand in for it. A download; without it pointed print is read by the
# print reader.
POINTED_LINE_READER = ReleasedModel(
    name="heocr_lines_pointed", sha256="03d83ac70f09017ae4d05502a6a24add2699e4ef7ee5d394edae01dd8113bfc1", size=18_319_243,
    url="https://huggingface.co/HeOCR/heocr-reader-pointed/resolve/b99dfddcf22816d9bbdd36ebac5519787ac2864e/heocr-reader-pointed-v2.0.onnx",
    doi=None, licence="Apache-2.0", bundled=False, hf_revision="b99dfddcf22816d9bbdd36ebac5519787ac2864e", suffix=".onnx")

# Optional alternative after the normal pointed route has been selected. Never used for detection.
FULLYPOINTED_LINE_READER = ReleasedModel(
    name="heocr_lines_fullypointed", sha256="e9adb8295069d0f5f93480f4f0d2d1a79807d38c4f30f7da1e31009e6a7f86ed", size=18_319_372,
    url="https://huggingface.co/HeOCR/heocr-reader-fullypointed/resolve/4b41f016262ceb40f6be1d66c12cf484ae81dcc4/heocr-reader-fullypointed-v1.0.onnx",
    doi=None, licence="Apache-2.0", bundled=False, hf_revision="4b41f016262ceb40f6be1d66c12cf484ae81dcc4", suffix=".onnx")

# The reader of handwritten lines (heocr.ocr.handwriting_lines): HeOCR's own. A one-line image that the print readers
# read badly is read by it as well, and the reading that looks like Hebrew is kept. Bundled in the release wheel.
HANDWRITING_READER = ReleasedModel(
    name="heocr_lines_handwriting", sha256="09c6fd28fe67339a16889e3e018d9f1aa999d49b8cd85cf516ffe37c8e2d1107", size=47_218_690,
    url="https://huggingface.co/HeOCR/heocr-reader-handwriting/resolve/0000000000000000000000000000000000000000/heocr-reader-handwriting-v1.7.onnx",
    doi=None, licence="Apache-2.0", bundled=True, hf_revision="0000000000000000000000000000000000000000", suffix=".onnx")

# The handwriting reader before it (v1.2), a second opinion only: when v1.7 takes a one-line image from print, heocr asks
# whether v1.2 would have taken it too, and warns when it would not (heocr.ocr.handwriting_lines). Not in the wheel, which is
# at its size limit: downloaded the first time a line is taken to handwriting, like the cell reader of tables.
HANDWRITING_CHECK_READER = ReleasedModel(
    name="heocr_lines_handwriting_v1_2", sha256="8edc4ffefb1d0a606717391d635300b27796fd5fdb9bd8c48f81bf3c4606b120", size=47_218_690,
    url="https://huggingface.co/HeOCR/heocr-reader-handwriting/resolve/72cf80e96d29636979009efa5e55132e67104677/heocr-reader-handwriting-v1.2.onnx",
    doi=None, licence="Apache-2.0", hf_revision="72cf80e96d29636979009efa5e55132e67104677", suffix=".onnx")

# The line segmenter of handwritten manuscript pages (heocr.handwriting_page, Kraken weights): HeOCR's own, trained from
# scratch on commercially licensed data. 5 MB, kept out of the wheel (which is at its size limit) and fetched the first
# time a page passes the handwriting gate; `heocr --download-model heocr-seg-handwriting-v1` fetches it ahead.
HANDWRITING_SEGMENTER = ReleasedModel(
    name="heocr_seg_handwriting", sha256="0399637eaba99fa1b611bcfae7e2f86b2af2181c81ab2cca32e6fa8895603efa", size=5_054_440,
    url="https://huggingface.co/HeOCR/heocr-seg-handwriting/resolve/24e3d4eef021957f0204bfc8ebe37b02b6942721/heocr-seg-handwriting-v1.safetensors",
    doi=None, licence="Apache-2.0", hf_revision="24e3d4eef021957f0204bfc8ebe37b02b6942721", suffix=".safetensors")

# The same segmenter as an ONNX file, for installs without PyTorch and Kraken (heocr.handwriting_seg_onnx). 5 MB, fetched
# the first time a page needs it; `heocr --download-model heocr-seg-handwriting-onnx-v1` fetches it ahead.
HANDWRITING_SEGMENTER_ONNX = ReleasedModel(
    name="heocr_seg_handwriting_onnx", sha256="da590ab68fa879aef0c360c2f1427fe94dd7d10379d99123b235c0da037ce1bd", size=5078708,
    url="https://huggingface.co/HeOCR/heocr-seg-handwriting/resolve/99ad4f5ccaf96cb28d7ade2f7b77a6d3d7cb6ca4/heocr-seg-handwriting-v1.onnx",
    doi=None, licence="Apache-2.0", hf_revision="99ad4f5ccaf96cb28d7ade2f7b77a6d3d7cb6ca4", suffix=".onnx")

# NC3 is a fine-tune of Mishkefet-v1 by Itay Inbar (CC BY-NC-SA 4.0). These five files stay out of the wheel
# and "auto". Download with `heocr --download-model heocr-reader-handwriting-nc` and select with --hw-nc.
HANDWRITING_NC = "heocr-reader-handwriting-nc"
HANDWRITING_NC_VERSION = "v1.2"
HANDWRITING_NC_LICENCE = "CC-BY-NC-SA-4.0"
_NC_REVISION = "ca2cfccdf67b68843cf34153d336eacd4ec89592"


def _nc_file(role: str, sha256: str, size: int) -> ReleasedModel:
    stem, suffix = role.rsplit(".", 1)
    return ReleasedModel(
        name=f"{HANDWRITING_NC}-{HANDWRITING_NC_VERSION}-{stem}", sha256=sha256, size=size,
        url=f"https://huggingface.co/HeOCR/{HANDWRITING_NC}/resolve/{_NC_REVISION}/{role}",
        doi=None, licence=HANDWRITING_NC_LICENCE, hf_revision=_NC_REVISION, suffix=f".{suffix}")


# role (the file's name in the bundle) -> its released file
HANDWRITING_NC_FILES: dict[str, ReleasedModel] = {
    "backbone.fp16.onnx": _nc_file("backbone.fp16.onnx", "3da820c473c55b18f4a8d24ccf2cd7f3fcece4881c37d3b09234585429505bde", 63_009_183),
    "head.bin": _nc_file("head.bin", "820f17fed6727e1244fc4f832fb5403b10bc89588410adb24db76e22de07fc5e", 406_308),
    "charlm.bin": _nc_file("charlm.bin", "085190280be0bd967cb0013ef29a6e2d3451d425a8a0f3d30344d8092e0763f4", 8_367_336),
    "words.bin": _nc_file("words.bin", "25de5455bc73a79d7cc63c205e0bc137ceab0f9c2dfe1496e93aef8abc7ebe61", 2_654_282),
    "charset.json": _nc_file("charset.json", "e366e47b758c0174cf281a502d4e7e8ec2953795e7b29506bff0292a44bfa9a1", 1_096),
}

MODELS: dict[str, ReleasedModel] = {
    model.name: model
    for model in (
        _measured("heocr_modern_measured", "modern-documents", "heocr-tess-modern",
                  "e1467be8efaba0b2878a31d878eb2085eb70548c", "heocr-tess-modern-v1.0",
                  "17b957f3998d334efda3208bdd49e334e7c4d4da760291e73fec7b013d5ca680", "24615080", bundled=True),
        _measured("heocr_phist_measured", "old-print", "heocr-tess-oldprint",
                  "57d1addb7dd5bfc4c1ef94c0862f4a75990a75ba", "heocr-tess-oldprint-v1.2",
                  "a60a51ca5764d02b632d43dde2dd04dd307d4e055f44eab098a5daca2c927ebf", None, bundled=True),
        _measured("heocr_literature", "modern-literature", "heocr-tess-literature",
                  "ccac07846d66dcf6d408df3633a561916ea0b6b8", "heocr-tess-literature-v1.1",
                  "bd371300fb4b33c13a5c9cf17f40da9e36e1cc05e2430ced3ddb92ac7fc95083", None, bundled=True),
        _measured("heocr_pointed", "pointed", "heocr-tess-pointed",
                  "729d1dd7202b29dae8985bcaa229788aa13c0256", "heocr-tess-pointed-v1.0",
                  "55440680250a183c875211ae18d5b502cccfe761ef3fbd9121a1fda236418bdb", "24620184", bundled=True),
        ReleasedModel(
            name="heocr_r8b",
            sha256="8cb22dbeb195c3c0ffbe9c66cf956d8c2052d3b1c4a872234a85c975c4526117",
            size=3_633_477,
            url="https://huggingface.co/HeOCR/heocr-tess-oldprint-r8b/resolve/main/heocr_r8b.traineddata",
            doi="10.5281/zenodo.24372346",
            licence="Apache-2.0",
        ),
        ReleasedModel(
            # Office-print A/B v2 arm A (snapshot 0160m_222700): evaluation's default-model study (2026-11-19).
            name="heocr_modern_v1",
            sha256="6275943bf68f3d44ecc32f8d4c4195c890c96602111542ebe1f0ae0d8a6a5201",
            size=3_704_077,
            url="https://huggingface.co/HeOCR/heocr-tess-phone/resolve/main/heocr_modern_v1.traineddata",
            doi="10.5281/zenodo.24395097",
            licence="Apache-2.0",
            domain="modern",
        ),
        ReleasedModel(
            # The P-hist v1 pick (r7 arm, heb_final), continued from R7: old and rabbinic print.
            name="heocr_oldprint_v1",
            sha256="f8090760b5b02d09cf4ddb435e7a5e34089f6f17cde9cfb6c67fd06c6f17ec02",
            size=3_628_595,
            url="https://huggingface.co/HeOCR/heocr-tess-oldprint-r7/resolve/main/heocr_oldprint_v1.traineddata",
            doi="10.5281/zenodo.24395013",
            licence="Apache-2.0",
            domain="old",
        ),
        ReleasedModel(
            name="heocr_r7",
            sha256="95faab81fba6fe57f854f973c1ccad2b0d1059fb951f34b17277385ceea8b303",
            size=3_628_595,
            url="https://huggingface.co/HeOCR/heocr-r7-tesseract-heb/resolve/main/heocr_r7.traineddata",
            doi="10.5281/zenodo.24372343",
            licence="Apache-2.0",
        ),
        ReleasedModel(
            name="heb_rivok",
            sha256="09ef1830f3393c590791abf9c18deca14450c8e5d3b556249d63b0183cf7a426",
            size=5_678_607,
            url=("https://huggingface.co/Rivok/tesseract-heb-rivok/resolve/"
                 "9253cacf097ab396a2fc36d633737c43af5c28a3/tessdata/heb_rivok.traineddata"),
            doi=None,
            licence="Apache-2.0",
        ),
        ReleasedModel(
            name="heb_rivok_lite",
            sha256="59da073ad0bca9449fa5a965996e49d0e2bee3c17e8b0b4e2769d67a7ce34c40",
            size=3_486_882,
            url=("https://huggingface.co/Rivok/tesseract-heb-rivok/resolve/"
                 "9253cacf097ab396a2fc36d633737c43af5c28a3/tessdata/heb_rivok_lite.traineddata"),
            doi=None,
            licence="Apache-2.0",
        ),
    )
}


# The line reader that goes with each Tesseract model, and the confidence under which Tesseract's line stays (None: the reader's own).
LINE_READERS: dict[str, tuple[ReleasedModel, float | None]] = {
    "heocr_modern_measured": (LINE_READER, None),
    "heocr_phist_measured": (PRINT_LINE_READER, None),
    "heocr_literature": (PRINT_LINE_READER, None),
    "heocr_pointed": (POINTED_LINE_READER, 0.80),  # the print reader's limit comes from unpointed lines; on pointed ones Tesseract is far behind
}
_MAX_BYTES = 200_000_000


def other_files() -> dict[str, ReleasedModel]:
    """The files that are no Tesseract models but are downloaded and bundled like them, by name."""
    return {model.name: model for model in (PHOTO_DETECTOR, SHEET_FLATTENER, LINE_READER, PRINT_LINE_READER, POINTED_LINE_READER,
                                                 FULLYPOINTED_LINE_READER, HANDWRITING_READER, NUMERIC_LATTICE, TABLE_LINE_READER,
                                                 HANDWRITING_SEGMENTER, HANDWRITING_SEGMENTER_ONNX, HANDWRITING_CHECK_READER)}


# Readers that are downloads of their own, by the document flag that says one was needed but unavailable.
_READERS_BY_FLAG = {
    "table_line_reader_unavailable": (TABLE_LINE_READER, TABLE_LINE_READER.public_id),
    "handwriting_check_unavailable": (HANDWRITING_CHECK_READER, HANDWRITING_CHECK_READER.public_id),
    "fullypointed_line_reader_unavailable": (FULLYPOINTED_LINE_READER, "fullypointed"),
    "pointed_line_reader_unavailable": (POINTED_LINE_READER, "pointed"),
    "pointed_line_reader_outdated": (POINTED_LINE_READER, "pointed"),
}


def missing_readers(flags) -> list[dict[str, str]]:
    """List unavailable readers and their model download commands from the document flags."""
    found = {reader.public_id: f"heocr --download-model {name}" for flag, (reader, name) in _READERS_BY_FLAG.items() if flag in flags}
    return [{"name": name, "install": command} for name, command in found.items()]


def files_for(name: str) -> tuple[str, ...]:
    """The files to download for a model or a kind of print (``old-print``, ``modern-literature``, ``pointed``): the Tesseract model, and
    the line reader that goes with it unless the wheel has it. In Python: ``for name in files_for("old-print"): download(name)``."""
    from heocr.ocr.phone_profile import PHONE_PROFILES
    from heocr.ocr.routes import DEFAULT_DOMAIN, candidates

    if name == "fullypointed":
        # Page probes still use the ordinary reader, even for this option.
        return (*files_for("pointed"), FULLYPOINTED_LINE_READER.name)
    if name in (HANDWRITING_NC, f"{HANDWRITING_NC}-{HANDWRITING_NC_VERSION}"):
        return tuple(model.name for model in HANDWRITING_NC_FILES.values())
    model = candidates().get(DEFAULT_DOMAIN if name in PHONE_PROFILES else name) or internal_model_name(name)
    reader = LINE_READERS.get(model)
    return (model,) if reader is None or reader[0].bundled else (model, reader[0].name)


class ModelError(RuntimeError):
    """A model cannot be used: not found, not downloaded, or not the pinned file."""


def user_cache_dir() -> Path:
    """heocr's folder in the user's cache: ``%LOCALAPPDATA%/heocr`` on Windows, else ``$XDG_CACHE_HOME/heocr`` or ``~/.cache/heocr``."""
    if sys.platform == "win32":
        return Path(os.environ.get("LOCALAPPDATA", Path.home())) / "heocr"
    return Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "heocr"


def cache_dir() -> Path:
    """Where downloaded models are kept: ``$HEOCR_MODELS``, else ``models`` in the user's cache folder."""
    configured = os.environ.get("HEOCR_MODELS")
    if configured:
        return Path(configured)
    return user_cache_dir() / "models"


def older_pointed_reader_here() -> bool:
    """Whether an earlier release's pointed line reader is in the download cache. It is never used: it tells that this user
    chose to install the pointed reader, so its successor is fetched when a page needs it."""
    current = f"{POINTED_LINE_READER.public_id}{POINTED_LINE_READER.suffix}"
    family = POINTED_LINE_READER.public_id.rpartition("-v")[0]
    try:
        return any(path.name != current and path.is_file()
                   for pattern in (f"{family}-v*{POINTED_LINE_READER.suffix}", f"{POINTED_LINE_READER.name}{POINTED_LINE_READER.suffix}")
                   for path in cache_dir().glob(pattern))
    except OSError:
        return False


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def pin_sha256(value: object) -> str | None:
    """A caller's SHA-256 pin as 64 lowercase hex digits, written with or without the ``sha256:`` prefix that
    records put before a model's hash. None when ``value`` is neither."""
    if not isinstance(value, str):
        return None
    digits = value.removeprefix("sha256:")
    return digits.lower() if re.fullmatch(r"[0-9a-fA-F]{64}", digits) else None


def bundled_dir() -> Path:
    """Where models shipped inside the package live (``heocr/models_data/``); it may be empty."""
    from importlib.resources import files

    return Path(str(files("heocr") / "models_data"))


def _installed_handwriting_weights():
    """Find release wheels shadowed by a source checkout, without importing their code."""
    from importlib.metadata import distributions

    filename = f"heocr/models_data/{HANDWRITING_READER.name}{HANDWRITING_READER.suffix}"
    for dist in distributions(name="heocr"):
        # An editable install can coexist with a wheel. Only use an actual
        # installed weight, never follow a reference to a download or run a loader.
        path = dist.locate_file(filename)
        if isinstance(path, Path) and path.is_file():
            yield path


def locate(model: ReleasedModel) -> Path:
    """The file of a released model that is here: its name in the download cache (``cache_dir``), then, for a
    bundled model, in the package (``bundled_dir``). The first one whose sha256 is the pin wins, so a wrong
    file in the cache (a partial or older download) does not hide a good packaged copy. ModelError when
    no pinned copy is available. A source checkout can also use the exact handwriting reader
    from an installed release wheel shadowed by PYTHONPATH."""
    name = f"{model.name}{model.suffix}"
    canonical = f"{model.public_id}{model.suffix}"
    cache = cache_dir()
    places = [cache / filename for filename in dict.fromkeys((canonical, name))]
    if model.bundled:
        places.extend(bundled_dir() / filename for filename in dict.fromkeys((canonical, name)))
    present = [place for place in places if place.is_file()]
    if not present and model is HANDWRITING_READER:
        present = list(_installed_handwriting_weights())
    if not present:
        raise ModelError(f"model {model.public_id} is not downloaded; run: heocr --download-model {model.public_id}")
    for place in present:
        if sha256_of(place) == model.sha256:
            return place
    raise ModelError(f"{name} is not the released file (sha256 differs from {model.sha256[:12]}…)")


def resolve(spec: str) -> tuple[Path, str, ReleasedModel | None]:
    """(file, language name, released model or None) for a model name or a ``.traineddata`` path.

    A name resolves through ``locate``: the download cache first, then the copy bundled in the package,
    if the model is one of the bundled ones. A released model's file must match its pinned sha256,
    wherever it came from; an explicit path is checked the same way and never replaced by another copy.
    """
    path = Path(spec)
    if path.suffix == ".traineddata" or path.is_file():
        if not path.is_file():
            raise ModelError(f"no model file {path.name}")
        name = path.name[: -len(".traineddata")] if path.name.endswith(".traineddata") else path.stem
    elif (name := internal_model_name(spec)) in MODELS:
        return locate(MODELS[name]), name, MODELS[name]
    else:
        raise ModelError(f"unknown model {spec!r}; known: {', '.join(sorted(map(public_model_id, MODELS)))}, or a path to a .traineddata file")
    name = internal_model_name(name)
    if not name.replace("_", "").replace("-", "").isalnum():
        raise ModelError(f"model name {name!r} must use letters, digits, underscores or hyphens")
    released = MODELS.get(name)
    if released is not None and sha256_of(path) != released.sha256:
        raise ModelError(f"{name}.traineddata is not the released file (sha256 differs from {released.sha256[:12]}…)")
    return path, name, released


def download(name: str, *, timeout: float = 120.0) -> Path:
    """Download a released model on purpose, check it against its pin, and keep it in the cache."""
    key = internal_model_name(name)
    model = other_files().get(key) or MODELS.get(key) or {m.name: m for m in HANDWRITING_NC_FILES.values()}.get(key)
    if model is None:
        raise ModelError(f"unknown model {name!r}; known: {', '.join(sorted(map(public_model_id, [*MODELS, *other_files()])))}")
    cache = cache_dir()
    target = cache / f"{model.public_id}{model.suffix}"
    # An older cache entry remains usable without a second copy of the same bytes.
    for cached in (target, cache / f"{model.name}{model.suffix}"):
        if cached.is_file() and sha256_of(cached) == model.sha256:
            return cached
    target.parent.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256()
    size = 0
    with tempfile.NamedTemporaryFile(dir=target.parent, prefix=f".{name}-", suffix=".part", delete=False) as part:
        try:
            url = model.url
            specialist = model in (TABLE_LINE_READER, POINTED_LINE_READER, FULLYPOINTED_LINE_READER,
                                   HANDWRITING_SEGMENTER, HANDWRITING_SEGMENTER_ONNX, HANDWRITING_CHECK_READER)
            if specialist:
                url = urllib.request.Request(url, headers={"User-Agent": "research-crawler/1.0"})
            with urllib.request.urlopen(url, timeout=timeout) as response:  # noqa: S310 (pinned https URL)
                limit = model.size if model.name == "numeric_lattice" or specialist else _MAX_BYTES
                for chunk in iter(lambda: response.read(min(1 << 20, limit + 1)), b""):
                    size += len(chunk)
                    if size > limit:
                        raise ModelError(f"{name}: the download is larger than expected")
                    digest.update(chunk)
                    part.write(chunk)
        except BaseException as exc:
            part.close()
            Path(part.name).unlink(missing_ok=True)
            if key == "heocr_modern_v1" and isinstance(exc, urllib.error.HTTPError) and exc.code in (401, 404, 410):
                raise ModelError(
                    f"The Modern v1 archive is unavailable (HTTP {exc.code}). "
                    "For the phone profile run: heocr --download-model phone-specialist"
                ) from exc
            raise
    if digest.hexdigest() != model.sha256 or (model.size and size != model.size):
        Path(part.name).unlink(missing_ok=True)
        raise ModelError(f"{name}: the downloaded file does not match its pinned sha256; nothing was kept")
    Path(part.name).replace(target)
    return target
