"""Test package. With jsonschema installed (``pip install ".[test]"``, as CI does), every record the
suite produces is also checked against heocr_document.v1's JSON Schema: Document.to_dict is wrapped
so a record that ``heocr.validate`` accepts but the schema does not fails the test that made it."""

import atexit
import multiprocessing
from multiprocessing.util import get_temp_dir
import os
import shutil
import tempfile
from pathlib import Path

from heocr import models

os.environ["HEOCR_NO_UPDATE_CHECK"] = "1"
os.environ["HF_HUB_OFFLINE"] = "1"  # source-only tests must never request an absent companion

# The release wheel holds the fetched model files in heocr/models_data/, and a developer's checkout may too (the
# build fetches them; they are git-ignored). No test may depend on whether they are there: while the suite runs, the
# packaged folder is a copy of the real one without them. Everything else in it (the repository's own
# orient-v1.onnx, the notices) is there, as in every install. Tests of the packaged lookup patch
# ``heocr.models.bundled_dir`` themselves; PACKAGED_DIR is the real folder, for the one test that checks what is in it.
PACKAGED_DIR = models.bundled_dir()
_FETCHED = {m.name + m.suffix for m in (*models.MODELS.values(), *models.other_files().values()) if m.bundled}
# The suite parent owns this root and spawn passes it to workers. Keep each
# cache separate, but let the parent reclaim it if a worker skips atexit.
_SUITE_ROOT = get_temp_dir()
_NO_PACKAGED_FILES = tempfile.mkdtemp(prefix="heocr-no-fetched-files-", dir=_SUITE_ROOT)
atexit.register(shutil.rmtree, _NO_PACKAGED_FILES, ignore_errors=True)
for _file in PACKAGED_DIR.iterdir():
    if _file.is_file() and _file.name not in _FETCHED and not _file.name.endswith(".part"):
        shutil.copyfile(_file, Path(_NO_PACKAGED_FILES) / _file.name)
models.bundled_dir = lambda: Path(_NO_PACKAGED_FILES)
# Likewise the download cache: the default model is now one a developer may well have downloaded, so a test that
# does not set HEOCR_MODELS itself reads an empty cache, not the user's. (A subprocess started by a test inherits it.)
_NO_CACHED_FILES = tempfile.mkdtemp(prefix="heocr-no-cached-files-", dir=_SUITE_ROOT)
atexit.register(shutil.rmtree, _NO_CACHED_FILES, ignore_errors=True)
# Keep local form catalogs out of the offline synthetic fixtures.
os.environ.pop("HEOCR_FORM_TEMPLATES", None)
os.environ["HEOCR_MODELS"] = _NO_CACHED_FILES
# And the staged Tesseract models (heocr.ocr.tesseract._private_tessdata): kept in a folder of the suite's own, not in the
# user's cache. A worker process started by a test inherits it rather than making one more.
if multiprocessing.parent_process() is None:
    _STAGED_MODELS = tempfile.mkdtemp(prefix="heocr-test-tessdata-cache-", dir=_SUITE_ROOT)
    atexit.register(shutil.rmtree, _STAGED_MODELS, ignore_errors=True)
    os.environ["HEOCR_TESSDATA_CACHE"] = _STAGED_MODELS
# The bundled order network orders pages unless asked not to. The suite's tests of reading order test heocr's rules, so the
# network is off for them; tests/test_ordernet.py switches it on.
from heocr.ocr import ordernet  # noqa: E402

ORDER_MODEL = ordernet.PATH
ordernet.PATH = ""

try:
    import jsonschema
except ImportError:  # pragma: no cover - the schema tests skip without it
    jsonschema = None

if jsonschema is not None:
    from heocr import contract

    _VALIDATOR = jsonschema.Draft202012Validator(contract.json_schema())
    _to_dict = contract.Document.to_dict

    def _checked_to_dict(self):
        payload = _to_dict(self)
        errors = sorted(_VALIDATOR.iter_errors(payload), key=lambda e: list(e.absolute_path))
        if errors:
            raise AssertionError("record does not match heocr_document.v1.schema.json: "
                                 + "; ".join(f"{'/'.join(map(str, e.absolute_path))}: {e.message}" for e in errors[:5]))
        return payload

    contract.Document.to_dict = _checked_to_dict
    RECORDS_SCHEMA_CHECKED = True
else:  # pragma: no cover
    RECORDS_SCHEMA_CHECKED = False
