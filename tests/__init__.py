"""Test package. With jsonschema installed (``pip install ".[test]"``, as CI does), every record the
suite produces is also checked against heocr_document.v1's JSON Schema: Document.to_dict is wrapped
so a record that ``heocr.validate`` accepts but the schema does not fails the test that made it."""

import atexit
import os
import shutil
import tempfile
from pathlib import Path

from heocr import models

# The release wheel holds the fetched model files in heocr/models_data/, and a developer's checkout may too (the
# build fetches them; they are git-ignored). No test may depend on whether they are there: while the suite runs, the
# packaged folder is a copy of the real one without them. Everything else in it (the repository's own
# orient-v1.onnx, the notices) is there, as in every install. Tests of the packaged lookup patch
# ``heocr.models.bundled_dir`` themselves; PACKAGED_DIR is the real folder, for the one test that checks what is in it.
PACKAGED_DIR = models.bundled_dir()
_FETCHED = {f"{m.name}{m.suffix}" for m in (*models.MODELS.values(), models.PHOTO_DETECTOR, models.SHEET_FLATTENER, models.LINE_READER) if m.bundled}
_NO_PACKAGED_FILES = tempfile.mkdtemp(prefix="heocr-no-fetched-files-")
atexit.register(shutil.rmtree, _NO_PACKAGED_FILES, ignore_errors=True)
for _file in PACKAGED_DIR.iterdir():
    if _file.is_file() and _file.name not in _FETCHED and not _file.name.endswith(".part"):
        shutil.copyfile(_file, Path(_NO_PACKAGED_FILES) / _file.name)
models.bundled_dir = lambda: Path(_NO_PACKAGED_FILES)
# Since 0.4.15 the bundled files are in the companion packages (heocr.models.COMPANIONS), which a developer may have
# installed with their files: while the suite runs, none is found. Tests of the companion lookup patch
# ``heocr.models.companion_dir`` themselves; COMPANION_DIR is the real lookup.
COMPANION_DIR = models.companion_dir
models.companion_dir = lambda package: None
# Likewise the download cache: the default model is now one a developer may well have downloaded, so a test that
# does not set HEOCR_MODELS itself reads an empty cache, not the user's. (A subprocess started by a test inherits it.)
_NO_CACHED_FILES = tempfile.mkdtemp(prefix="heocr-no-cached-files-")
atexit.register(shutil.rmtree, _NO_CACHED_FILES, ignore_errors=True)
os.environ["HEOCR_MODELS"] = _NO_CACHED_FILES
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
