"""For tests that script or count Tesseract's readings for another feature: they switch the default photo fixes off.
The fixes have their own tests (test_ocr_empty_page, test_ocr_quarter_turns)."""

from unittest import mock

import heocr

OFF = {"ocr_retry_empty": False, "ocr_straighten_photos": False, "ocr_try_turns": False}


def switch_off(case) -> None:
    """The three photo fixes off in every ``heocr.extract`` call of ``case``. A call that turns one on or off keeps its
    own setting; ``None``, as the command line passes by default, counts as not set."""
    extract = heocr.extract

    def without_fixes(*args, **kwargs):
        return extract(*args, **{**kwargs, **{name: off for name, off in OFF.items() if kwargs.get(name) is None}})

    patcher = mock.patch.object(heocr, "extract", without_fixes)
    patcher.start()
    case.addCleanup(patcher.stop)
