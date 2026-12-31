"""heocr: Hebrew text out of any document, through the best open pipeline for it."""

__version__ = "0.4.29"

from heocr.api import extract, extract_images  # noqa: E402
from heocr.contract import SCHEMA_ID, ContractError, Document, validate  # noqa: E402
from heocr.handwriting import HandwritingConfig  # noqa: E402
from heocr.handwriting_page import HandwritingPageConfig  # noqa: E402
from heocr.ocr.vlm import VlmConfig  # noqa: E402
from heocr.ocr.vlm_vllm import VlmUnavailable  # noqa: E402
from heocr.progress import Cancelled, Progress  # noqa: E402


def write_docx(doc: Document, path) -> None:
    """Write ``doc`` as a Word file (DOCX) at ``path``: right-to-left paragraphs, headings in Word's
    heading styles, list labels as read, real tables, a page break between pages, and the notes,
    comments, headers and footers in their own sections at the end."""
    from pathlib import Path

    Path(path).write_bytes(doc.to_docx())


def write_xlsx(doc: Document, path) -> None:
    """Write an Excel sheet per table, preserving merged cells and reading direction.

    Recognized amounts, percentages and currency values become numeric cells.
    Dates, codes, ambiguous values and flagged readings stay as text."""
    from pathlib import Path

    Path(path).write_bytes(doc.to_xlsx())


__all__ = ["SCHEMA_ID", "Cancelled", "ContractError", "Document", "HandwritingConfig", "HandwritingPageConfig", "Progress", "VlmConfig", "VlmUnavailable", "__version__", "extract", "extract_images", "validate", "write_docx",
           "write_xlsx"]
