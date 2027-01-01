"""heocr: Hebrew text out of any document, through the best open pipeline for it."""

__version__ = "0.4.31"

from heocr.api import extract, extract_images  # noqa: E402
from heocr.contract import SCHEMA_ID, ContractError, Document, validate  # noqa: E402
from heocr.handwriting import HandwritingConfig  # noqa: E402
from heocr.handwriting_page import HandwritingPageConfig  # noqa: E402
from heocr.ocr.vlm import VlmConfig  # noqa: E402
from heocr.ocr.vlm_vllm import VlmUnavailable  # noqa: E402
from heocr.progress import Cancelled, Progress  # noqa: E402


def write_docx(doc: Document, path, *, review_numbers: bool = False) -> None:
    """Write a Word file with heading styles, literal list labels and editable tables.

    Where the record identifies the source page, headers and footers appear on that page.
    Linked notes become Word footnotes. Unlinked notes, comments and unplaced material
    follow the body. Set ``review_numbers`` to mark additional uncertain cells and inline numbers."""
    from pathlib import Path

    Path(path).write_bytes(doc.to_docx(review_numbers=review_numbers))


def write_searchable_pdf(doc: Document, source, path) -> None:
    """Save a separate PDF with invisible OCR text. Source must match the bytes read by extract."""
    from heocr.pdf.searchable import write_searchable_pdf as write

    write(doc, source, path)


def write_xlsx(doc: Document, path) -> None:
    """Write an Excel sheet per table, preserving merged cells and reading direction.

    Recognized amounts, percentages and currency values become numeric cells.
    Dates, codes, ambiguous values and flagged readings stay as text."""
    from pathlib import Path

    Path(path).write_bytes(doc.to_xlsx())


__all__ = ["SCHEMA_ID", "Cancelled", "ContractError", "Document", "HandwritingConfig", "HandwritingPageConfig", "Progress", "VlmConfig", "VlmUnavailable", "__version__", "extract", "extract_images", "validate", "write_docx",
           "write_searchable_pdf", "write_xlsx"]
