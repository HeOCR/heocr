"""One lock for every use of PDFium in the process.

PDFium is not thread-safe: two threads that read PDFs at the same time, even different ones, get wrong characters or
crash. Every function that opens a PDF holds this lock while it uses it. It is reentrant, since reading a PDF calls
other such functions, and it is taken before any other lock (``TableFormerSession``)."""

from threading import RLock

PDFIUM = RLock()
