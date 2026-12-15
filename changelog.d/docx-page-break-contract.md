- **DOCX files with explicit page breaks now serialize to JSON.** Each block's page index points to a page
  record, including across blank pages. The `explicit_page_breaks` flag marks this logical pagination.
  Width and height are zero because the reader does not lay out the document. Files without explicit
  breaks keep their existing unpaginated output.
