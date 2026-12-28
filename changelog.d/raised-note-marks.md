- **Raised footnote numbers on scans.** The small number after a word is often misread as a question mark, an asterisk or
  a quotation mark, or left out. heocr now finds such numbers by their place above the line, reads each one by itself and
  puts it where it is printed: "בחוק9," as in the text of a PDF, or with its bracket, "10)", as many older Hebrew books
  print it. The reader skips marks that could belong to another column. It looks for a matching note below the reference
  or consecutive raised references on separate lines, so isolated numbers can still be missed. The page gets the flag
  `ocr_note_marks_read` when a number is put in. This check skips tables, camera photos, handwriting and pages
  where heocr keeps the hidden text layer.
