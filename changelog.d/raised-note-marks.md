- **Raised footnote numbers on scans.** The small number after a word is often misread as a question mark, an asterisk or
  a quotation mark, or left out. heocr now finds such numbers by their place above the line, reads each one by itself and
  puts it where it is printed: "בחוק9," as in the text of a PDF, or with its bracket, "10)", as many older Hebrew books
  print it. The word's letters are never changed, and a number whose readings do not agree is left as it was. The page gets
  the flag `ocr_note_marks_read`. This is for pages that heocr reads by OCR: a scan whose hidden text layer is kept is read
  as before, and so are tables, photos from a camera and handwriting. Some numbers are still missed.
