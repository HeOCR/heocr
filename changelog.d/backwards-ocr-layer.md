- **A hidden OCR layer whose Hebrew runs backwards is no longer taken as the page's text.** Some scans carry a poor OCR
  layer with every word reversed ("םולש" for "שלום"), and without OCR heocr returned it as it stood. heocr now compares
  how many words start with a final letter (ך ם ן ף ץ) with how many end with one. A backwards layer is ignored and
  flagged `reversed_after_line_building`: the page is read by OCR, or listed in `unread` when OCR is off or missing.
