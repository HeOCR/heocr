- **A hidden OCR layer with damaged words is checked against heocr's own reading.** Some scans carry an OCR layer that has
  signs inside words ("עול%מות" for "עולמות"). When two or more Hebrew words on a page are damaged this way, heocr reads the
  page by OCR too. It takes that reading (`ocr_layer_damaged`) if at most half as many words are damaged and enough letters
  are read surely. heocr first reads each number that is missing from the new reading once more, alone on its own place: many
  of them were never printed, but are words that the old OCR took for figures. A layer that is otherwise mostly right gives
  way only if no number of two or more digits that heocr finds on the page this way would be lost, and at most five single
  digits. A worse layer can lose more, if the new reading has more numbers that the layer lacks; those of two or more digits
  found on the page are listed in `unread` as `ocr_layer_number_unread`, but not put into the text. When the missing numbers
  can't be read again (Tesseract fails, there are more than 400, or it takes over 20 seconds), a mostly right layer stays,
  and a worse one gives way with nothing listed. Whenever the layer stays, the page is listed in `unread` as
  `ocr_layer_damaged`, also when OCR is off or missing. Any number can still be misread or lost. Such a page takes longer to
  read.
