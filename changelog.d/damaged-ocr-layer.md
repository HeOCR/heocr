- **A hidden OCR layer with damaged words is checked against heocr's own reading.** Some scans carry an OCR layer that has
  signs inside words ("עול%מות" for "עולמות"). When two or more Hebrew words on a page are damaged this way, heocr reads the
  page by OCR too. It takes that reading (`ocr_layer_damaged`) if at most half as many words are damaged and enough letters
  are read surely, and if a layer that is otherwise mostly right loses no number. heocr first reads each number that is missing
  from the new reading once more, alone on its own place: many of them were never printed, but are words that the old OCR took
  for figures. From a worse layer some numbers can be lost, if the new reading has more that the layer lacks; those found on
  the page are listed in `unread` as `ocr_layer_number_unread`. Any number can still be misread. Otherwise the layer stays, and
  the page is listed in `unread` as `ocr_layer_damaged`, also when OCR is off or missing. Such a page takes longer to read.
