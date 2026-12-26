- **A hidden OCR layer with damaged words is checked against heocr's own reading.** Some scans carry an OCR layer that has
  signs inside words ("עול%מות" for "עולמות"). When two or more Hebrew words on a page are damaged this way, heocr reads the
  page by OCR too. It takes that reading (`ocr_layer_damaged`) if at most half as many words are damaged and enough letters
  are read surely. Where the layer is mostly right, its numbers of two or more digits must be in the new reading as well;
  elsewhere numbers are not compared, and a number that the layer had right can be misread. Otherwise the layer stays, and
  the page is listed in `unread` as `ocr_layer_damaged`, also when OCR is off or missing. Such a page takes longer to read.
