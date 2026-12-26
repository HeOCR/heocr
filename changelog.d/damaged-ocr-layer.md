- **A hidden OCR layer with damaged words is checked against heocr's own reading.** Some scans carry an OCR layer that is
  right in most lines but has signs inside words ("עול%מות" for "עולמות"). When three or more Hebrew words on a page
  hold such a sign, heocr reads the page by OCR too. It takes that reading only if it has at most half as many damaged
  words and surely reads enough of the letters (`ocr_layer_damaged`). Otherwise the layer stays, and the page is listed
  in `unread` as `ocr_layer_damaged`, also when OCR is off or missing. Such a page takes longer to read.
