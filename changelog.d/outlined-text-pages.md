- **PDF pages whose text is drawn as shapes are read by OCR, also when a whole line is one shape.** Some programs save letters as
  drawings without text behind them. heocr noticed this only when a page had at least 100 separate drawing objects; a page with
  fewer came back empty, listed in `unread` as `pdf_page_no_text`, also with `--force-ocr`. It now counts the shapes inside the
  objects too. A page with less than 100 shapes, such as a short title, still comes back empty and is listed.
