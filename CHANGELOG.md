# Changelog

All notable changes to `heocr`. Numbers in brackets are pull requests in
[HeOCR/heocr](https://github.com/HeOCR/heocr). The milestones (D1–D5) are planned in
[`planning/milestones/`](planning/milestones/).

## Unreleased

## 0.4.31.1

- **Scanned tables with the newest Pillow.** Reading some scanned tables stopped with an error when Pillow 13.1.0, released on 2 January 2027, was installed. HeOCR now installs an earlier Pillow. Nothing else changed.

## 0.4.31

- **A broad mark in a scanned table cell can be a tick, cross or scribble.** When OCR reads it as a short label and the line reader cannot confirm it, the cell keeps its text and carries `table_cell_unconfirmed` with an entry in `unread`. An upright stroke can also prompt review when the first reader is unsure. The check looks at the area of the mark and the white space between its strokes so that bold letters and printed plus signs can stay quiet.
  Small ticks and crosses can also prompt review when their strokes slope across the cell without a long printed bar or stem.
  On scans, more table cells where a pen mark may have been read as text now carry a warning.

- **Printed lines left in a blank cell of a scanned table are less often read as text.** A dotted divider that the grid does not have, or the edge of a leaning rule, came out as a letter, a sign or a row of them (`₪`, `|`). A cell whose only ink is the edge of a rule along its side is now empty. In a cell whose only ink is a thin straight line further in, text that no such line can be is dropped, and the cell carries `ocr_empty_with_ink`: the line can be a divider or a pen stroke that crosses the cell out. A figure or a dash read there is kept, and a thin letter or a bar is kept with `table_cell_unconfirmed`.

- **Handwritten lines.** HeOCR still compares every width but now decodes the text only at the width it chooses.

- Reading a photo now reuses the measured slant of the letters when checking boxes and rereading the same lines.

- **Individual photos.** HeOCR can free more memory after locating the text in a photo, before it reads the lines.

- **Faster checks on hard-to-read photos.** HeOCR now reuses a line reading when the crop and image preparation are unchanged.

- Word tables use the recorded column widths when available. Wide tables can
  use their own landscape section and smaller type to keep numeric cells readable.
  Page-specific headers and footers appear on their own pages. Verified
  numbering sequences use Word page fields with the printed starting number.
  Footnotes with explicit references in paragraphs and table cells become
  editable Word footnotes. Other notes retain their labels at the end.

- Excel exports support calculations on recognized amounts, preserve identifiers and dates as text, wrap long entries and highlight cells that need review. Select A1 for source and review information.

- **Faster checks of searchable scans.** HeOCR sends sampled lines to each OCR engine together. If the batch fails or is incomplete, it checks those lines individually.

- HeOCR now tells you when it cannot open the installed table reader and uses the page reader for the cells instead.

- If the photo reader cannot open, HeOCR warns you and reads the page the ordinary way. On handwritten pages, it now tells you whether the tool that finds the lines or the one that reads them failed to load.

- **Searchable PDF copies.** Use `heocr scan.pdf -o scan.searchable.pdf` or `heocr.write_searchable_pdf(doc, source, path)` to add invisible OCR text to a PDF or picture. Copy order and punctuation can vary by viewer.

- **Clearer messages for unreadable input.** When a file is empty, looks like plain text or has an unrecognized format, HeOCR explains what to check next.

- **Getting started.** The guide explains how to run offline and which models to download before trying the phone and scanner examples.

- **In PDFs with a text layer, HeOCR more often keeps a raised footnote number separate from the figure beside it.** When unsure, it leaves the reading unchanged and adds a warning.

- When HeOCR discards hidden text and tries a second layout, it can reuse photo lines it has already read.

- **Word tables.** In a Hebrew table cell containing just a number, a minus sign now stays on the side where HeOCR read it.

## 0.4.30

- **More raised footnote numbers are kept on scans.**

- **An optional reader for fully pointed scans.** Choose heocr-reader-fullypointed v1.0 with `--ocr-pointed fullypointed` or `ocr_pointed="fullypointed"`.
  For scans of pages that are pointed throughout. On partly pointed pages it can leave marks out. For those, and for phone photos, keep the default reader.

- **PDFs with vowel marks on recovered letters.** Reading such a PDF could stop with an error when heocr had recovered a letter from the page. It can now finish, also inside tables, and keeps the marks that come with the letter.

- **Scans are read again on a Mac when `TMPDIR` is `/tmp` or not set,** as in a scheduled job or a program that starts heocr with few settings. `/tmp` is a link on a Mac, and some Tesseract builds could not open files through it, so the page came back without text.

- **Short statistical tables in PDFs with text.** Where the header rules show the columns and each line below has a label and aligned figures, the lines can become separate rows even without horizontal lines between them.

- **Framed questions in PDFs with text.** The rule for a single framed question and its answer in PDFs made by a browser has changed: the two can stay in their cells.

- **Doubtful amounts in scanned tables.** In scanned tables, heocr now warns about some amounts where a sign or a decimal point may have been lost.

- **Hebrew scans in PDFs with an unusable hidden text layer are read more closely to the print.** Some scanned PDFs carry an invisible layer of garbled text. When heocr discards such a layer, it now also reads the printed lines with its line reader. Reading these files can take longer.

- **On small cuts without any text, heocr makes up handwriting less often.** Some cuts that hold only rules or specks now get a warning that no text was found. A handwriting reading that stays in doubt is marked `handwriting_line_unsure` in the flags and in `unread`, and `signals.handwriting_lines.veto` in the record says why a reading was refused.

- **The choice between print and handwriting on a whole page also checks the picture.** A confident handwriting line counts towards handwriting only when its picture can hold handwriting.

## 0.4.29

- **Dense scanned number tables keep more of their column names.** Where the names are printed in boxes, the boxes now help decide which words form one name and which columns it covers. More names printed on several lines come out in one cell, though some are still split; in tables with names in two languages, each language mostly keeps its own row. A header without such boxes is still put together from the gaps between its words, and so is one where the boxes would put the names of two columns into one cell.

- **Lists of numbers in Hebrew scans: numbers that ran together are taken apart in more places.** In a list such as "11, 12", a missed space gave "12,11", and only a second reading that had the space could mend it. Where the joined numbers fall and can't be one amount, they are now taken apart without it. Amounts such as "12,345", lists printed without spaces and lists beside Latin words stay, and so does a line of numbers alone whose direction isn't clear. Some joined numbers remain. The change is logged as `ocr_falling_list_numbers`, and `--no-repairs` turns it off.

- **Sideways lists in narrow columns.** Some lists printed sideways in a narrow column of a scan are now turned upright and read.

- **Pauses on Hebrew scans.** On scans of Hebrew prose, an ellipsis that the line reader had shortened is kept more often.

- **JSON output no longer stops with an error on some scanned number tables.** In 0.4.25 to 0.4.28, when the column names overlapped the table below them, the JSON of the whole document failed, though its text had been read. The names and figures keep their cells.

- **Paragraphs above and below scanned number tables.** When the fitted columns cut through words on several lines of a separate paragraph, the reader can now return that paragraph and its heading as text. Prose beside a table can still end up in cells.

- **Stops after percentage ranges.** On Hebrew scans, a closing stop read before a percentage range on its own line can move back to the end. The endpoints keep their order.

- **Colons before bullets.** Hebrew scans can retain a colon that the line reader mistook for a full stop when the printed dots and the word reading agree.

- **No usage events to Microsoft.** On a Mac or on Linux, with ONNX Runtime 1.29.0 or newer, HeOCR installed with `pip` could send technical usage events to Microsoft. We saw this on a Mac. On Linux we only found the same address in the library. No document content was found in those events. HeOCR now turns off this reporting before it loads ONNX Runtime. The desktop and phone apps use builds without that address.

- **`heocr --help` is in groups.** The common options come first. No option changed.

## 0.4.28

- **Dense scanned number tables keep more of their column names.** Where the names are printed in boxes and the header came out with two or more rows missing, the boxes now help decide which words form one name and which columns it covers. More names printed on several lines come out in one cell, though some are still split; in tables with names in two languages, each language keeps its own row. Other headers are left as they were, and so is one where the names of two columns would share a cell.

- **Letters at the edge of a scanned table cell are read whole.** heocr reads each cell a little inside its lines, which cut the tail of a "ן" or "ך" low in its cell, or the edge of a digit at its side: "באופן" was read as "באופו". The crop now follows such a stroke to its end and stops before the line.

- **The opt-in scanned-table tests say which Hebrew model they need.** Four tests against a real Tesseract expect `tessdata_best`'s `heb`. With another `heb`, such as the `tessdata_fast` one that conda-forge ships, they now skip and name the model they found, instead of failing. The guide says so too.

- **Short handwritten lists are read faster.** A list of short words in one narrow column gave the quick looks too little to tell that the page stands upright, so the page was segmented three times to find its turn and then left as it was. Now a small look at the page on its side comes first, and settles a page that holds too little writing for a turn. Pages of small writing or with much of it still get the full check. The word detector also no longer looks twice at the same scan.

- **A photographed or scanned page with many small pieces of text is put in order much faster.** The search for the space between columns looked at every piece again at every possible place. It now goes from one place to the next and looks only at what changes. The output is the same.

- **A scanned page that reads badly is read once less.** Before HeOCR tries such a page on its side and on its head, it no longer reads the upright page a second time. The output is the same.

- **No more onnxruntime warnings on the screen.** Reading a scan could print two lines such as `Removing initializer 'caxes'. It is not used by any node…`. They were about the model file, not the document, and nothing was wrong. onnxruntime's errors are still shown.

- **The text views keep paragraphs apart on some scans where every paragraph opens with an indent.** Where every paragraph of a column opens with the same indent and ends a sentence, the text, Markdown and Word views now start a paragraph at each indent and keep its lines together. Few pages change. The lines keep their own line breaks where it is not clear that they are running text, so verse is not joined.

- **Scans: the plus, minus or ± before a figure on a line of its own is told by its ink.** "+17°C" beside a label could come out as "1790" and "± 0.4" as "0.4 ב", because the line reader knows few signs and refused the whole line. heocr now finds the sign by its shape and has the reader read the figure without it. Where Tesseract read another number or sign, the block has `number_readers_differ` and both readings. A plus or minus before a bare whole number is left as it was read, since "18+" and "+18" look the same in a Hebrew line.

- **Python 3.11 no longer finds a straight page slightly tilted.** When two angles looked equally good, rounding could choose the wrong one, and the page was turned by a degree before it was read.

- **A hidden OCR layer with damaged words is checked against heocr's own reading.** Some scans carry an OCR layer that has
  signs inside words ("עול%מות" for "עולמות"). When two or more Hebrew words on a page are damaged this way, heocr reads the
  page by OCR too. It takes that reading (`ocr_layer_damaged`) if at most half as many words are damaged and enough letters
  are read surely. Where the layer is mostly right, its numbers of two or more digits must be in the new reading as well;
  elsewhere numbers are not compared, and a number that the layer had right can be misread. Otherwise the layer stays, and
  the page is listed in `unread` as `ocr_layer_damaged`, also when OCR is off or missing. Such a page takes longer to read.

- **List items and unfinished sentences of PDFs are broken into lines less often in the text views.** The text, Markdown and Word views joined the lines of a paragraph only when they held a full stop, so an item of two lines ("• ניקוי המרזבים / בחלק הצפוני") was often broken in two. In a PDF's text layer the views now also join the lines of a list item, lines that stop at a comma or at a word such as "של", and a line with several numbers under an unfinished line. Not every such line is joined, and now and then two separate items are joined into one, mostly where the second has no marker. OCR text is joined as before, and the record doesn't change.

- **In PDFs, a line is no longer joined to a list item that ended with a full stop or a colon,** unless the text itself reads on. This holds for the text, Markdown and Word views.

- **A line of a scan is no longer given twice.** The step that adds lines the first reading skipped (since 0.4.25) could add a line that had been read, when its two boxes stood at slightly different heights. Of the two readings of such a line, the one Tesseract is clearly surer of stays, or the one with words that the other lacks.

- **A test of dropped figures no longer depends on the Hebrew model.** With `tessdata_best`'s `heb`, Tesseract reads none of the four figures surely and reports all of them, so the test failed as if HeOCR were wrong. It still checks with every model that no figure is lost in silence.

- **Scans: an upright page with a ruled table is no longer read on its side.** The lines of the table could hide its words from the check of which way up the page lies; heocr then turned the page and returned the table as a few rows of nonsense. Before heocr turns such a page, it now looks again without the table's lines.

- **Numbers in some scanned PDFs with a hidden text layer came out backwards; they are now in the right order.** Many programs that make a scan searchable, Tesseract and the Internet Archive's among them, draw the words of a Hebrew line mirrored in the hidden layer, so a number's digits lie from right to left: "כ-1375" came out as "כ-5731". Only the order is put right. A digit that the program misread stays wrong.

- **Two numbered lists side by side on a scan are no longer mixed in one number table.** When heocr reads such a page as one number table, it now tells the two columns of item numbers (1, 2, 3 …) and gives each list as a table of its own, the first list first. The page has the flag `ocr_two_lists`.

- **PDF pages whose text is drawn as shapes are read by OCR, also when a whole line is one shape.** Some programs save letters as
  drawings without text behind them. heocr noticed this only when a page had at least 100 separate drawing objects; a page with
  fewer came back empty, listed in `unread` as `pdf_page_no_text`, also with `--force-ocr`. It now counts the shapes inside the
  objects too. A page with less than 100 shapes, such as a short title, still comes back empty and is listed.

- **PowerPoint: two signs are given as the slide shows them.** A bullet that the file stores as a letter of the Wingdings or Webdings font
  ("§" for a small square) is given as "•", as Word's are. A slide number that the file still holds as "‹#›" is given as the slide's number.

- **Lines are lost less often on scans that carry a poor hidden text layer.** heocr looks for whole lines that the page layout passed over, but did so only on scans without a text layer. On a scan whose layer is broken or foreign, or with `--force-ocr`, such a line was missing from the text and nothing said so. It is now looked for on every scan. As a last check, heocr also looks for rows of letters that nothing read covers: lines, line ends, titles and mastheads. Text that is found but can't be read surely is listed in `unread` with its box (`ocr_line_unread`), and the page's status is `partial`. A row of dots to write on, as forms have, is not reported.

- **Number tables below each other on a scan stay separate.** When a scanned page held two or three number tables with the same columns, each under its own title, they came out as one long table with the titles and headings in the middle. Each is now a table of its own. Lines of a title can still stand inside the table below them.

- **A scanned number table is no longer given up over one heading line.** On a sheet of very small print, heocr could lay out the whole table and then drop it because a heading line with words of two heights fell just outside its first row, and the page came back as a few cells with many rows run together. The heading line now joins the row its words belong to. A sheet is also kept when figures read again upset the first layout but the fitted table still holds them. Where the fitted table takes the place of a simpler one, the page's words and signs stay as they were read, and only their places change.

- **Scans: rows that the page layout ran together into one line.** On a page that leans a little, Tesseract can take the end of a short row and the next row for one line. Where heocr finds such a place, it reads each row by itself (flag `ocr_merged_rows_separated`) and leaves the rest of the line as it was. If that fails, the place can be listed in `unread` with its box (`ocr_line_unread`), and the page's status is then `partial`. A place where only one row stands can be listed too.

- **Codes beside the row names of a scanned number table are a column of their own.** Where a table prints "Code | Industry" next to its figures, heocr put both in one column: "20-21 Manufacture of chemicals". It now looks for the empty strip between the codes and the names and splits the column there, at either edge of the table and also for two columns of codes, such as a letter and a number. Plain row numbers (1, 2, 3 ...) get a column only where they have a heading of their own. Titles, notes, years and names that begin with a number are left alone.

- **Scans: a number is no longer given twice when its halves were read as two lines.** Where the reading cut a printed number such as 47,316 into two pieces side by side, the second reading of the page's numbers put the whole number in place of each piece. The number now comes back once.

- **Scans: a printed maqaf is kept more often where the line reader had written a hyphen.** In some typefaces the line reader wrote a hyphen for it ("אחר-כך", "ב-23"), though Tesseract had seen the maqaf. Now Tesseract's maqaf is kept where the stroke stands at the top of the letters in the picture. A printed hyphen stands lower, at the middle of the letters.

- **Low rows of ruled scanned tables: the picture a figure is read from now goes on to the end of the figure.** heocr reads each cell from its own crop, which starts a little inside the printed lines. In a low row that could cut off the top, the bottom or the end of a figure. The crop now follows the figure to its end there too, and stops at the cell's own lines. Tables with rows of normal height come out as before, apart from a few cells.

- **Scans: more places where two printed rows ran together are now listed as unread.** Where the two could not be read apart, a place was left out of `unread` as soon as either row stood in another line, even if the text lacked the other one. Now heocr looks for each of the two by itself, and the box (`ocr_line_unread`) covers what it did not find. A lost row can still go unlisted, and a place where nothing is missing can be listed. Letters whose thin strokes the scan has lost are no longer taken for two rows, nor is a ruled line for a row.


- **Numbers in scanned tables lose fewer decimal points.** Where the table reader was not sure enough of a cell, Tesseract's reading stayed, and that often has no point: 79 for 7.9. If the two readings have the same digits and differ only in the point, the cell now gets the point.

- **A row's code no longer appears a second time in its name in some scanned number tables.** Where a small mark stood beyond the column of codes, it was taken for a part of the name. The name was then read together with the code: "16" and "16 Carts". Such a mark is now left out. An asterisk or a bracket stays.

- **Text views: lines with vowel points are joined into paragraphs by the same rules as lines without them.** The points were counted as letters, and words were compared with their points on. So the last line of a paragraph could stand apart, and a word broken at the end of a line could keep its hyphen, or get a space after it. The record is unchanged.

## 0.4.27

- **Changed behaviour: the command exits with 1 when OCR could not start and nothing was read.** Until now a scan gave an empty file and exit code 0. A document that has some text, a blank page and `--no-ocr` still exit with 0.

- **A PDF page with many short words and wide spaces is read several times faster.** The search for text columns cut and measured the same words again and again: some long lists and statistics tables took about 20 seconds a page. The output is the same.

- **Fewer turned brackets in PDF text.** Some PDFs name the brackets of one font as they are shown and those of another as they are read, so whichever way the document was read some stayed turned: `סך הכל )באלפי טון(`. Such a pair is now told by the space around it and turned back, in paragraphs and table cells. A bracket of a paragraph whose drawn shape was checked stays as the page shows it. A clause whose label was turned (`)א(`) can now become a list item, and a note whose number was turned can move to its place. `repairs` lists it as `turned_bracket_pair`.

- **The line at the foot of a scanned page is read last.** On a page of two columns, the publication's title and date stand under one column and the page number under the other. The title was often read as the end of the first column, before the second. The row now follows everything above it when it holds a page number at one side and stands clear of the text. Such pages carry `ocr_page_foot_last`; `--no-ocr-official-order` (Python `ocr_official_order=False`) turns it off.

- **Two links in the handwriting reader's NOTICE are repaired.** The Pinkas Dataset link opens again, and the notice
  says that the rendered training lines are not public instead of linking to a private dataset.

- **Scans: the numbers of a list are joined less often.** On scanned pages of modern print, heocr sometimes missed the space after a comma in a list of numbers and read two of them as one, in the wrong order ("12,11" for "11, 12"). The model that reads table cells now checks such lines too, and the numbers are written apart where it sees them apart.

- **A code such as `A 11–14` in a Hebrew table is read in its order.** The page shows it from the right, as `14–11 A`, and a cell that holds only the code has no Hebrew to say so: the PDF's text came out as it is seen. The numbers tell now: the higher one stands left of the lower one. One number with a letter (`71 P`) is left as shown.

- **Scans: short lists inside a column of text are tables.** Where heocr finds that a table was really two columns of text, it now looks in each column for short lists, such as a kind and a number on each line, and gives them as tables with their rows. Numbered and lettered lines stay text. No word changes, and the rest of the page and its order stay as they were. The page gets the flag `ocr_lists_in_columns`. Checked on pages of the official gazette only.

- **A hidden OCR layer whose Hebrew runs backwards is no longer taken as the page's text.** Some scans carry a poor OCR
  layer with every word reversed ("םולש" for "שלום"), and without OCR heocr returned it as it stood. heocr now compares
  how many words start with a final letter (ך ם ן ף ץ) with how many end with one. A backwards layer is ignored and
  flagged `reversed_after_line_building`: the page is read by OCR, or listed in `unread` when OCR is off or missing.

- **When Tesseract is missing, heocr says so.** On an image of a single line it said that HeOCR's own model was not installed, although it was. The warning now names Tesseract and how to install it on your system, and the record has the flag `tesseract_unavailable` instead of `routed_model_unavailable`. The warning is printed with `-q` too.

## 0.4.26

- **Narrow columns of running text beside each other are read one at a time.** On a page such as "key figures", with three or four short texts side by side, each line was read across all of them. Now each column is read to its end, with the figure or heading above it. A column is taken as running text only when its lines start at one edge and break because the next word had no room, so names beside roles, notes in a margin and rows of figures are read across as before. Measured mostly on State Comptroller reports; we do not claim a gain on other documents. Such pages carry `reading_order_column_major_unverified` instead of `reading_order_unresolved_columns`.

- **Scanned tables whose rows came out piled into one row are read again.** On some scans the ordinary table step put many printed rows into a single row, with a whole column of figures in one cell. heocr now notices this and reads the page again as one number table. The new reading is kept only if it has more rows and nearly all the text; the page then has the flag `ocr_sheet_for_stacked_rows`.

- **A scanned number table on a page all in Hebrew starts at the right, also when its rows have no names there.** Tables whose first column is a number, such as a list of parcels, could still be written left to right. A table with the years of its rows on the left stays as it is, and tables on pages in two languages are decided as before.

- **A scanned page of text in two columns with many figures is no longer read as one number table.** On pages such as lists of parcels and plans, heocr could lay one table over both columns, so their lines came out mixed. It now tells such lines, which have one wide gap, from the rows of a table and reads the page as text.

- **Short printed text on stained or noisy paper is lost less often.** Since 0.4.21 a single printed line that read weakly could be replaced by the handwriting reader's reading, which was sometimes only a letter or two. The replacements added in 0.4.21 are no longer made when the line router finds the image plainly print, or when the handwriting reading holds less than half of the print reading's letters. Handwritten lines are read as in 0.4.21.

- **Phone photos of modern print are read with HeOCR's line reader too.** Until now it read only scans; on a photo Tesseract read every line. The reader now reads the lines found on the photo, and Tesseract's text stays where the reader is unsure. Photos of pointed print are read as before. Whether a photo shows handwriting is still judged by how sure the print reading of its lines was (`ocr_photo_print_confidence` in the page's signals). `--no-ocr-line-reader` turns it off.

- **English names keep their word order after a misread quotation mark.** When the line reader read the closing quotation mark of an English name as a Hebrew gershayim (״), the name and the English words after it could change places. When a quotation mark in a line is left without its partner, heocr now also tries the line with ״ as an ordinary quotation mark, and takes that order if it is closer to what Tesseract read. Names typed between two gershayim, and Hebrew abbreviations such as צה״ל, stay as they were.

- **Scanned number tables hold fewer signs that are bits of ruling lines.** On a dense number sheet, OCR could read a leftover bit of a line as `₪`, `:` or a digit. It then stood in an empty cell, or below or above a cell's real number. Such a word is now dropped when its box is as thin as the line itself and no print of its own, such as a dash or a letter, lies there. Dashes, longer words and signs read together with a real word stay, and the table's record says how many were dropped (`ocr.thin_words_dropped`).

- **The check for a handwritten page needs much less memory on the phones.** Without SciPy, as in the phone apps, comparing the page's letter shapes took up to 510 MB for a moment; it now takes about 40 MB, with exactly the same score.

- **Small light tables next to a larger one are kept as tables.** On a scan that carries another program's text layer, a table of two or three low rows with very light lines could come out as loose lines, because its column lines are shorter than the shortest line the search accepts. When another table on the page has the same columns, those short lines now count, and the small table is kept if text fills at least two of its columns. Such a table is flagged `table_faint_sibling`.

- **A full stop or number at the end of a handwritten line stays at its end.** The handwriting reader put its text in the order of a left-to-right line, so a mark or number at the end of a Hebrew line came out at its beginning: `חדר 109, קומה 1` was given as `1 חדר 109, קומה`. The same letters, digits and marks are read as before; only their order in the line changes. This holds for the default reader and for non-commercial bundles in its format. The non-commercial reader that `heocr` downloads was not affected.

- **Empty table cells that have ink are now listed in `unread`.** On a scan that carries another program's text layer, a cell whose word or number that program missed came out empty, and only a flag on the cell said so. Each such cell now has an `unread` entry, `table_cell_ink_unread`, with its page, box, row and cell number. The text is unchanged.

- **Some full stops and question marks that were lost at the end of a line in a scanned table are now kept.** The reader of table cells sometimes leaves out the last mark of a line it otherwise reads well. Where Tesseract is sure of that mark and both read the same last Hebrew word, the mark is now kept. Many are still missed.

- **An upright table of numbers is no longer turned on its side by mistake.** heocr tries the four directions of a dense number table before it reads the page. Digits read sideways can pass for short numbers, and a direction that read only slightly better was enough to turn the page. A quarter turn is now made only when that direction reads far better than the others. Tables scanned sideways are still turned.

- **A coloured stamp on a full-page sheet of numbers is taken out before the sheet is read,** as on other scans. Its ring no longer hides the columns, or makes a page of text look like a sheet. Words under it that were not read surely are listed in `signals.ocr_under_stamps`.

- **A one-row PDF table with a filled border is kept when it repeats another table's columns.** Browsers draw rounded table borders as a filled shape. A table of one row inside such a shape has no row line that shows it is a table, so its cells came out as loose text. It is now a table when another table on the page has a border of the same width in the same place and the same column lines. Alone on its page it still comes out as text.

- **Scans: two columns of short text lines are no longer boxed as one table.** On a page of notices in two columns, heocr sometimes took lines from both columns for one table and mixed them. It now drops such a table when its rows hold many lines side by side, or when it lies across two columns of running text, and no rules divide it. Where other tables remain on the page, nothing is dropped, because real tables side by side can look the same. The columns are read one after the other, lists of numbers in them keep the spaces after their commas, and the page gets the flag `ocr_columns_no_table`.

- With `--join-tables`, a page's last line is linked to the next page only where it looks like a heading. This removes most wrong links. Some right ones are lost too, for example headings in the same print as their text.

- **A letter code with a range is put in reading order when a scanned table holds it whole in one cell.** In a right-to-left table, `A 11–14` is printed with the letter at the right and the range running from the right, and could come out as `14–11 A`. Such a cell now reads `A 11–14`. Codes that come out split over two cells, or joined to the text beside them, stay as they were read. The change is recorded in the block's `repairs` as `ocr_range_order`.

- **More lists of numbers that start at the right of a scanned line are read from the right.** Tesseract reads a line of numbers alone from the left, and its order was taken over, so `40, 17, 8, 3` came out as `3 ,8 ,17 ,40`. The side on which the commas stand now decides, except right under an English line in the same cell or paragraph. Some lists are still read in reverse.

## 0.4.25

- **An original iPhone photo no longer comes out with its text twice.** iPhone photos can hold a second, smaller picture of the same view, such as the brightness map of an HDR photo. HeOCR read it as a second page and repeated the text. Some Pixel photos hold one too; in those we tested, it only added an empty page. The single-line handwriting readers refused all such photos. Now only the main picture is read. Our published PH1 benchmark figure never showed this fault, because every reader there is given only the main picture. Pages of a multi-page TIFF are read as before.

- **The line reader of modern scans is a new training, v1.1, without the benchmark's images.** `heocr-reader-modern` v1.0 had been trained on 500 of the 1,087 line images of Rivok Labs' benchmark. v1.1 has the same design and size, and was trained from scratch without any of those images or their texts. v1.0 did help prepare it: its readings helped clean two groups of v1.1's training lines.

- **More light-ruled tables under someone else's OCR layer are found.** On a scanned PDF that already carries an OCR text layer, a table with light grey lines came out as loose lines when the page also had a shaded banner or a picture, or when a darker table stood beside it. heocr now takes such a grid as a table when the layer's text fills its cells in rows and in columns, also when a remarks column is blank. The empty grids of charts and ruled paper stay out. A light grid that holds text and does not pass is no longer dropped silently: its page is flagged `table_grid_unresolved`.

- **Handwritten pages are read about a third faster.** A page that is recognised as handwriting, with its lines running across it, is now offered to the handwriting reader before print OCR tries the page on its sides and upside down. Those extra print readings are made only when the handwriting reader leaves the page to print.

- **A handwritten page's lines are read up to four at a time.** Each line is read on one processor core, and up to half the computer's cores work side by side, so the text is the same as when the lines are read one by one.

- **Blurred phone photos of pointed print keep their full text.** HeOCR reads a hard photo twice, piece by piece and as a whole page, and chose between the two by how sure Tesseract was. Niqqud makes Tesseract unsure even of words it reads right, so a good piece-by-piece reading could be dropped for a poor one with many lines missing. On a page with niqqud, all the letters read now count, sure or not. Pages without niqqud are read as before.

- **Names that go on in a second line no longer split a row of a scanned number table.** Where the lines of a name stand closer together than the names do, its lines and its figures are now one row. Before, each printed line was a row, and the figures stood in one of them or in a row of their own. Tables with names in two languages keep a row for each printed line.

- **Column names left above a scanned number table now belong to it.** Where names wrap over several lines and stood outside the table, they are its header, one cell for each column. A note or page number on the same line stays in the page's text. A header line in Hebrew and English keeps each language's word order.

- **An earlier pointed print reader is updated by itself.** 0.4.24 reads vowel marks with `heocr-reader-pointed-v2.0` only, so anyone with v1.0 or v1.1 installed lost the page-by-page check for vowel marks until they ran `heocr --download-model pointed`. HeOCR now downloads v2.0 (18.3 MB) when the first page needs it, by the same rules as its other automatic downloads. With `HF_HUB_OFFLINE=1`, under a time limit or when the download fails, the command line prints one line on how to update, and the document has the flag `pointed_line_reader_outdated`. Nothing is downloaded where no pointed reader was installed.

- **Scans: lines that the first reading skipped in the middle of a page are read.** On pointed print above all, Tesseract's page layout can pass over a whole line of a paragraph. The text detector that reads photographs now also looks at scanned pages of running text, and a line it sees that nothing read is read by itself and put in its place. That includes the short last line of a paragraph, and a line of which only a part was read: the whole line then replaces the part. The page gets the flag `ocr_skipped_lines_read`.

- **Statistics tables in PDFs keep each number in its own cell.** Many statistics tables rule their columns and their header but not the rows of their body, and heocr read such a body as one row, or moved it out of the table. Now each text line of the body is a row of the table (`table_rows_unruled`), and a heading inside the body, such as a year or a unit over all columns, is one wide cell in its own row. A phrase that runs over a column line stays whole in one cell. Only a body of numbers is read this way: a row of wrapped text stays one row, and so does a ruled timetable row with one label and many hours. Other tables draw their column lines in the header only and their row lines beside the row labels only, so the whole body closed as one merged cell. When each number of such a cell stands alone in one row and one column of the grid, it now gets its own cell (`table_number_body_split`).

- **Handwritten pages are read without reading them as print first.** Print OCR used to read a page of writing piece by piece, then whole, then line by line, before the handwriting reader was asked. A page recognised as handwriting now gets one whole-page print reading. When that reading is sure of nothing and the page has no table, the handwriting reader is asked at once, by the same rules as before. A page it leaves to print is read as before. Old print can look like handwriting at first; print then reads a narrow strip of the page, and a page whose strip it reads well, upright or upside down, goes straight to the ordinary print reading.

- **Scanned number tables in Hebrew are no longer written with their columns in reverse order.** Where a page is all in Hebrew and the names or years of the table's rows stand on its right, the table now starts there. Before, many such tables were written left to right, so the row names came last. Tables in two languages are decided as before.

- **A missing reader of table cells is reported, with the command that installs it.** HeOCR reads the cells of scanned tables with a reader of its own, which is downloaded at the first table. Offline or under a time limit it is not downloaded, and after an upgrade that brings a newer version the earlier one is not used. Until now the page's own reader then read the cells and nothing said so. Now the document has the flag `table_line_reader_unavailable`, and the command line prints the command. Record: new optional field `producer.missing_readers`, with the `name` of each missing reader of tables or of pointed print and the command that installs it (`install`), such as `heocr --download-model heocr-reader-table-v1.2`.

- **A handwritten page that lies on its side or upside down can be read as handwriting, as the same page upright is.** Once print had turned such a page, the default route for ruled and squared paper always kept the print reading. Now it compares the two readings in the turned view. Pages with tables and pages print reads with confidence stay print. Turned pages take longer in return: 14 handwritten pages, read on their side and upside down, took about 15% more waiting time than in 0.4.24, and single pages up to 1.7 times as long.

- **Table lines and images inside a form are placed where the page shows them.** A PDF can draw part of a page as a form, moved or scaled. The text of such a page was read in its right place, but its lines and images were not, so a table's columns could stand 30 points from its text and cut its words. Every form's matrix is now applied, also for a form within a form. Print in such images, a letterhead for example, is now read by OCR from the right place, and the share of a page that its images cover is counted correctly.

- **Handwriting on ruled and squared paper is read faster.** Its lines are now read up to four at a time, as other handwritten pages' already were, and so are the lines read to tell which way up a turned page lies. The text is the same.

- **Word: light grey text is no longer dropped.** Word writes its standard light greys as a shade of the page's white, and heocr took them for white text, which it leaves out. Grey text is now kept, in paragraphs and in table cells; white text without a background is still left out.

## 0.4.24

- **The handwriting page route reads a page lying on its side.** When print reads a page turned, the handwriting gate and line reading now see the page in that turn, and their boxes map back to the page as stored; before, the handwriting route always read the page as stored, and the guarded route refused every page print had turned. When print turned the page a quarter turn, the opposite quarter turn is checked too, since print can choose the one that leaves handwriting upside down: the line reader's confidence on the longest lines decides. When print tries the turns and none reads far better, or in force mode, a quarter turn is taken only when the handwriting segmenter finds at least five long lines in it and more than twice as many as in the page as stored; the line reader's confidence on the longest lines tells a quarter turn from three quarters. The page is segmented for these checks only when its print reading leaves a handwriting route open and, where print chose no turn, only when a quick look at the ink (a fraction of a second), with the margins and drawn lines left out, does not already show clearly that its lines run across it, and the bundled word detector (under a second), asked next, does not find its words clearly running across it either; so upright pages, images of a few written lines and photos of print cost next to nothing more than before. Upright pages are judged and read exactly as before. When the segmenter cannot be loaded or fails, the document carries the flag `hw_page_turn_unchecked`. Pages so read carry the flag `hw_page_turned` and the signal `hw_page_turn_degrees`.

- **Footers like "- 3 -" or "עמוד 3 מתוך 8" keep their role on scanned pages.** Page roles need a margin line to repeat from page to page, and a page number counted as the same on every page only when it stood alone at either end of the line. Now a number in dashes, and a "3 מתוך 8", "3 of 8" or "3/8" count, is the same on every page too.

- **Pointed pages read right with the default model, phone photos included.** A raster document whose sampled pages (up to three) show sustained vowel marks is still read whole with the pointed model, as in 0.4.22. That sample missed most phone photos of a pointed development set (32 of 45 pages). So in every other document, with the pointed line reader installed (`heocr --download-model pointed`), every page read by OCR is probed: five of its lines are read by the pointed reader, and where vowel marks appear (at least 30 letters, 20% of them pointed, or two lines with three pointed letters each) every line gets its marks from it. Its frames of each line are decoded forced to the line's letters as first read, and each Hebrew letter it sees gets the surest legal mark of each kind the model writes in front of it (one vowel, dagesh, shin or sin dot, rafe, meteg; at a sureness of at least 0.3, which on 84 unpointed pages wrote one mark in 156,621 letters). A line the pointed model does not see as first read keeps its first reading. Letters stay as first read, except on a line where the pointed reader's own reading is clearly surer (at least 0.9, and more than 0.05 above the first reading) with as many Hebrew letters, give or take one, and the same figures: that line is taken whole. The letter choice between the two readers was picked on the same 15 printed pages it was scored on; no unseen set has tested it yet. Phone photos read piece by piece get the same pass on the same straightened pieces the line model reads. Pages without marks, and every page without the pointed reader, read as before. Document flag `pointed_lines_reread`, page signal `ocr_pointed_lines` (`lines_constrained`, `lines_left`, `marks_added`, `mean_align`, `lines_arbitrated`).

- **Running heads that alternate between facing pages are headers on both sides.** On scanned pages a margin line must repeat on half the pages to be a header. A book's title on even pages and the chapter's on odd ones each fall just short of that, so one or both stayed body. A line found on one side only is now measured against that side's pages.

- **Read the text of drawings on XLSX sheets.** Text boxes and shapes on a sheet, chart titles and axis titles, and chart sheets were left unread (`xlsx_drawing_not_read`, `chart_not_read`); they now come out as text in anchor order (`from_drawing`, `from_chart`). Pictures and shapes without text are still recorded as unread. On by default.

- **Read SmartArt text on connector and assistant points.** The PPTX reader took only `node` points of a SmartArt data part; text typed on `sibTrans`, `parTrans` and assistant points (org charts, process arrows) was dropped silently. It now reads every point that holds text except layout (`pres`) and document points. On by default.

- **Pointed lines keep their ellipsis and comma repairs.** The two OCR repairs that run after a line's vowel marks are added (three full stops after a Hebrew word read as "…", and a misplaced space before a Hebrew comma) now see a letter that ends in a point or cantillation mark as a Hebrew letter. Before, a line the pointed reader marked kept "..." where the same line without marks got "…", so the one print path changed a sign on pointed pages.

- **Scans and photos: some ruled tables whose body has no rules are read row by row.** A closed grid with one tall body row (a header box over loose lines) used to put each column in one giant cell. A body row whose filled cells all hold at least 8 lines is now split into one row per text line, and a column whose lines hold the same number of figures (on at least 90% of them) becomes one column per figure, the header cells spanning them. When a column of figures holds several to a line and does not divide that way, the table stays as it was. Any other table is unchanged.

- **Two columns of verse with no rule between them are read one column after the other.** A strip of bare paper running down the page now divides them, as a printed rule already did, when both sides are set in phrases, each side's lines begin at one straight edge (also when a photo leans the page), and their rows stand level from side to side. On photos this split comes before the banded-table finder, so rows of both columns are no longer joined into one table. A title or closing line over both columns is read before or after them, and so is a running head, also when it is printed in several pieces. A column of labels beside figures, and notes set beside running text on a leading of their own, stay as they were (#733).

- **A DOCX nested too deep is reported as unreadable.** Tables or content controls several hundred levels deep raised `RecursionError`; `extract` now returns a record with `docx_unreadable`, as for other broken files. Files that could be read before are read the same.

- **Markdown shows notes called from table cells.** A footnote or endnote whose call is in a table cell had no `[^1]` in the Markdown output, so viewers did not show the note. Its call is now written in the cell. Output changes only for documents with such notes; the record is the same.

- **PDFs read from several threads are read correctly.** PDFium is not thread-safe, so `extract` called from several threads could return an empty or wrong document without an error. PDFs in one process are now read one at a time, OCR included, and the wait is not part of `time_limit`; use processes to read PDFs in parallel. Single-threaded output is the same.

- **CSV tables of several input files never overwrite each other.** `heocr a.html a-1.html -f csv -o out` could write a table of one input over a table of the other and still report success. It now writes neither over the other, says so and returns status 1. Other CSV output is the same.

- **Two adjacent tables stay apart in Word output.** Word joins two tables with nothing between them, so an empty paragraph now separates them. DOCX output changes only for documents with adjacent tables.

- **hOCR and ALTO keep the labels of list items.** The number or bullet of a list item ("1.", "א.") was missing from both exports. Output changes only for documents with list labels.

- **A note of several paragraphs is one Markdown footnote.** Each paragraph was written as a definition of its own under the same key, and viewers show only one of them. Output changes only for such notes.

- **Find the footnotes of a text-layer PDF page from its separator.** The margin bands of the document roles missed notes on pages with wide margins, so they stayed in the body. A drawn rule or a line of underscores now heads a footnote zone when the body cites the first note below it with a small raised number, or when it matches a separator proved on another page. Each note becomes its own block with role `footnote` (flag `footnote_zone`), and a line of underscores is kept as its own block (`footnote_separator`). Lines that underline a heading or take a signature are left alone. On by default with the document roles; `--no-footnote-zones` (Python `footnote_zones=False`) turns only this step off. Two limits: how many footnotes it finds was measured on one law journal only, so other layouts are not measured; and it marked no false footnotes on 68 pages without footnotes, which still allows a true rate of about 4% per page (doubtful pages and pages with table notes were left out of that check).

- **PDF pages without a text layer that OCR left unread are tried a second way.** Print on a painted or photographed ground, in a picture that covers only part of the page, could come out as no text at all. When the ordinary reading reports that it found no text, or too little for the page's ink, the page is now read piece by piece with the photo reader too, and that reading is kept only if it has clearly more sure text (page flag `ocr_pieces_for_unread_page`). A page that still gives nothing keeps its `ocr_found_no_text` record. Pages with a usable text layer are not touched. `ocr_photo_pieces=False` turns it off.

- **PDF text layers: a bracket pair is no longer turned twice.** A Hebrew parenthesis after Latin words, as in `ABC Ltd. (להלן: "החברה")`, came out with its brackets reversed when the PDF names both brackets the same. Output changes only for lines with such a pair in PDFs whose brackets are mirrored.

- **PDF text layers: a Latin name with brackets keeps its order after a Hebrew prefix.** `ו-USB-C (2020)` was read as `ו-(USB-C )2020`. Output changes only for lines with a hyphen between a Hebrew letter and a Latin group with brackets.

- **PDF text layers: the mark that ends bracketed Latin words goes at their end.** `(C++)` was read as `(++C)`, and `(Smith Ltd.)` as `(.Smith Ltd)`. Output changes only for bracketed Latin words with a plus sign or a known abbreviation.

- **PDF text layers: a number before a Latin word in a list is read in its order.** `14:30, USB-C` in a Hebrew line was read as `USB-C ,14:30`. Output changes only where a comma or semicolon touches the number on its right and has its space on the left.

- **PDF text layers: vowel marks stay on their letter.** Where a letter and its marks are one glyph, as in PDFs from Chrome and LibreOffice, marks moved to the letter beside it and spaces appeared inside words (`עֹו לָם` for `עוֹלָם`). Output changes only for text layers with vowel or cantillation marks.

- **A corrected "/" no longer stops the JSON record.** heocr refuses a record that holds a path of the local computer. That check also read the log of repaired characters, so a wrong digit put right to "/" made the record of the whole file fail (`ContractError`), while the plain text was fine. The check now skips what comes from the document in `repairs` (`from`, `to`), in cached Word `fields` (`value`) and in `font_maps` (`font`, `map`). heocr's own fields are checked as before.

- **More lists found in PDFs.** On pages with a text layer, bulleted lists are now `list_item` blocks with a `label` and `level`, and each numbered or lettered list is found by itself, so one stray number on the page no longer hides it. Letters in parentheses, `יא.` after `י.`, a list that goes on over the page and typed clauses without a hanging indent are read too. Words, their order and the plain-text view do not change; the change is in the structured record and the Markdown and Word views. Lines that start with a dash are not marked, and a list whose items have more than two lines of other text between them is not either. The sign or number of an item is in its `label`, no longer at the start of the block's `text`, as in Word lists. In a check on 44 pages without lists it marked none falsely; so small a set still allows a true rate of about 7% of pages. On by default; turn off with `--no-pdf-wide-lists` (`pdf_wide_lists=False`).

- **Scans of pointed pages that lie on their side or on their head are turned.** The right turn was tried and read far better than the page as it stood, but was dropped when its words averaged under 70 in confidence, as pointed words often do. Such a turn is now taken when the bundled way-up classifier, so far used for photos only, also sees its lines standing on their feet. It is asked only when a turn already has at least three times the page's sure words, so pages that stand are read as before.

- **A percentage or a decimal below a line is no longer taken for a footnote.** In a PDF, a table row such as "14.9%" counted as note 14 when the text of the page cited a note 14, and the rows below it became footnotes. They stay in the body now.

- **PDF text that its page hides.** Some programs draw a whole long page on every PDF page and clip it to one part on each. heocr read the hidden parts too: their text and tables came out on pages where nobody can see them, and `--join-tables` could join two hidden tables. Text that lies wholly outside its clipping paths is no longer read; the page gets the flag `text_clipped_off` and an `unread` entry with the number of characters. Table lines are cut to what the page shows, and a table that the clip cuts across is closed there, so its last visible row stays in it.

- **`--join-tables` in Markdown and Word.** A table that goes on over the next page is now one table in the Markdown and Word views too, not only in CSV and XLSX, and a row that the page's end cut in two is one row. Without the option nothing changes, and JSON and plain text stay as they were.

- **Scans and photos: figures in a ruled table without inner rules go to columns by where they stand.** When a ruled table's body is one tall row, a cell with several figures to a line is now divided into one column for each horizontal range the figures share. Before, this needed the same number of figures on nearly every line, and most such tables stayed in one giant cell. Header words go over the figures they name. Where the figures share no clear ranges, the table stays as it was. Row names printed outside the ruled box are still read as a separate table.

- **Scanned tables: a solid box over a name no longer empties its cell or joins the words around it.** Boxes that touch two lines made the cell look like one line, and Tesseract then found no text in it. Such a cell is now read again as a block. Where the line reader joins two words that a box stands between, the space is put back.

- **PDF text layers: a list of English references in a Hebrew paragraph is read in its order.** `Elm v. Oak; Ash v. Fir` was read as `Ash v. Fir ;Elm v. Oak`, and `באתר ynet, 14 במאי` as `באתר 14, ynet במאי`. Output changes only where a comma or semicolon touches the text on its right and has its space on the left; formulas and marks inside a bracket pair stay as they were.

- **Blacked-out table cells.** In ruled tables found in a page's image, a cell whose content is blacked out now carries the flag `redaction_box` (table flag `table_cell_redacted`) instead of the flag for ink nobody read, so blank, redacted and unread cells are told apart. OCR no longer reads the box as a stray symbol. Markdown and Word show `[redacted]` in such a cell; plain text, CSV and XLSX stay as printed.

- **Row names and titles in dense scanned number tables are no longer cut across columns.** Each word was placed by where its own middle stood, so a long name that crossed the line between two columns was split. Words of one line with only a normal space between them now stay together, in the column that holds most of their width. A number that stands in its own column is never moved.

- **More scanned number tables that lie on their side are turned.** The probe that looks for a sheet of numbers often saw the right turn, but the turn was dropped when no sheet came of it or when too few numbers were read, and the sideways reading passed for a good one. A quarter turn that reads at least 1.7 times better than every other is now taken for the whole page. A page whose table cells already read as numbers is left as it is.

- **The handwriting reader's notice links to the current text dataset.** Its word list was counted from `HeOCR/htext-cc0` v1.2, which v1.3 replaced. The notice says so and links to the dataset's main page instead of one old revision. The word list itself is unchanged.

- **Headings in tagged PDFs, off by default.** With `--pdf-tagged-headings` (`pdf_tagged_headings=True`), headings that a PDF names in its own structure tags, as files saved from Word often do, become `heading` blocks with a `level`. A tag counts only where the page agrees: the heading fills whole lines, stands out from the other text, can be seen, and does not read as something else, such as a sentence, a caption or a letter's address. Words, their order and the plain-text view do not change; the change is in the structured record and the Markdown and Word views. It stays off because it failed our test three times, each on new documents and after fixes: 2 of 66, then 13 of 111, then 5 of 77 marks were not headings, and we allow none. The third test found 71 of 308 real headings. The rules were changed again after it and have not been tested since.

- **A figure our table reader read in a scanned table is no longer replaced by the older number model.** A second pass by the number model could overrule it, so a lone "1" in a tall cell became "4". When the two disagree, the cell now keeps the table reader's figure and is flagged `number_disagreement`, with both readings kept.

- **Scanned tables with a broken outer rule or faint, leaning rules are found whole.** A table cut by a page break can have a top or bottom rule over some of its columns only, and it was not found as a table at all. In a light-grey table whose upright rules lean slightly, the rows beside them were dropped. Both kinds of table now keep all their rows and columns.

- **More tables that run over a page break on scans are joined (`join_tables`).** On a page scanned a little askew, the edge shared by two neighbouring cells was counted twice, so the same table seemed to have more columns on one page than on the next. A footer of several lines, or one read with a small difference, also stopped the join, and so did a last row under a merged cell. All of these are fixed.

- **Scans: tables whose only full rules are around the header.** When the ruled part of a table is just its header, or its whole body stands in one ruled row, the detected table now takes its place and the body's lines become rows, its figures columns. Such tables came out as a few huge cells, or as a header with loose text below it.

- **New pointed line reader, `heocr-reader-pointed-v2.0` (18.3 MB), in place of v1.1.** It is trained again, on lists that leave out text whose licence does not allow commercial use. On phone photos of our development pages it reads as well as v1.1; it is not a gain. On an office scan of the same 15 pages it is slightly worse: letter errors +0.10 per 100 letters [+0.01, +0.23], and the share of vowel marks found 0.3 points lower [0.02, 0.7]. heocr fetches it on the first pointed page; to have it before, or for work offline, run `heocr --download-model pointed` once after the update. **v1.0 and v1.1 are no longer used**, also offline: without v2.0, pointed print is read by the bundled print reader (flag `pointed_line_reader_unavailable`), and the check for pages that point only some words is off. The names `heocr-reader-pointed-v1.0` and `-v1.1` are no longer accepted by `--download-model`.
- **Known gap: install the table cell reader before reading offline or with a time limit.** Modern scanned tables are read cell by cell with `heocr-reader-table-v1.2` (since 0.4.23), which heocr fetches on first use. With `HF_HUB_OFFLINE` set, without a network or with `--time-limit`, it cannot be fetched; if it is not installed, the cells are read by the ordinary modern line reader, and the document has no flag for it. Run `heocr --download-model heocr-reader-table-v1.2` (17 MB) once.
- A line reader model may name the filter its lines are scaled with (ONNX metadata `heocr.crnn.resample`, `bilinear` or `lanczos`). Without it nothing changes.

- **PDF tables keep the first and last row when the outer border is a filled shape.** Browsers draw some table borders (rounded corners with uneven widths, a box behind the table, a shadow) as a filled shape and not as lines, so the grid was open at its ends and the header row was lost or read as text. Such a shape now closes the grid where column lines run from its top to its bottom and a row line runs across it. A background behind several tables does not join them. Cards, charts and highlighted boxes that the grid does not fill are unchanged.

- **A program can show how far a reading is.** `heocr.extract(source, progress=show)` calls `show` with a `heocr.Progress`: the page, the stage (`open`, `layout`, `ocr`, `lines`, `tables`, `order`, `finish`) and, while lines are read, how many of how many, also on photos and old paper. It carries no text or file name, and the record is the same with and without it. When `show` returns `False`, the reading stops with `heocr.Cancelled`.

- **A scanned page whose table has a row just outside the table finder's box can be saved again.** When a table's first or last row stood wholly outside the box, its cells got a place that was upside down, and saving the document failed. Such a row now gets a place of its own around its words.

- **A handwritten page lying on its side can be saved again.** Lines past the length of the page's short side got a box cut to nothing or back to front, and writing the result failed. Their boxes now cover the lines.

- **Newspaper pages are read faster.** Putting several hundred lines in columns and in order took up to minutes, and now takes seconds. The order is the same.

- **An error in a `progress` callback always reaches the caller, and turned handwriting reads as paragraphs.** While handwritten lines were read, an error raised in `progress` was taken for a failed page, and the page could come back empty; it now ends the reading, as on printed pages. The text, Markdown and Word views join the lines of a handwritten page that was read on its side, and of the printed pages next to it. Without the photo reader's file, a handwritten scan is no longer reported as a photo.

## 0.4.23

- PDF tables whose body rows have no rulings are read row by row (ruled columns and header). A tall row that is mostly words stays one ruled row, and so does a single wrapped cell.

- **Photos read with the pointed model keep their piece-by-piece reading more often.** The pointed model's word confidences run lower (the marks), so the fixed gate of 60 threw away pieces readings that were far better than the ordinary one. The pointed model now has its own gate (30) and asks the pieces reading for half as many sure letters as the ordinary one (factor 2.0); every other model is unchanged.

- **Read the text of PowerPoint charts.** A chart's title, axis titles, series names, categories and cached values were never read (`chart_not_read`); they now come out as text and a categories-by-series table, in slide order. On by default.

- **XLSX cells in more number formats are shown as Excel shows them.** Thousands scaling (`#,##0,` and `,,`), scientific (`0.00E+00`), fractions (`# ?/?`, `# ??/??`, `# ?/8`), elapsed time (`[h]:mm:ss`) and the accounting zero section (`"-"??`) were read as the raw value with `number_format_unknown`; they are now rendered. Cells in other formats (conditions, engineering notation) are unchanged.

- **Table cell reader v1.2.** Modern table cells are read by heocr-reader-table v1.2: the v1.0 recipe, trained without lines from sources whose terms bar commercial use or copying. On the nine development scans it is level with v1.0. Prefetch it with `heocr --download-model heocr-reader-table-v1.2`.

- **XLSX: `xlsx_split_tables` (opt-in, `--xlsx-split-tables`).** Each block of rows between empty rows of a sheet becomes a table block of its own, flagged `split_at_empty_rows`. Off by default; the default read is unchanged.

- Two columns of verse with a printed rule between them are read as two page columns, right one first, not as a two-column table with one line from each column per row. Where the photo reader's line finder joined a line of one column to the line beside it, the line is cut at the rule. A heading that runs across the rule stays whole, and a column of labels beside a column of figures stays a table (#733).

- **A double rule between two columns of verse leaves no piece between its strokes.** Where a photo's detector line runs across two close strokes, it is cut at both, and the stretch between them (no wider than the space kept from each stroke, or less than nothing) is no longer made into a piece of its own for the reader to read (#733).

- **Number checks of a line the order network splits are counted once.** When the reading-order network cut a line over a gap and read its parts in two places, the line's replaced-number count was kept only if one part happened to be the page's first piece, while its number readings, re-read Latin runs and turned marks were copied to every part. Each count now goes with the line's first part read, once.

- **Running headers and footers split off a PDF block keep its spread half, and clearing their columns no longer marks an incomplete page selection-safe.** When a block was split into furniture and body, the new blocks lost `half`, so on a spread split in two they no longer said which page they belong to. When only furniture had stood side by side, the page's `selection_safe` was set to true even if the page had unmapped glyphs, unread regions or OCR'd image regions; it is now set only for a page read in full.

- **A row that continues a ruled table keeps a cell that starts a little over its left rule.** The 3 pt tolerance on a ruled table's columns now holds on a line's left edge as on its right: right-aligned text that fills its cell and starts up to 3 pt left of the rule is that cell's, not a cell spanning the column beside it.

- **PPT, ODP, XLS and ODS files take the PPTX and XLSX readers' options.** Files that LibreOffice converts are read by the PPTX or XLSX reader, but `pptx_text_boxes` (on by default), `pptx_hidden_slides`, `xlsx_merge_spans` and `xlsx_split_tables` were switched off for them. A converted presentation now finds its text boxes as a PPTX does, and the hidden-slide unread entry no longer asks for an option that was already given.

- **The OCR sign-order repair leaves a trailing sign after a Latin word.** In "Python 3.10+" or "C++ 1.5+" inside a Hebrew line the number runs left to right with the Latin word before it, so the `+` really follows it; the `ocr_sign_order` repair no longer rewrites it to "+3.10". After Hebrew text, or at the start of a line, it moves the sign as before.

- **`text_form="unicode"` keeps a closing single quote.** An apostrophe or right single quote after a Hebrew letter becomes a geresh only when it does not close a quotation that a single quote opened ('שלום' stays as it is) and is not one of two apostrophes written for gershayim (צה''ל is left alone, where it became half geresh).

- **A PDF line that starts with a final letter and a point (`ם. ...`) no longer stops the read.** The list-item pass took any Hebrew letter as a list marker, but numbered only the 22 letters without final forms, so such a line raised an error out of `heocr.extract`. A final letter is never a list marker; the line now stays ordinary text.

- **A PDF line that ends in a hyphen keeps it, and a glyph read as a control character is reported instead of dropped.** pdfium reports a drawn hyphen at the end of a line that the next line continues as U+0002; the reader skipped every control character, so such a hyphen vanished from the text and from the page's character count. It is read as `-` again. Any other drawn glyph whose text is a control character (other than a tab) is now U+FFFD and counted as an unmapped glyph, with the `text_layer_unmapped_glyphs` flag and unread entry, so the page is `partial` rather than read in full with a letter missing. This includes a glyph with no Unicode that pdfium returns as its own code, such as a line feed, without reporting a mapping error.

- **Paragraph view: narrow columns are measured over eight lines again.** Since 0.4.17 a second `NEAR` constant (three lines, meant only for list markers) replaced the eight-line window that line pitch and full-line checks use. In narrow columns, such as a newspaper's, the first and last paragraphs then often came apart into single lines in the text, Markdown and Word views. The record is unchanged.

- **A line band that no reader reads is reported.** When an image that first read as empty is read again band by band, a band that neither the print nor the handwriting line reader read now gets a line `ocr_found_no_text` unread entry with its box. Before, it was dropped without a trace once any other band read.

- **DOCX table rows and cells wrapped in content controls or `customXml` are read.** A row inside a row-level content control (a repeating section, `w:sdt`) or `w:customXml`, and a cell inside `w:customXml`, was silently dropped; they are now read in place, in document order.

- **A section label split off a proposed table's first cell keeps that cell's span.** When `split_section_rows` puts a section label on a row of its own, the label cell now spans the columns the first cell spanned, so the new row is as wide as the table.

- **A file is no longer taken for a PDF because `%PDF-` occurs in its first kilobyte.** HTML, ZIP-based Office files, images and RTF are told by their own signatures first; the search for a `%PDF-` header after leading junk comes after them. An HTML page that mentions `%PDF-1.7` was read as an unreadable PDF. Files that start with `%PDF-` are identified as before, with the same evidence.

- **Scans: a table of contents is read as a list.** An unruled table of three-column rows (section number, title, page number; at least three rows, page numbers never decreasing) is now one `list_item` block per row (the number as `label`, the title and page as `text`, flag `toc_list`), and the page gets `ocr_contents_as_list`. Any other table is read as before.

- **More XLSX number formats are shown as Excel shows them.** Text cells now go through their format's text section when it holds `@` (`0;-0;0;"Item: "@` shows `Item: abc`; a section without `@`, as in `;;;`, keeps the text as it is); a literal after `General` is kept (`General" kg"` shows `5 kg`); `0.##` on a whole number keeps the point (`12.`); a colour or locale before elapsed time (`[Red][h]:mm`) is no longer printed as text; built-in formats 41 and 43 (accounting without a currency symbol) are rendered instead of read as General; and a header or footer font colour (`&KFF0000`) no longer leaves its colour code in the text.

- **The command line never writes over its input, and a failed write is an error for that file only.** An output path that is one of the input files (`heocr a.txt -o a.txt`, or several files with `-o` set to their own folder) is now refused; before, the input was emptied or replaced. Several input files whose outputs differ only in letter case are refused, as they are one file on macOS and Windows. A write that fails (a missing folder, a folder where the file goes) prints `heocr: …`, sets exit code 1 and goes on with the next file, instead of a traceback that stopped the run. `convert_timeout` (`--convert-timeout`) must be a positive number of seconds; 0 used to mean the default and a negative value made every conversion time out.

- **DOCX text boxes are read once, and with their own fill.** A text box or image in a paragraph whose own text was all hidden was lost; it is now read (a drawing in a hidden run stays hidden). White text in a text box with a dark fill of its own was dropped as white text; the fill now counts as shading. A text box nested in another was read twice; it is now read once.

- **Page roles and Word page fields are on by default.** PDF and scanned-page headers, footers, footnotes and endnotes now get their roles, with the JSON in header / body / footnotes / footer order, and Word paragraphs with a saved PAGE or NUMPAGES field list it in `fields`. On the invented born-digital suite this turns 66 failing documents (PDF footnotes, endnotes, furniture, text boxes; Word fields) into passes. The plain-text view keeps its reading order; the change is in the structured record. Turn off with `--no-document-roles` / `--no-docx-fields` (`document_roles=False`, `docx_fields=False`).

- **Mark text boxes in slide PDFs.** A PDF exported from Impress or PowerPoint carries no frame tag for its text boxes, so side-by-side shapes on a slide stayed `body`. With `document_roles`, boxes that share a row in distinct horizontal slots now get role `textbox` (flag `slide_text_box`), as the PPTX reader already does; only documents whose producer is a presentation program are touched, and the plain text is unchanged. Producers that write one block per line (PowerPoint) get whole shapes tagged, not single lines.

- New `heocr.ocr.constrained_marks.point_letters`: writes the pointed reader's niqqud on another reader's letters. The pointed model's frames are decoded forced to those letters, with marks free and only legal stacks kept, and a letter the model does not see there gets no marks. Not yet wired into page reading.

- **Chart series with a literal name and charts with multi-level categories are read in full.** A series named by a literal (`<c:tx><c:v>`) lost its name, and multi-level categories (`c:multiLvlStrCache`) came out empty; the name is now read, and each category reads as its group labels, outermost first, then its own label (`2024 North`).

- **PowerPoint numbered sub-lists restart after a shallower plain paragraph.** A level-1 numbered list interrupted by a level-0 paragraph without numbering continued its count (`3.`); it now restarts at `1.`, as PowerPoint shows it.

- **Choose how the output text is spelled (`text_form`, `--text-form`).** The default, `as_read`, keeps the text exactly as read: records are unchanged. `nfc` applies Unicode NFC and writes Hebrew presentation forms (U+FB1D–U+FB4F, the wide letters and the alef-lamed ligature included) and the Yiddish ligatures װ ױ ײ as plain letters and marks (וו, וי, יי). `unicode` does that and also writes geresh, gershayim and maqaf for an ASCII apostrophe (or ’) after a Hebrew letter, and a double quote (or ”) or hyphen between Hebrew letters. A colon stays a colon, since it cannot be told from a verse end, and no reader produces teamim. Word spans, number boxes, bidi runs, note references and list label spans move with the text, and `options.text_form` names the form.

- **The route record no longer calls the default model a manual choice.** A document read with the default model because nobody named one now says `"reason": "default_model"` instead of `"manual_override"`. `manual_override` is kept for a model the caller named.

- **`--hw-nc-bundle` also loads NC readers in HeOCR's own reader format.** A local NC bundle whose `PINS.json` says `"format": "htr-vt-ctc"` holds an HTR-VT model, its alphabet and its priors. It is read by the same line reader as the Apache model, under the NC licence. The released `--hw-nc` model and the Mishkefet-format bundles behave as before.

## 0.4.22

- **The phone apps' second handwriting attempt on a page now runs.** The arm that competes with the print reading named no reader model, so it asked for the bundled reader, which needs ONNX Runtime for Python and failed silently on phones. Where a phone runtime is registered, it now uses the phone's own reader. Desktop and server behaviour is unchanged.

## 0.4.21

- **Modern handwritten single lines reach the handwriting reader far more often.** A line on ruled paper (blue, grey or black rules, a red margin line, a grid) has its ruling painted out before the line is read, where the rules used to split it into bands and wreck the reading; a line-shaped image whose print reading looks long enough for its ink is now weighed against the handwriting reader too; print "lines" that sit on one another in a line-shaped image count as one; and when the router scores the print reading as weak, the handwriting reading wins unless the print line reader is surer. On 459 real modern lines (kids, returns, staff) the lines read by the handwriting reader go from 348 to 447 and the character error from 41.1% to 33.9%; printed lines and the 139 no-regression pages are unchanged. `python -m heocr.ocr.band_reason IMAGE` names the test that refuses an image's text band, with its numbers.
  Note: These 459 lines are training lines, and by our records the handwriting reader was trained on 71 of them. We don't know whether the rules were set using these lines. The figures do not measure unseen lines.

- **Ruled line crops with thin light rules read as before.** The paint-out of a ruled line crop (0.4.21) now applies only where the painted rows together are at most 12 rows and at least 6 per cent of the crop's height. Tall crops with thin light rules (the light-ruled Pinkas crops read 25.4 → 27.0 after the paint-out) are read as before; tight ruled crops keep the gain. The weak-print rule has its own switch (`WEAK_COMPARE`), separate from the line-shaped weighing.

- **A line router names single lines of handwriting.** A tiny line router (heocr-hw-models router v1, 186 KB, `models_data/heocr_line_router.onnx`, checked by sha256) names crops that are one line of handwriting; the handwriting reader is then weighed on them as on any line crop (it still has to be surer than the print reading). Without the file nothing changes. On 459 real modern lines: 446 → 449 reach the reader, CER 33.40 → 32.74 (3 better, 0 worse); 165 printed-line crops and 139 no-regression pages unchanged.
  Note: These 459 lines are training lines. By our records, which match by group and count and not by line id, the line router was trained or validated on 430 of them and the handwriting reader was trained on 71. Neither the level nor the improvement measures unseen lines.

- **The line router file ships in the wheel.** `heocr_line_router.onnx` (186 KB, Apache-2.0, notice `NOTICE.heocr_line_router`) is in the repository and in every install, so the line router of 0.4.21 works out of the box; the release checks its sha256 like the other own files.

- **Read partly pointed prose better.** On a page that points only some words, lines in which the modern line reader sees niqqud are read again by the pointed line reader when it is installed (`--download-model pointed`). Only the marks can change, never the letters. Document flag `pointed_lines_reread`.

## 0.4.20

- **The manuscript segmenter needs only NumPy and SciPy.** The baseline and line-polygon post-processing of the ONNX segmenter (`heocr.handwriting_blla`) no longer uses scikit-image or Shapely; the `handwriting-lite` extra is `numpy` and `scipy`. Baselines are identical to Kraken's on the Pinkas development pages; line polygons agree closely.

- **The handwriting geometry gate needs only NumPy and Pillow.** The handwriting geometry gate (`heocr.handwriting_geometry`) now needs only NumPy and Pillow: its SciPy calls (Gaussian blur, component labelling, distance transform, nearest neighbours, city-block distances) are replaced by NumPy code that gives the same scores, so the phone apps can run the same gate as the desktop. Without `zxing-cpp` the page-code veto uses the finder-pattern check alone.

- **Optional non-commercial handwriting reader v1.2 (`--hw-nc`).** `heocr-reader-handwriting-nc` moves from v1.1 to v1.2 ([HF revision `ca2cfccd`](https://huggingface.co/HeOCR/heocr-reader-handwriting-nc/tree/ca2cfccdf67b68843cf34153d336eacd4ec89592)): a further fine-tune of Mishkefet-v1 on HeOCR's commercial-OK lines plus the DiffusionPen replay. On the ivrit.ai handwriting benchmark the reader alone goes from 20.10 to 19.10 % CER (paired −1.00, 95 % CI [−1.87, −0.08]) and the `--hw-nc` system from 33.31 to 32.36 %. Only the backbone and head change; the decoder files, charset and licence (CC BY-NC-SA 4.0) are the same, and the reader is still only used on explicit opt-in.

- **The lite manuscript segmenter needs only NumPy.** The baseline and line-polygon post-processing (`heocr.handwriting_blla`) no longer uses SciPy either (filters, labelling, distance transform and warp are small NumPy functions), so the `handwriting-lite` extra is `numpy` alone and the code can be ported to the phones. Results are identical to the previous version on the Pinkas development pages and the no-regression pages.

- **Read numbered PDF lists as list items.** A numbered run in a PDF text layer (`1.`, `1.1.`, `(1)`, `א.`) whose markers count on is now a series of `list_item` blocks, each with its `label` and `level` (dotted depth), as in DOCX. Other blocks, and the plain-text view, are unchanged. On by default.

- **A very small line image no longer crashes the reader.** A crop only a few pixels high (for example 31x20 px) gave the photo straightening step an empty cut and a division by zero; such pieces are now left as cut.

## 0.4.19

- Recognize a Hebrew geresh at the end of an abbreviation when the same raised stroke appears inside a Hebrew word on the preceding scan line.

- **Keep more handwritten letters and punctuation.** The optional non-commercial reader now uses half the usual character language model weight on `kraken-own` manuscript pages. Standalone line decoding stays unchanged.

- Recognize gershayim inside a short Hebrew abbreviation when two tapered strokes match a geresh on the same scanned line.

- **Reduce extra characters on uncertain manuscript lines.** With `kraken-own` and the optional non-commercial reader, HeOCR stops favoring longer readings at scales where character confidence is low.

- Separate a Latin name from surrounding Hebrew punctuation at the end of a scanned parenthetical, keeping the original dash and sentence ending.

- **Reduce handwriting errors on manuscript pages.** With `kraken-own` and the optional non-commercial reader, HeOCR uses the word frequency bonus only as a fallback for blank readings. Standalone lines keep their usual decoder settings.

- Recheck phone numbers in stamp text against the original scan. When two crop readings agree on a single subscriber digit correction, retain both numbers in the OCR checks.

- **Improve Hebrew manuscript recognition.** With `kraken-own` and the optional non-commercial reader, confident readings now give uncommon Hebrew letters more weight when interpreting ambiguous strokes.

- **Recover more handwritten abbreviation marks.** The optional non-commercial reader on `kraken-own` pages can restore a missing geresh or gershayim from another reading of the same line.

- **Keep faintly separated form answers in their own cells.** On PDFs with an OCR layer, check apparent spans in three-column forms for pale dividers that run the full height of the grid.

- Pointed print now fetches its verified v1.1 line reader on first use. Offline or time-limited runs still use local models, including v1.0.

- **Read handwritten manuscript pages as handwriting by default.** With the `handwriting` extra installed (`pip install "heocr[handwriting]"`), an image-only page whose geometry looks handwritten, whose ordinary print reading is weak and whose lines the reader holds with confidence is now read line by line, using HeOCR's own segmenter (`heocr-seg-handwriting` v1, Apache-2.0, 5 MB, pinned by SHA-256, downloaded on first need). No `--hw-page-path` is needed, and `--hw-nc` reads these pages with the non-commercial reader. Every other page reads as before; without the extra, nothing changes. The decision is recorded in `signals.hw_page_auto` (routed) or `signals.hw_page_manuscript` (not routed).

- Pointed v1.1 uses a verified local Dicta export automatically on modern and liturgical print. Liturgical lines now use a confidence vote for ambiguous vowel marks.

- **Say how deep a DOCX list item sits.** A list item now carries `level`, its numbering level (0 is the outermost), so a reader can rebuild "1." and "1.1." without parsing the label.

- **Link PDF endnotes.** With document roles, a one-line note whose lower-case Roman or Arabic marker is joined to its anchor by reciprocal links in the PDF is now an `endnote`, with the anchor carrying the reference.

- **The manuscript segmenter runs without PyTorch and Kraken.** `pip install "heocr[handwriting-lite]"` (NumPy, SciPy, scikit-image, Shapely) is enough for the default manuscript page route: the segmenter's forward pass runs in ONNX Runtime (`heocr-seg-handwriting-onnx-v1`, Apache-2.0, 5 MB, SHA-256 pinned, downloaded on first need) and Kraken's baseline and polygon post-processing is vendored (Apache-2.0, `heocr.handwriting_blla`). With Kraken installed nothing changes: Kraken still runs the segmenter. The two give the same lines on the Pinkas development pages.

- Fixes PowerPoint side-by-side text boxes and PDF brackets around Latin identifiers in Hebrew text by default: `--pptx-text-boxes` and `--pdf-inline-brackets` (and the matching `extract` arguments) are now on; `--no-pptx-text-boxes` and `--no-pdf-inline-brackets` turn them off.

## 0.4.18


- Group a spaced Hebrew prefix, hyphen and number into one word on scans when the printed hyphen and a repeated duration support the join.

- **Recover missed Hebrew letters in manuscripts.** With `kraken-own` and the non-commercial handwriting reader, HeOCR restores a letter when both alternate scales agree on the gap in the strongest reading.

- **More reliable handwriting order.** The local Kraken page reader puts displaced margin notes beside the corresponding body line. The ONNX page reader keeps overlapping successive rows in top-to-bottom order.

- Hebrew scan OCR now preserves slanted gershayim when the strokes match a nearby Hebrew mark in an abbreviation or on both sides of a phrase.

- Hebrew scan OCR checks a possible initial tav against two nearby copies of the word and the printed shape of a heh.

- **Read handwritten margin notes last.** On manuscripts with a clear main column, the local Kraken and ONNX page readers now finish the body before reading notes in the margins. Both follow rows from top to bottom and read each row from right to left.

- Hebrew scan OCR now checks for a slanted geresh when the line reader reports an apostrophe and the word reader misses the mark.


- Hebrew scan OCR can restore the space before an isolated colon when a bold heading and the following text repeat the same word in different weights.

- **Keep scanned table rows below a boxed header.** HeOCR now checks the rows around a short ruled grid before deciding whether the surrounding text belongs in table cells.

- **Light VLM mode can fetch its published v4 adapter.** Pass `--vlm-mode light` with `--vlm-base` pointing to the pinned local 8B base. Automatic table reading also recognizes the pinned adapter in the Hugging Face cache and stays offline. `HEOCR_VLM_ADAPTER` still overrides the cache for automatic reading.

- **Keep small ruled tables separate from surrounding prose.** Automatic numeric OCR skips unnecessary
  orientation checks on paragraphs. With `--join-tables`, matching column headers and boundaries can
  now carry a table across a repeated running title or page number.

- **Make Hebrew scans searchable with OCRmyPDF.** The optional ocrmypdf-heocr plugin runs HeOCR locally and adds a right-to-left PDF text layer. The integration guide includes Paperless-ngx setup.

- **Read Hebrew scans in Docling.** The optional docling-heocr plugin runs HeOCR locally and orders parallel Hebrew prose columns from right to left.

- **Recover contact fields on Hebrew scans.** When page OCR confirms the separator and the adjacent words, the line reader now orders a website and email address right to left across a vertical divider and restores a misread at sign inside an address. Disable these repairs with `--no-repairs`.

- **Recognize Hebrew scans in OCR-D.** The optional ocrd-heocr-recognize processor writes PAGE-XML with logical Hebrew text, line and word coordinates, and support for OCR-D model resources.

- **Keep questions, answers and notes together on pale ruled forms.** Scans and image-backed text layers can recover grids with stronger outer borders. With `--join-tables`, a split answer can follow its question across a page break in CSV and XLSX. The original page boxes remain in JSON.
- **Reduce extra OCR on sparse forms.** Short three-column grids can skip numeric orientation probes. Long Hebrew answers with corroborated digits avoid a redundant number-only reading.

- **hOCR and ALTO XML** exports preserve logical Hebrew reading order and include line and word boxes. Use `--format hocr` or `--format alto`, or call `doc.to_hocr()` or `doc.to_alto()` in Python.

- **eScriptorium** users can run the separate `escriptorium-heocr` worker to create a Hebrew transcription layer from page images, using existing line masks where available.

- **Keep split form rows together across pages.** With `--join-tables`, a question, answer or note
  can continue in the same column of the next page. Small three-column scans batch number checks
  when the time limit allows it.

- **Speed up scans read with a time limit.** Small ruled tables and groups of numbers on text
  pages share OCR processes when at least 30 seconds remain. A failed batch still falls back to
  individual readings.

- **Search Hebrew scans in Paperless-ngx.** The OCRmyPDF integration now includes a Docker Compose example that runs HeOCR locally and preserves the worker’s barcode dependencies.

- **Recover split words in Hebrew scan headings.** When two other lines on the same page confirm the full phrase in both readers, OCR can restore a heading’s last word from two uncertain fragments. Each correction is logged and can be disabled with `--no-repairs`.

- **Install Hebrew OCR plugins with pip.** The OCRmyPDF and Docling integrations have separate PyPI release workflows and installation instructions.

- **Recover missing list numbers on Hebrew scans.** When a period confuses the number reader, OCR can now check the digit separately at two sizes. The digit must agree with the page reader and fit the surrounding list.

- **Restore missing closing quotes on Hebrew scans.** When a quoted phrase sits inside parentheses, OCR now checks the ink at both ends before restoring a missing closing quote. The repair preserves the opening quote’s form and can be disabled with `--no-repairs`.

- **Respect OCRmyPDF page timeouts.** The Hebrew plugin now isolates offline settings per page, honors local model paths, separates words in hOCR and improves bounding boxes for pointed and mixed-direction text.

- **Distinguish ה from ח on Hebrew scans.** When the page and line readers disagree, OCR now checks the gap above the left stroke before restoring ה. The change is logged and can be disabled with `--no-repairs`.

- **Recover punctuation around contact details on Hebrew scans.** OCR checks the printed separators before restoring a field divider or joining a split web address. It preserves the spelling of the address and logs the repair. Use `--no-repairs` to keep the original reading.

- **Search Hebrew text in Immich photos.** An experimental local CPU proxy supplies OCR text and overlay boxes while Immich's stock service handles other machine learning tasks. The integration includes a Docker Compose demo.

- **Keep a colon with its Hebrew label on scans.** When the line reader separates a colon, OCR checks the page reading and the positions of both printed dots before removing the space. The repair is logged and can be disabled with `--no-repairs`.

- **Keep Latin phrases in parentheses readable on Hebrew scans.** OCR checks the printed marks before repairing a bracket across a line break or restoring a sentence stop. The words stay on their original lines. Use `--no-repairs` to keep the initial reading.

- **Preserve reading order in two-column Hebrew scans.** HeOCR now finishes the preceding left column before a split section heading and keeps tightly spaced prose from being mistaken for a table.

- **Recover printed full stops on Hebrew scans.** OCR checks the ink and rereads the crop before adding a period to a separately detected list number or correcting a comma at the end of a paragraph. Use `--no-repairs` to keep the initial reading.

- **Finish both Hebrew columns before the next heading.** In two-column scans, HeOCR now keeps a short left-column continuation with its section when the reading order would otherwise move it past a centred heading.

- **Recover printed capitals in email domains on Hebrew scans.** When the line reader gives mixed case, OCR can restore one or two capitals if the page and a fresh crop agree on the complete address. The part before `@` stays unchanged. Use `--no-repairs` to keep the original reading.

- **Read the recipient first in Hebrew letterheads.** When the scan reading-order network groups two dates on the left with a salutation and recipient on the right, OCR now reads the right column first. Each line keeps its original text and box.

- **Recover wide letters in small Hebrew scan headings.** OCR checks the shape of a disputed ו or נ against other letters in the heading and a larger copy of the phrase on the same page before restoring ר or כ. Use `--no-repairs` to retain the original reading.

- **Keep an omitted line of pointed Hebrew verse.** When the alternate OCR reading places a line between two matching lines, it is kept. The page still warns about unread ink.

- **Keep a printed space before a colon on Hebrew scans.** When a label and number occupy a line together, OCR checks the two printed dots and the gaps on both sides before restoring the space. The number stays unchanged. Use `--no-repairs` to keep the line reader’s spacing.

- **Keep decorative marks out of Hebrew scan headings.** HeOCR now checks the ink when a large mark beside a two-line heading reads as two uncertain digits. The block records the original reading. Use `--no-repairs` to keep it in the text.

- **Recover commas on underlined Hebrew scan lines.** HeOCR can correct an uncertain period when the printed mark matches another comma above the same underline. The block records the repair. Use `--no-repairs` to keep the original reading.

- **Keep stamp borders out of the text on Hebrew scans.** HeOCR checks a stray 1 against the original scan when removing pale ink breaks a frame into fragments. The block records the correction. Use `--no-repairs` to keep the original reading.

- **Recover fragmented Hebrew headings in small, wide print.** HeOCR retries a weak opening line when the scan shows fewer words than OCR found. Both adjusted crops must agree with each other and the printed spacing. Use `--no-repairs` to keep the original reading.

- **Read handwriting between notebook rules.** Plain Hebrew OCR and the opt-in `--hw-nc` reader now check full ruled pages for handwriting before wide gaps can turn notes into table cells.

- **Better crops for short handwritten lines.** With `--hw-page-path kraken-own`, HeOCR uses nearby baselines to keep adjacent notes apart and recover strokes clipped above a detected line. Reading order stays the same.

- Scanned Hebrew tables now distinguish a clipped final nun from an adjacent vav when the last stroke extends below the word to the cell edge.

## 0.4.17

- **Table cells use the table reader by default.** The cells of eligible modern ruled tables, row tables and dense
  numeric sheets are now read by heocr-reader-table v1.0. Text outside tables keeps the page reader. On first use
  the 16.9 MB model is downloaded at a pinned revision, and its size and SHA-256 are checked before it is cached. The
  request carries no document content or paths. Prefetch it with `heocr --download-model heocr-reader-table-v1.0` or
  `--download-model auto`, or set `HF_HUB_OFFLINE=1` to prevent the download. A missing or invalid file leaves the
  page reader in place. See #633.

- **Pointed reader v1.1.** `heocr --download-model pointed` and `--download-model auto` now fetch
  heocr-reader-pointed v1.1. An installed v1.1 is preferred over v1.0, and an existing v1.0 install keeps working
  offline. An explicit v1.0 request still fetches v1.0. Documents record the version that ran. See #631 and #632.

- **Handwriting word prior from public-domain and CC0 text.** The handwriting decoder's word prior now comes from
  word counts of public-domain and CC0 Hebrew texts (HeOCR/htext-cc0, TRAIN only) instead of the texts of its
  training lines. The network and the character model are unchanged. See #628.

- **Word headings keep their level after a manual page break.** If a heading or list item starts with a page break, its number now appears with the text. A note reference immediately before a break stays on the preceding page. See #627.

- **Paragraphs across columns.** The paragraph view put an empty line between two columns wherever it did not join
  them, even mid-sentence. It now leaves none when the column's last line ends no sentence and the next column starts
  with no first-line indent, or, where paragraphs are indented, when that last line runs to the edge. A column's last
  line that stops short only because the next column's first word did not fit counts as full. On a one-page PDF a
  lone page number in the top or bottom band is page furniture, so it no longer sits between a column and the next.
  Within a column, fewer paragraphs are cut: points and accents (niqqud) no longer count as letters when line sizes
  are compared; a line that starts with a dash or a number only because the text wrapped there is not a list item;
  two full lines that each end a sentence, or two long lines that start with one word, are no longer taken for
  entries without a third; and a line's size is raised to its column's usual one only in a column of at least three
  long lines.

- **Fewer paragraphs cut in two on scanned pages.** A printed line with no tall or deep letter gets a lower box from
  OCR, and the paragraph view measured it by its own box: its letters looked spread apart and the next line too far
  below, so the paragraph was cut there. A line's size is now at least 0.8 of its column's usual one, and letter
  spacing is measured in that usual size.

- **PDF text layers: a first-line indent starts a paragraph.** The PDF reader started a new block only at a wider
  gap, so paragraphs set apart by an indent alone stayed in one block. A line set in by an indent now starts a block
  when it runs to the far edge, the next line returns to the start edge, and the line before ends a sentence short of
  the far edge. Lists with run-over lines, quotes, verse and centred lines are not split.

- **Paragraphs in born-digital PDFs.** The text, Markdown and Word views now regroup the lines of a PDF's text
  layer into paragraphs, as they already did for OCR text. The PDF reader starts a new block only at a wider gap, so
  a column whose paragraphs are set apart by a first-line indent alone came out as one run of printed lines with no
  paragraph breaks, in two-column pages as in one. The record is unchanged; `--no-join-paragraphs` keeps every line
  as read.

- **Known printed forms: field locations are checked by default when you supply a catalog.** With a local
  reference catalog (`--form-templates`, `HEOCR_FORM_TEMPLATES` or `form_templates=`), each image or scanned page
  is matched against the templates, in four orientations and allowing for perspective. Ambiguous matches are
  rejected. Each matched field is then checked for visibility and obstruction. Results go to
  `pages[].signals.form_registration`. OCR stays authoritative for the text, and no values are copied from a
  template. Without a catalog nothing runs, and nothing is looked up remotely. Use `--no-form-acceptance` or
  `form_acceptance=False` to bypass a configured catalog. See #620.

- **Short ruled fields inside a broad table detection are kept.** A scan-table detection that took in a much
  shorter ruled field could discard that field's grid before OCR. This changed the reading of some scanned forms in
  0.4.16. Such a field now keeps its existing grid reading, and other detections on the page still run. Defaults and
  opt-outs are unchanged. See #621.

## 0.4.16

- **Reading order for notes and sidebars is on by default.** A detached footnote can follow the section
  that cites it. A display sidebar with a heading above the main article can come first. This moves complete
  blocks and leaves their text and coordinates intact. Use `--no-ocr-note-order` or `ocr_note_order=False`
  to keep the earlier order. See #614.

- **Automatic single-line handwriting is opt-in.** Use `--hw-auto-line` on a mix of line images and pages
  to try the configured handwriting reader on eligible single-frame images. See #585.

- **Non-commercial handwriting reader.** Download `heocr-reader-handwriting-nc` explicitly and select
  `--hw-nc`, or supply a local bundle with `--hw-nc-bundle DIR`. The weights are licensed CC BY-NC-SA 4.0
  and are excluded from the default install. Use `--hw-nc-line` for a known single line and
  `--hw-nc-half-char-lm` to halve the character language model weight. See #581, #584 and #588.

- **Daily upgrade notice.** CLI and Python users can see an upgrade hint on standard error. The check
  makes at most one anonymous request per day to GitHub for the latest release. It sends no document data
  and fails silently offline. Set `HEOCR_NO_UPDATE_CHECK=1` to disable it. See #610.

- **Tables on scans with an open frame or partial rules (on by default with OCR; `--no-ocr-scan-tables` turns it off).** A small detector that
  comes with heocr (`scan_tables.onnx`, heocr-scan-table-detector v1.3, 258 kB, int8, Apache-2.0) finds each table on
  a scanned page, also where the search for ruled grids finds none or only the inner cells of an open frame. Its
  grid is made from the page's OCR words: columns from vertical rules or from the gaps between words, rows from
  horizontal rules and from the gaps between lines. The tables are flagged `scan_table_detected`, carry
  `checks.scan_table.score`, and their cells have boxes, so `--join-tables` joins a table that goes on over the next
  page by its columns. Where heocr's rules join nothing, the detector's link head joins two such tables at the foot
  of one page and the head of the next when it is sure (`basis: scan_link`, `checks.scan_table.link_logit`).
  Pages are flagged `scan_tables_found`, or `scan_tables_unavailable` when the model file is missing. On scanned pages
  where the detector finds a table, default output changes: such tables now come out as tables, and the record's
  `options.ocr.scan_tables` is true. Changelog entries now go in `changelog.d/` fragments (`scripts/collect_changelog.py`).

- **A scan-table join the link head rules out is undone (`--ocr-scan-tables` with `--join-tables`).** Where heocr's
  rules join two scan tables on adjacent pages and the detector's link head is sure they are two tables (logit −12 or
  less), the join is undone; `checks.scan_table.rule_join_vetoed` names the rules' basis.

- **Read handwritten responses on ruled worksheets.** Use `--hw-page-path ruled` to straighten response bands and mark the rest of the page unread. The optional `--hw-page-mode confident` lets confident handwriting readings replace strong print. Both options are off by default.

- **DOCX files with explicit page breaks now serialize to JSON.** Each block's page index points to a page
  record, including across blank pages. The `explicit_page_breaks` flag marks this logical pagination.
  Width and height are zero because the reader does not lay out the document. Files without explicit
  breaks keep their existing unpaginated output.

- **Straighten bent sheets before handwriting line detection.** Add `--hw-page-rectify` to a handwriting page path. Returned line boxes stay in the original page coordinates. Off by default.

- **Dense numeric tables are recognized automatically.** The reader checks likely table scans
  at four rotations, fits columns and reading direction with a bundled classifier, and groups
  merged titles and ruled headers. No TableFormer setup is required. Check numeric addresses
  against the scan. Use `--no-ocr-numeric-headers` to skip header grouping or
  `--no-ocr-numeric-grid` to skip the numeric path. Local lattice overrides still require a digest.

- **Protect printed and coded pages during handwriting routing.** The opt-in `--hw-page-mode guarded` checks the whole page for codes, requires weak print and checks handwriting confidence before replacing ordinary OCR.

- **Compare ruled handwriting with print by default.** Ordinary Hebrew OCR can select the bundled handwriting reader when handwritten responses are more convincing. Winning pages flag untranscribed prompts. Use `--no-hw-auto-page` to opt out. ZXing-C++ checks pages for codes offline.

- **Public Tesseract runner hook.** Embedding applications can use
  `heocr.ocr.tesseract.set_runner` to wrap local discovery and recognition calls,
  delegate to the previous runner, and restore the default. The stock subprocess
  behavior, command layout and document record are unchanged. See #409.

- **Tesseract models are staged once, not copied to a temporary folder on every call.** A model given by name or path
  (the default `heocr-tess-modern-v1.0` included) runs from a tessdata folder of its own. Each call made a new
  `heocr-tessdata-*` folder in the system's temporary folder, removed only when the process ended, so a long-running
  process kept every copy, and a killed or timed-out one (`--time-limit` workers included) never removed them: on a
  busy machine thousands of folders, tens of GB. That folder is now made once per model and reused by every call and
  process: in `~/.cache/heocr/tessdata/` (`$XDG_CACHE_HOME/heocr/tessdata/`; `%LOCALAPPDATA%\heocr\tessdata\` on
  Windows), or the folder named by the new `HEOCR_TESSDATA_CACHE`. Each entry is named by the model's SHA-256, is built
  aside and renamed into place, and is checked before use and rebuilt if damaged. Only when that folder cannot be
  made or written does a call stage a temporary copy as before, removed when the read ends. Old `heocr-tessdata-*`
  folders left in the temporary folder are no longer used and can be deleted.
- **The rest of a partially layered scan is read once, and blacked-out fields are not read as text.** When a
  PDF draws its scanned page twice (a sharp scan over a coarse copy, as some compressed PDFs do), the reading of the
  scan's rest around a partial OCR layer (0.4.15, flag `layer_scan_rest_read`) read the same pixels once per
  copy, and every block it found came out twice, same box and same text. An image drawn over the scan was also
  read twice: with the rest of the scan, and again on its own, cut at its edge. Each part of the scan is now read
  once, and a block that would repeat one of the page's blocks in the same box with the same text is dropped; the
  same text elsewhere on the page stays. A flat, dark filled box on paper in that rest (a field blacked out on the
  scan) was read as a symbol or two; it is now left out of the reading, and the page is flagged `redaction_box`
  (`coverage.redaction_boxes` counts them). Such a box counts as covered in the check of the ink left outside every
  line, so a page whose layer lacks nothing else is no longer flagged `ocr_short_for_ink`. Dark bars with text on
  them, thick rules and pictures are read as before. Pages read this way also take less time: one page reading
  fewer per extra copy of the scan, and none for a rest that is only blacked-out boxes.
- **A second light form on a scan under an OCR layer is read as a table even where its column lines stop short of its
  top ruling.** On a page whose second form (question | answer | comment) repeated the columns of a form found above
  it, in very light lines, with its column lines ending a few points under its top ruling and its row lines short of
  its sides, that form's rows came out as loose text: no closed grid was found. When the page's lightest grids are
  looked for again at the columns of a grid already found, a column line at one of those columns now runs on to the
  ruling it stops short of, when that ruling is less than 6 pt away (rulings closer than that are one line). Lines
  further off, and pages with no grid found to take the columns from, are read as before.
- **A space the print has between two words of a table cell is kept, even where the OCR layer lost it.** On a scanned
  form under someone's OCR text layer, a short answer of three words could come out with two of them glued
  ("<w1> <w2w3>", or "<w1w2> <w3>"): the layer's text had no space there and its letter boxes touched, though the
  image shows one. A cell's line is now checked against the ink across it: when its blanks as wide as a word space (a
  quarter of the letter height, twice the usual blank between letters) fall one on each of the layer's word breaks
  and the rest each on a boundary inside a layer word, within about half a letter of it, a space is put there. A
  layer that matches its print, a number's digits, and a line whose blanks do not pair off with its words are read as
  before. The table is flagged `table_layer_words_placed_by_image`.
- **A sentence just above an unruled table stays a paragraph.** Since 0.4.14 a table read in pieces takes the lines of
  column names above it as its first rows; a line of prose whose last word happened to stand over another column was
  taken too, as a row cut in two at a word gap. A line now joins the table only where its words pass from one cell to
  the next across a gap clearly wider than the page's word gaps (twice the median); a line parted only by word gaps is
  prose and keeps its paragraph.
- **A PPTX record now carries its slide inventory.** `pages` was empty and `document.page_count`
  absent, so a deck ending in a blank slide looked like the same deck without it. Every slide read
  now has a `pages` entry with the slide size (blank, hidden and missing slides included, the
  latter two unread), and `page_count` is the length of the presentation's slide list.
- **`--join-tables` links a page-bottom heading only on evidence** (`heading_continuation`). In form-like reports
  (numbered topics, each with question / answer rows) most of its links joined separate units: a short answer
  under a subheading linked to the next page's "Topic 16: …" heading, the last entry of a table of contents to
  the first topic, and a question cut by the page break to its own rest. The page-bottom line must now be set off
  from what is above it by more than a list's lines or a form's rows are (2.75 of its line heights), on a page that
  is not a table of contents (dot leaders, or a single column of short titles); the next page's first block must not
  open a section of its own (a heading, "Topic 3:", "3.", "3)", "2.1") and must not stand beside another block, as
  a table row's cells do. Fewer links are made: a missed link is better than a wrong one. Table continuations are
  unchanged; a ruled table row cut by the page break is joined as a table (`basis: "columns"`), never as a heading.

## 0.4.15 (2026-12-14)

- **The old-print Tesseract model is retrained too: `heocr-tess-oldprint` v1.2** (`sha256:a60a51ca…`, bundled as
  before), with the same cleaning as the literature model: no line cut from the Rivok benchmark's pages,
  and none from the book whose public-domain status in Israel could not be confirmed; removed lines were replaced from
  the same public sources. The model ID is `heocr-tess-oldprint-v1.2`; `old-print` and the former IDs still work. No
  Zenodo DOI yet.
- **A DOCX round trip keeps explicit page breaks.** A `w:br w:type="page"` (or `w:pageBreakBefore`) was read as a
  plain line break, so the paragraphs after it carried no page and the Word export lost the break without a word.
  The blocks after an explicit break now carry their page, the text shows the form feed between the pages, and the
  export writes the break back. A document with no explicit break still carries no page: where Word's own flow
  breaks is not calculated.
- **The literature Tesseract model is retrained: `heocr-tess-literature` v1.1** (`sha256:bd371300…`, bundled in the
  wheel as before). It was retrained after every training line cut from the scanned pages of the Rivok benchmark was
  removed, and lines from one book whose public-domain status in Israel could not be confirmed with them; the removed
  lines were replaced from the same public sources. The model ID is `heocr-tess-literature-v1.1`; the print-kind name
  (`modern-literature`) and the former ID still work. This version has no Zenodo DOI yet. See the model card on
  Hugging Face. The pointed model stays `heocr-tess-pointed` v1.0 (`sha256:55440680…`), as in 0.4.14: its retrain
  read pointed print worse than 0.4.13 in the release's held-out check, so it is not shipped.
- **Forced handwriting mode no longer falls back to Tesseract in silence** (`--handwriting-mode force`,
  `HandwritingConfig(mode="force")`). On a whole handwritten page the segmenter finds dozens of lines, and one that
  read as nothing (a rule, a stain, a margin mark) voided the whole page (`handwriting_incomplete`), which print OCR
  then read. In force mode such lines are now left out and counted (page flag `handwriting_lines_unread`). A page the
  handwriting route cannot read at all is reported unread with the route's status (`unread` reason and document
  flag `handwriting_forced_unread`), never read by print OCR; the command says so on stderr and exits with 1.
  Automatic mode is unchanged: a doubtful page keeps its ordinary OCR.
- **Handwritten pages can be routed to the line-by-line path automatically (opt-in, off by default).** With
  `--hw-page-mode auto` and our own segmenter (`kraken-own` or `heocr`), every page is read as before; a page the
  geometry gate finds handwritten and whose print reading is weak (no text, ink outside its lines, or Tesseract
  confidence under 50) is read again line by line, and that reading replaces it when a line reads. Printed pages keep
  the ordinary pipeline. `signals.hw_page_auto` records each decision. Kraken's blla is never used this way.
- **Whole handwritten pages can be read line by line (experimental, opt-in).** `--hw-page-path kraken-blla` (or
  `handwriting=HandwritingPageConfig("kraken-blla")`) finds the lines of an image-only page with Kraken's blla
  segmenter (the `handwriting` extra; a probe option only, never a default or used by automatic mode, as its weights
  were trained on data that include a non-commercial set) and reads each with the bundled handwriting line reader, cut as its training
  lines were cut; `--hw-page-path kraken-own --hw-page-segmenter MODEL.safetensors --hw-page-segmenter-sha256 HEX`
  runs the same Kraken path with a segmentation model of our own (checked against its pin before loading), and
  `--hw-page-path heocr` takes a pinned ONNX segmenter (provisional). The page's
  `signals.handwriting_page` counts the lines found and read. It behaves as forced handwriting does: a line read as
  nothing is left out and counted, and in force mode a page with no line read is left unread, never read by print OCR.
  Nothing changes by default.
- **The command line reads several files in one call.** `heocr a.png b.png c.pdf -o out/` writes one result per
  input into the folder (`out/a.txt`, `out/b.txt`, `out/c.txt`; the suffix follows `-f`). One file behaves exactly
  as before. A file that fails is reported and the rest still read; the exit status is then 1.
- **An XLSX timestamp keeps its fractional seconds.** A cell formatted `yyyy-mm-dd hh:mm:ss.000` holding
  `11:47:53.527` came out as `11:47:54.000`: the serial was rounded to a whole second and the fraction printed as
  zeros. The fraction now shows as stored, rounded to the digits the format asks for; a format without a fraction
  still rounds to the nearest second.
- **With `--join-tables`, a table cut by the page's bottom margin is joined even when its next part opens with a row
  of words alone.** Such a row (a question, its answer and a comment, all filled in) looked like a new header, so the
  parts were kept apart. When the first part runs into the bottom margin, the row now goes on with it if it repeats a
  value the first part holds in the same column, such as a yes or no answer: `basis` is `page_bottom` in
  `checks.table_continuation`. A table ending mid-page, other columns or a header of labels the first part never held
  still keep the parts apart.
- **With `--join-tables`, a heading at the very bottom of a page is linked to the paragraph that opens the next page.**
  Both blocks get `checks.heading_continuation` (`group`, `part`) and the flag `heading_continuation`, in the style of a
  table continuation; their text and place are unchanged. A heading mid-page, a heading with text below it, or a next
  page that does not open with a paragraph get no link. Without `--join-tables` nothing changes.
- **A short answer in a scanned question / answer form stays whole in its answer cell.** On a scan whose text layer is
  someone else's OCR, that OCR can put a word some points off where it is printed: the first word of a three-word answer
  landed in the question's cell, and a question's first word fell just past the table's side and came out as a line of
  its own. Each layer word in a table found in the page image is now checked against the image: a word
  over blank paper goes to the cell where its print is, the ink no other layer word covers. Comments stay in their own
  column, and words over their print are placed as before. Such a table is flagged `table_layer_words_placed_by_image`.
  The layer's own missing spaces are not restored.
- **A ruled table of one row on a scan is a table.** A ruling found in a page image is at least 40 pt long, so that
  letters' strokes are not taken for rulings; the upright lines of a table shorter than that, such as one row under a
  heading or the last row of a table carried over to the top of the next page, were never found, and its cells came out
  as loose lines. Such an upright line now counts where it runs from one long horizontal ruling to the next, for a
  closed grid of two columns or more that no taller table already holds. The grid is flagged `table_short_grid`. This
  applies to scans and to scans under someone else's OCR layer, light-ruled forms included; PDFs that draw their
  rulings as paths found such tables already. Text between two rules with no upright line, a box of one cell and short
  lines side by side stay text.
- **A PDF page whose OCR text layer covers only part of its scan is read in full by default.** When a page's invisible
  text layer is short for the ink of the scanned image behind it (flag `ocr_short_for_ink`), heocr used to read only
  separate missing rows, one at a time, so a table, its amounts and text beside a drawing were lost unless you passed
  `force_ocr=True`. Now the rest of the scan is read as an image region, with the layer's lines and the rows already
  recovered masked out: ruled tables cell by cell, the other text once (flag `layer_scan_rest_read`). The layer's own
  text is kept as it was, and the new blocks take their places in the page's reading order, so a footer from the layer
  comes after the body. The warning stays only when ink is still left outside every line
  (`layer_scan_ink_outside_after_ocr` in the page's coverage). Pages whose layer covers its scan, and born-digital
  pages, are read as before.
- **A row on a scan under an OCR text layer that is not read with confidence is reported, not dropped.** On a page
  whose OCR layer lacks some of its scan's rows, a short word (a yes or no beside its question) or light text on a dark
  heading bar that no confident line read confirmed was left out with no trace. Its text still stays out, and now it
  has an `unread` entry of its own, `layer_scan_line_unconfirmed` (`scope` `line`, with its box), and the page's
  status is `partial`, unless the reading of the rest of the scan covers it. It is not counted as lost body ink: the
  page gets no `ocr_short_for_ink` for it.

## 0.4.14 (2026-12-13)

- **The old-print, literature and pointed Tesseract models are in the release wheel, so a fresh install reads those kinds of
  print with them.** `heocr-tess-oldprint` v1.1, `heocr-tess-literature` v1.0 and `heocr-tess-pointed` v1.0 (5.7 MB
  each, about 2.7 MB compressed) ship in `heocr/models_data/` with the default recognizer, pinned by the same SHA-256.
  Before, they were downloads, and without them heocr read old print with the modern model: the line-crop choice of
  print model, the pointed switch and `--ocr-model auto` or a named print kind now need no download. The wheel grows
  from about 89 MB to about 97 MB. `heocr --download-model old-print` (or `modern-literature`, `pointed`) still copies
  a kind's files into the cache; pointed print's own line reader stays a download.
- **The default model reads a one-line image with the modern model alone, as 0.4.13 did.** Once the other kinds' models
  were bundled, the default's line-crop route read such images with all four and kept the best-scoring one; handwritten
  lines lost characters that way. Pages are routed as before, and `ocr_model="auto"` still reads a line with every kind;
  the route record lists the kinds not read (`probe_skipped`).
  So the bundled print models do not change how the default model reads a one-line image (a single line of Rashi
  script, for instance): it reads it as 0.4.13 did. A page, `ocr_model="auto"` or a named print kind uses them.
- **The release build fails if the wheel or the sdist is over 98 MB** (`scripts/check_dist_size.py`), before any
  upload. PyPI refuses files over 100 MiB, so the next bundled model is a decision, not a failed release.
- **`heocr -` reads a document from standard input.** The bytes are sniffed for their format as a file's are, under the
  same size limit; output options are unchanged. A file literally named `-` is `./-`. The offline hybrid cost estimate
  reads standard input too.
- **A table read in pieces keeps its column names.** On a photographed page, names set close together over an unruled
  table were read as one line across its columns, too many words for a row of cells, so they came out as a paragraph
  above the table. A line just above such a table whose words each stand over one of its columns (a wrapped name on the
  line below joins its cell) is now the table's first row, flagged `wrapped_table_headings` as on scans; a line with
  figures in its cells joins it as a body row. Titles and prose, whose words run over two columns, stay above it.
- **An unruled table survives a row read across two of its columns.** On a photographed page, where the cells of an
  unruled table are read as separate pieces, one piece that runs over a gap between columns (amounts set close in one row)
  used to hide that gap for the whole table, and the table fell apart into short pieces with rows left as paragraphs. A
  gap that all but a few rows keep open is now a column gap all the same, and such a piece is cut there, between its words.
  Tables built before are unchanged.
- **A scan whose print is pale all over is read, not skipped as blank.** A faded or unevenly lit scan, with print a few
  grey levels under its paper, had no pixel dark enough for the ink test and no mark dark enough for the page-number test,
  so it was reported `ocr_skipped_no_ink` and nothing was read. Such a page is now measured again with the paper's light
  taken out place by place; when that shows a page of letters, it is read from that evened copy, flagged
  `ocr_faded_print_evened`. Grain and graded paper show no letters and stay unread. A pale page that does show a few
  marks is read as it is first; when that reading has no table, the page is read again evened, and the second reading is
  kept only if it finds one (a grid that wear left too faint). Other pages are unchanged. Cost: only those pale pages
  with no table are read twice (2–3× their reading time); on a set of rendered table scans with wear, about 20% more
  time in all. A page that was skipped as blank now takes as long as any page to read.
- **Pointed print has its own line reader, `heocr-reader-pointed` v1.0.** It continues `heocr-reader-print` v1.1 on
  pointed lines and is told each line's print convention (modern, biblical or liturgical; biblical and liturgical lines
  are told by their accent marks unless the convention is named). `heocr --download-model pointed` fetches it with the
  pointed Tesseract model (17.9 MB, `sha256:6c9e37bd…`, HF `HeOCR/heocr-reader-pointed@d3434bc4`). Without it pointed
  print is read by the print reader as before, flagged `pointed_line_reader_unavailable`.
- **An image that names no resolution but has the shape of a sheet of paper is read at that sheet's resolution.** A
  PNG, TIFF or JPEG with no DPI, shaped like an A4 or Letter page (within 2%), is taken to be that page: a 1240×1754
  image is A4 at 150 dpi, not a third of A4 at the assumed 300. Its text sizes, ruled cells and tables are then measured
  in the right points. The page keeps `dpi_assumed` and adds `dpi_from_paper_size`; `signals.dpi` gives the value.
  Other images are still read at 300 dpi.
- **Markdown tables keep a cell under a row span in its own column.** A cell that spans rows used to leave the rows
  below it one cell short, so their cells moved one column over. The Markdown view now repeats the grid that the Word
  and HTML exports use (`table_grid`), with the spanned places left empty.
- **On a CUDA GPU with its models already installed, the VLM table reader runs by itself on pages with a table.** The
  default reading (`vlm="auto"` in `extract`, the command line without `--vlm-*` options) now reads again, with the
  heavy or light VLM mode, only the pages on which heocr found a table, and only when a CUDA GPU with enough memory
  (78 GiB heavy, 22 GiB light), the mode's packages and its pinned models are all already on the machine; nothing
  is downloaded or merged for it. On CPUs and Apple's MPS nothing changes. `--no-vlm`, `vlm=None` or `HEOCR_VLM=off`
  turns it off. See the guide, "Whole-page VLM reading".
- **The package carries a `py.typed` marker**, so type checkers use heocr's annotations.

## 0.4.13 (2026-12-12)

- **Scanned PDF pages whose OCR text layer holds only a header no longer lose their body text.** On a page with an
  OCR text layer over its scan, heocr also reads the scan rows that the layer misses. Two kinds of row were skipped:
  white text on a solid coloured bar (a section heading) and a one-word answer such as a yes beside its question. A
  page whose layer held only a running header and a page number therefore came out with its body missing. Both kinds
  are now read, inverted for a bar, and come out in page order. A row that does not read confidently is still left out,
  and adds no flag. (#532)
- **The phone profile warns when it reads with the default model instead of its own.** When `profile="phone-specialist"`
  finds its model `heocr_modern_v1` missing and falls back to Modern Documents, `heocr.extract` now raises a
  `RuntimeWarning` that names the missing model and the command that installs it. The command line already printed
  it. The output and the
  `phone_model_fallback` flag are unchanged. (#533)
- **Three published Tesseract models moved to `heocr-tess-<domain>` repositories, and are public.** `heocr_modern_v1` is at `HeOCR/heocr-tess-phone` (the phone profile's model), `heocr_oldprint_v1` at `HeOCR/heocr-tess-oldprint-r7` and `heocr_r8b` at `HeOCR/heocr-tess-oldprint-r8b`. Their sha256 pins are unchanged, and the old addresses redirect. `heocr --download-model` no longer answers 401 for them. (#534)

## 0.4.12 (2026-12-12)

- **Hebrew PDF lines with a quoted Latin phrase before a bracket pair, or a number range beside one, read as drawn.** A Latin phrase with its closing quote and a bracket group after it (`"Gate 12" (Final)`, `“Track C” (03:24)`) keeps the group's brackets as drawn, numbers in the group included. A dash range left of a Latin bracket pair (`(Range C) 12–28`) stays one left-to-right run, with square brackets and numbers inside the pair too. A pair that LibreOffice names by one character (`]לוח Bridge A-2]`, `(Final(`) or by the mirrored ones is paired the way it is read.
- **The light VLM mode keeps heocr's page when the 8B reading leaves numbers out (router v03).** The 8B arm `v4` can end a long table cleanly and still drop rows. With `mode="light"`, heocr's page is now kept when it shows at least 20 numbers (two digits or more) and the model's reading has fewer than 0.9 times as many (`signals.vlm.reason`: `fewer_numbers`; `options.vlm.router`: `v03`). This keeps more table values at some cost in table structure; a measured figure will show both. The heavy mode (`v6-32b`) and arm `v5` keep the v02 router. The default reading, without the VLM pass, is unchanged.
- **Pointed print is read with the pointed model by default.** With the default model, a raster document whose first, middle and last pages show sustained vowel marks (a sample of up to nine lines a page, at least seven checked, five marked and a third marked) is read with `heocr-tess-pointed` and the print line reader, as `--ocr-model pointed` reads it, when that model is installed (`heocr --download-model pointed`). The sample now runs before the pages are read, and single-page images are sampled too. `options.ocr.model_route` records `reason: sustained_vowel_marks`, the requested default model and the sample's counts. Without the pointed model the record and the command line suggest it, as before. `--no-ocr-pointed` (`ocr_pointed=False`) keeps the default model. The sample reads at most three small previews and does not count against `time_limit` checks.

## 0.4.11 (2026-12-12)

- **Native PDF form fields are in the JSON record.** A fillable PDF form's text, checkbox, radio and dropdown values
  are now in a new `form_fields` array of the document JSON, each with its label, value, zero-based page index and
  field box (`heocr form.pdf -f json`). A checkbox's stored value wins over a stale drawn appearance, a radio group
  gives the box of the selected option, and a dropdown also gives `display_value` when its label differs from its
  stored value. On a flattened form, a value printed inside its own closed box is paired with its label when a colon
  or a row of aligned fields supports it. An XFA form is read from its static page content and any AcroForm widgets,
  and flagged `pdf_xfa_static_fallback`. PDFs without form fields are unchanged.
- **English lines with a Hebrew phrase in a Hebrew PDF run left to right when their end says so.** A line of English text that ends in a number and a full stop ("... at 10:26.", "... costs 84.90 ₪."), or that carries two such marks with Hebrew words nearly as long as its English ones, is a left-to-right line even when it stands alone on a page of a Hebrew document. It was read right to left and came out reversed. Hebrew lines that end in a number and a full stop are unchanged.
- **The opt-in heavy mode is the 32B table reader on vLLM; the 8B reader stays as the light mode.** `VlmConfig(base, adapter)` and `--vlm-base`/`--vlm-adapter` now read with heocr-vlm-documents v6 (arm `v6-32b`): Qwen3-VL-32B-Instruct (revision `0cfaf481`) with a HeOCR LoRA adapter (SHA-256 `fa1ccc7a…`), merged once into a bf16 copy that is kept on disk (keyed by the base revision and the adapter's SHA-256) and served with vLLM 0.11.0, pages in batches of 32. Greedy decoding, repetition penalty 1.05, at most 8,192 new tokens, stop only at the end token; the loop stop is a check on each finished reading, cut where the light mode would have stopped, then trimmed as before; router v02 as before. Accuracy is not measured on a held-out set yet (a registered test read on real scanned tables is pending). On one A100 80GB: 0.56–0.58 min/page, about $0.011–0.014 per page on community cloud and $0.020–0.022 on secure cloud, plus about 20–30 min of one-off start-up. Needs `heocr[heavy]` and one 80 GB CUDA GPU; without them `extract` raises `VlmUnavailable` before reading. The base may be a local snapshot or its pinned revision on Hugging Face (`hf://Qwen/Qwen3-VL-32B-Instruct@0cfaf481…`), checked file by file. The v6 adapter is published as `HeOCR/heocr-vlm-documents` (tag `v6.0`) after a memorization check, and its pinned commit is the heavy mode's default adapter. The GPU check reads the GPU's memory with `nvidia-smi`, so CUDA is not started before vLLM; scripts that call `extract` in heavy mode should still use an `if __name__ == "__main__":` guard. The light mode (`mode="light"`, `--vlm-mode light`) is the 8B arm `v4` on transformers, unchanged; `v5` stays available. New options: `--vlm-mode`, `--vlm-batch`, `--vlm-merged-dir`. The model card is in the guide.
- **Word tables expose their repeating headers.** The structured record counts the leading header rows declared in Word, including headers made of several rows.
- **Record:** Word and PowerPoint table cells expose generated list prefixes in `list_label_spans`. Structured readers can separate labels from paragraph text while keeping the visible cell reading intact.
- **Mixed Hebrew and Latin PDF text keeps brackets with their labels.** A parenthesized Latin label drawn in separate native runs keeps its position in the phrase when the text stream gives the reading order. Mixed-direction table cells use witnessed bracket glyphs when they complete a pair. When two tightly aligned Hebrew lines split a slash-delimited pair of Latin identifiers, the slash stays after the first identifier and the brackets enclose both.
- **Amounts in PDF tables keep their sign, currency and percent marks where they are drawn.** In a right-to-left
  table of a PDF with a text layer, the text map can move an amount's minus or plus sign, currency sign, percent or
  per-mille mark to the wrong side of the number. heocr now reads the order from the glyphs' positions when a single
  text object shows the whole amount with the same digits, separators and marks, in ruled, shaded and borderless
  tables; accounting brackets stay balanced. The cell keeps its original reading in `readings[]`, a corrected signed
  amount carries `normalized_number`, and the repairs are logged as `pdf_cell_sign_order` and
  `pdf_cell_amount_order` (off with `repairs=False`). Amounts already in the drawn order are unchanged.
- **Dates in PDF tables keep their drawn order.** A year-first date written with spaces around its separators (such
  as "2024 / 03 / 15") in a right-to-left table of a PDF could come out with its fields reversed. heocr restores the
  drawn order when one text object shows the same fields and separator and they form a valid calendar date, keeps
  the drawn spaces, and logs the change as `pdf_cell_date_order` (off with `repairs=False`). Compact dates and dates
  drawn in separate text objects are unchanged.
- **The phone profile works without the retired Modern v1 model.** `--profile phone-specialist` needed a local copy
  of the Modern v1 model, which can no longer be downloaded. It still uses verified local Modern v1 weights when they
  are installed; otherwise it reads with the pinned Modern Documents model, warns, and flags the document
  `phone_model_fallback`. `heocr --download-model phone-specialist` installs that model, and a request for the old
  model points to this command. If neither model is available, extraction stops with an error naming the install
  command.
- **Number warnings no longer turn off the line reader.** With `--ocr-flag-numbers` (`ocr_flag_numbers=True`) a
  scanned page was read without heocr's line reader and its usual line recovery, so the option meant to annotate
  numbers could change the text. The option now only adds its warnings; the text is read as without it.
- **Text rows in a PDF's backing image that its text layer misses are read.** On a PDF page whose kept text layer
  covers only part of the scanned image behind it, rows of text that show only in the image were reported unread.
  heocr now reads just those rows, one line at a time with the layer's text and rulings masked, and adds a row when
  the reading is confident and covers its band (flag `layer_scan_row_recovered`). The text layer's own lines are kept
  as they were, and blank regions are not read.
- **Line and word boundaries on modern Hebrew scans are checked against the ink.** Two rows read as one line are split
  when each has its own words and the gap between them is white or a thin rule; a line read as two fragments is
  rejoined when they share a baseline and the paragraph around them spans the join. A missing word space is restored,
  or a split word rejoined, when both recognizers agree on the letters and the word boxes match the ink. This runs on
  scans read with the bundled modern line reader; changes are logged as `ocr_scan_line_segments` and
  `ocr_scan_word_boundaries`, and `--no-repairs` turns it off. Where the evidence is unclear the reading is kept.
- **Clause numbers, dates and separators on modern Hebrew scans are confirmed on a close crop.** Where page OCR is in
  doubt about a clause marker, one character of a date, or a colon or slash between words, heocr rereads a tight crop
  and takes the new reading only when it matches the positioned OCR and the neighbouring words. A bare mark in the
  margin becomes a clause number only when there is ink there and Tesseract and the line reader read the same thing.
  At most eight crops are read per page. Accepted edits are logged as `ocr_admin_marks`; `--no-repairs` turns them
  off.
- **A clause number missed on a modern Hebrew scan is recovered from its neighbours.** When two nearby clause markers
  share a printed margin and a row between them has ink at that place but no number, heocr reads that spot on its own
  crop and inserts the number when Tesseract and the line reader agree on the digit and the words beside it. Under
  the same crop limit and repair record (`ocr_admin_marks`) as above; `--no-repairs` turns it off.
- **Administrative scans stay with the modern documents model.** A scanned form or official letter whose page holds
  repeated administrative fields (a date, a reference number, an amount), or such labels with numbered rows, could be
  routed to the old-print or literary model and read worse. When the models score close, these signals in up to 24
  already-read lines now keep the page on the modern documents model. Pages with sustained vowel points, and pages
  where a specialist model is clearly better, are routed as before.
- **A paragraph under a stamp is no longer given twice.** When the reading with the stamp's ink removed was sure but
  the page's first reading of the same paragraph was weak, both appeared, the second one out of reading order. The
  sure reading now replaces the weak one in place (block flag `ocr_stamp_text_reconciled`) when it covers the same
  rows, shares words and digits with it and is surer on every row. Distinct or ambiguous readings are kept as before.
- **Questions that wrap over several lines keep their answers in scanned form tables.** On a PDF of a scanned form
  with an OCR text layer, a grid with faint rulings beside a darker one was missed, and the first line of a question
  that wraps could be split off into its own row, away from its answer. heocr now looks once more for faint closed
  grids that match a grid it already found, and keeps a wrapped question's lines in one cell. A separate section
  label still gets its own row.
- **A form table row cut by a page break is kept as a table row.** On a scanned form PDF with a text layer, a single
  question-and-answer row between faint rules at the foot of a page, and its continuation at the head of the next
  page, were read as loose text. heocr now keeps them as table rows when the rules and columns agree with a grid on
  the page (flag `table_page_edge_fragment`); text after the closing rule flows as ordinary text. `join_tables`
  (`--join-tables`) links the two parts as one table.
- **Bracketed Latin references in Hebrew PDF lines keep their place.** In a right-to-left line of a PDF with a text
  layer, a reference number next to a Latin phrase in brackets could move inside the brackets, and nested or square
  bracket groups could come out broken. A reference number now stays outside the Latin phrase, digits inside the
  brackets stay with it, and balanced groups, nested ones included, keep their pairs. A compact identifier written
  without a space before its bracket is unchanged.
- **Numbers in PDFs saved by LibreOffice keep their digits.** LibreOffice can embed a font subset whose only character
  table is an old Macintosh one, whose slots name unrelated glyphs. heocr's check of digit glyphs read that table as
  evidence and could turn a correct number into other characters or leave its digits unread. Only Windows Unicode or
  symbol tables now count as evidence. PDFs whose fonts really contradict their text map are corrected as before.
- **A slash between two Hebrew words is no longer read as a final nun.** heocr's modern line reader could read a slash
  between two Hebrew words (as in "and/or") as the letter ן. The slash is restored when Tesseract confidently reads it
  in the same place, both neighbouring words agree exactly and the place is unique; the spacing around it is kept. An
  ordinary final nun is unchanged.
- **Clearly handwritten line crops with a middling print score go to the handwriting reader again.** Since 0.4.10 a
  one-line image that the router scores 0.5 or more kept its print reading. Between 0.5 and 0.7, a handwriting
  reading now replaces it when it reaches a confidence of 0.86 and wins the usual choice between the two readers.
  Weakly scored and unscored crops, crops scored 0.7 or more, and pointed print are read as before.
- **Opt-in print conventions for local line models.** A local line model built for print conventions (none ships with
  heocr) can be told whether a page is `biblical`, `liturgical` or `modern` print with `--crnn-convention` (Python
  `crnn_convention`). Without it, heocr infers the convention from cantillation marks and meteg in the first reading,
  or from the model's own visual cue if it has one. A first reading that found a cantillation mark or meteg the model
  cannot write is kept. The tag (or `auto`) is recorded in the document's CRNN options. Other models are unchanged.
- **Opt-in pointing prior for printed vowel points.** With `heocr[nakdan]` installed, `--nakdan-model` and
  `--nakdan-sha256` (Python `nakdan_model`, `nakdan_sha256`) add a local ONNX export of the CC BY 4.0
  DictaBERT-large-char-menaked pointing model to a print-convention line model. On lines that already show points it
  proposes vowel points, weighed against the line image; base letters, clear printed marks, meteg and rafe stay as
  read. `scripts/export_nakdan.py` builds the export from the pinned release with its attribution, and the document
  records its SHA-256. Off by default; it runs offline and slows the lines it reads.
- **Pointed text from the print line reader has its marks in standard order.** The bundled print line reader could
  write a dagesh before a vowel point on the same letter. Marks on each letter now come out in Unicode's canonical
  order, in the text, the word records and the alternatives, with each mark's confidence kept. The letters and points
  read are unchanged.

## 0.4.10 (2026-12-11)

- **A printed line read without a weak score keeps its reading.** As in 0.4.8.4, a line crop that the router does not score weak (0.5 or more, or no score) is no longer replaced by the handwriting reader; 0.4.10's limit was 0.7. On printed lines in languages and typefaces unlike the handwriting reader's training, such as Yiddish, it read more "words" than the line holds. Weakly read lines, lines with no text and line images read short go to it as before.
- **Printed lines read well keep their reading, and lines hidden by aged paper are read one by one.** Two cases where the handwriting pass made a print reading worse. A one-line image that the router scores as print read well (a line score of at least 0.7) is no longer replaced by the handwriting reader, which on rendered sans and serif fonts could read more "words" than the line holds. And when the print readers find no text at all in an image whose lines show once its paper is flattened (texture, stains or uneven light hide them from the page reader), each line is read on its own, by the surer of the print line reader and the handwriting reader (`ocr_line_bands`), instead of the whole image as one line, which lost all but one. On development renders of two- and three-line old documents this brings the error on such images from near-total to about 1%; handwritten one-line images (Pinkas development lines) read as before.
- **The bundled handwriting reader is heocr-reader-handwriting v1.2.** It continues v1.1 with 24,000 lines from HeOCR's third-generation handwriting generator (letter shapes repaired, strokes thinned to real pen widths, 3,200 styles) and 261 real modern handwritten lines. On development lines of one modern writer it got about half as many characters wrong as v1.1 (14.2% vs 29.9%); on the Pinkas development lines the two are level. Same input, decoder files and int8 MatMul quantisation; HF HeOCR/heocr-reader-handwriting@72cf80e9, sha 8edc4ffe…, 47,218,690 bytes.
- **The line reader of old, pointed and literary print is in the wheel.** `heocr-reader-print` v1.1 (16.6 MB) ships in the release wheel, so `--ocr-model old-print`, `modern-literature` and `pointed` read with it without a download, and `heocr --download-model old-print` (or `modern-literature`, `pointed`) now fetches only the kind's Tesseract model. v1.1 is an int8 copy of v1.0 (30.6 MB, weights in 16 bits): the weights of its matrix products are stored in 8 bits, one scale per output channel. On development panels it reads the same as v1.0 to within a few characters. HF `HeOCR/heocr-reader-print@b273382e`, sha256 `5575f751…`, 16,630,109 bytes. The release wheel grows to about 89 MB. An install from the GitHub repository still has no model files, and falls back as described below.
- **Typed quotes stay typed with the reader of older print.** The line reader of old, pointed and literary print learnt the Hebrew geresh and gershayim (׳ ״) from its training texts and wrote them where a modern font prints a typed `'` or `"` (צה"ל came out as צה״ל). Its line now takes the form Tesseract's reading of the line uses, when that reading uses one form only; a typed quote at a word's edge, a quotation mark, is never changed. On development lines in modern fonts that the router sends to the literary model this removed every such error; other panels were unchanged.
- **Old print reads better without the older-print reader.** When `heocr-reader-print` is not installed (an install from the GitHub repository), lines that the router sends to the old-print Tesseract model are now read by the bundled modern line reader where Tesseract is unsure, instead of by Tesseract alone (document flag `modern_line_reader_for_print`, beside `print_line_reader_unavailable`). On development lines of Rashi script it read fewer letters wrong; old-book crops, synthetic sentences, pointed and handwritten lines were unchanged. Literary and pointed print still use Tesseract alone without their reader.
- **Opt-in heavy mode: whole-page VLM reading behind heocr's own, for table structure.** On development table pages it rebuilds rows, columns and merged cells much more faithfully than heocr alone and reads cell values about as well, not better. Arm `v4` with the v02 router and no second reading is the chosen setting (the default). `extract(vlm=VlmConfig(base, adapter))` or `--vlm-base` and `--vlm-adapter` read every OCR page of a PDF or image file again with Qwen3-VL-8B and a pinned HeOCR adapter, and keep, per page, the model's reading or heocr's by the v02 router (heocr's page when the model wrote no table, or when its reading did not end cleanly and is under half of heocr's words). Greedy decoding with a loop stop; arms `v4` (default) and `v5` (row stop, and a second reading of pages that did not end cleanly) are pinned by adapter SHA-256. Needs `heocr[vlm]` and, in practice, a GPU; off by default, and pages with a text layer are never sent to the model.
- **A note number raised beside a year in a PDF stays a separate number.** In Hebrew text, a small raised note digit drawn as its own text object right before a four-digit year (1800–2199) was joined to it ("21987" for note 2 and 1987). It is now kept apart by a space when it is clearly smaller and raised above the year's digits. Other numbers are unchanged.
- **The handwriting reader's decoder files are in the package again.** The wheel and sdist ship `heocr_lines_handwriting.alphabet.json` and `.priors.json.gz`, which the handwriting reader needs; without them an installed heocr flagged `handwriting_reader_unavailable` and read handwritten lines with the print readers. `fetch_models.py --check-wheel/--check-sdist` and `package_smoke.py --require-models` now refuse a package without them.
- **Rows told apart only by shading are read as rows.** A PDF table whose columns and outer border are ruled but whose rows are set apart only by shaded cells or shaded rows, as word processors often draw them, was read with its rows merged. A shaded box whose left and right edges lie on the table's column lines now divides rows along its top and bottom edges. Shading off the columns (a highlight behind a line of text) draws no lines, as before.
- **Hidden PowerPoint slides are left out, as PowerPoint leaves them out.** A slide hidden in the presentation is no longer read into the output (PowerPoint leaves it out when it prints or exports). Each is one unread entry, `hidden_slide_not_read`, and the document is flagged `hidden_slides_not_read`. `pptx_hidden_slides=True` (`--pptx-hidden-slides`) reads them as before, flagged `hidden_slide`. Hidden shapes on a shown slide are read and flagged as before.
- **Handwritten lines go to the handwriting reader more often, and pointed print never does.** Every one-line image (a line-crop, or a page read as one line with less text than its ink holds and at least as wide as it is high) is now read by both the handwriting reader and the print line reader, and the surer reading of the line wins. When the print line reader gives no reading, the handwriting reading is kept when it is richer than the page reading, or, when it is not, only when it is sure. A page reading whose letters mostly carry points is pointed print and is never replaced: the handwriting reader writes no points. The page records the decision in `signals.handwriting_lines` and `signals.print_line`.
- **Two lines on aged paper are no longer read as one.** On a scan or render of an old document, texture, stains and uneven light can fill the whitespace between two faded lines, so the image's ink seemed to be one band and heocr read it as a single line: one line, or both, came out garbled or missing. heocr now also looks at the image with the paper flattened (each pixel against the brightest paper around it) and reads an image whose lines separate there as a page. Single lines, including lines on aged paper and loosely cropped lines, are unchanged.
- **Whole lines skipped on an image file are read.** On a scanned page in an image file (PNG, JPEG, TIFF, JP2; not a phone photo), Tesseract's layout can pass over whole lines, most often lines of pointed or cantillated print. heocr now searches such a page for lines of unread ink as it already did for scanned PDF pages, and a line that Tesseract reads with low confidence is still taken when heocr's line reader reads it surely. The page is flagged `ocr_pixel_lines_recovered`. Pages without skipped lines read as before.
- **Numbers in PDFs saved by Word 2007 and 2010 are read as the page shows them.** Word's "Save as PDF" writes a
  text map that decodes some digit glyphs as other digits (a "2012" on the page read as "1161"), and several glyphs as
  the same digit, so the layer's numbers were wrong while its words were right. heocr now checks each embedded
  TrueType font's own character map against the PDF's text map. In a font they contradict, each digit is read from
  the outline of the glyph drawn (`font_digit_glyphs`); a glyph that is no digit of the font, such as a slash the map
  decodes as 8, takes the character the font has for it. A glyph whose outline fits two digits is read with OCR on its
  number's own crop; once three readings agree on it, the document reuses that digit (`font_digits_by_ocr`). Digits
  neither settles stay unmapped, and the page is still read from its layer, so its words are unchanged. Pages carry
  the flag `font_digits_contradict_text_map`; `font_maps` counts each font's digits by layer digit and digit shown.
  Other PDFs are unchanged.
- **A repeated image in a PDF is given an earlier page's reading only where it shows the same thing.** heocr reads an
  image drawn on many pages (a letterhead, a logo, a slide background) once and copies that reading to the other pages.
  The copy went by the image's own bytes, so a page where something was drawn over the image, or the image was clipped
  differently, got text that page does not show. A copy is now made only when the region's ink, outside the page's own
  text-layer characters, matches the first page's; otherwise the region is read on its own page
  (``image_regions_repeat_differs`` in the page's coverage).
- **A number range with an en dash in a Hebrew line of a PDF is read in order.** PDF producers draw "2020–2025" in a
  right-to-left line as "2025–2020" (the Unicode bidirectional algorithm makes a dash between numbers take the line's
  direction); heocr kept the drawn order. In a line with Hebrew letters, outside Latin text, a single dash between two
  figures now takes the line's direction, and a hyphen, plus or minus sign between digits joins the number. Figures-only
  cells and Latin text are unchanged.
- **A better handwriting reader: heocr-reader-handwriting v1.1.** It replaces v1.0 in the wheel (Apache-2.0, int8
  ONNX, same size; same alphabet and decoder files). v1.1 continues v1.0's training with 64,000 lines of modern
  Hebrew handwriting drawn by HeOCR's own handwriting generator. The model card lists its training data; held-out
  figures are on the benchmarks page with this release.
- **A printed line is no longer handed to the handwriting reader.** A one-line image of print that the page reader could not read, such as a line of pointed print whose vowel marks keep it off the line-crop route, could be read by the handwriting reader and come out garbled. Before a handwriting reading is kept, heocr's print line reader now reads the image as one line too; its reading is kept when it is at least as sure as the handwriting reader's and richer than the page reader's. Blocks carry the flag `print_line_reader`; the page records the decision in `signals.print_line`. Handwritten lines, which the print line reader reads with low confidence or not at all, still go to the handwriting reader.
- **A loosely cropped line keeps to its own text.** A line image cut with room above and below it, as line datasets often are, holds most of the neighbouring lines' height at its edges. heocr took such a strip for a second line, read the image as a page and added the neighbours' words before and after the line. A strip at the top or bottom edge is now set aside when it is under nine tenths of the line's height (it was under two thirds) and holds under 0.40 of the ink; a second line of the image's own, as tall as the first or with as much ink, still counts.
- **A line cropped from a page is no longer taken for two lines because of its neighbour's cut edge.** A line crop often keeps a strip of the line above or below it: vowel points, descenders or ascenders cut by the crop. heocr counted that strip as a second line and read the crop as a page, which on pointed print lost or garbled the line. A strip that touches the top or bottom edge, is clearly shorter than the line and holds less ink is now set aside, and the band stops short of it. A second line of the image's own, as tall as the first or with as much ink, still counts.
- **A line image that single-line OCR cannot read goes to the line reader before the page reader.** When Tesseract found no single line in a one-line image (pointed print often), heocr read the image as a page, which splits or garbles a line. HeOCR's line reader now reads the line on its own first; it gives no reading below its own minimum confidence, and then the page reading follows as before. Blocks carry the flag `ocr_line_reader_only`. `--no-ocr-line-reader` keeps 0.4.8's behaviour.
- **Handwritten one-line images are read by a handwriting reader (from 0.4.8.4).** heocr bundles heocr-reader-handwriting v1.0 (Apache-2.0, 45 MB, int8). At default settings a one-line image is read by the print readers first. When they find no text in an image at least 2.5 times as wide as it is high, or read it as one line with a weak score, the handwriting reader reads the image again; its reading is kept when it holds more Hebrew words, or as many words and more letters. Blocks carry `tool: heocr-reader-handwriting v1.0` and the flag `handwriting_reader`; the page records the decision in `signals.handwriting_lines`. Opt out with `--no-handwriting-lines` or `handwriting_lines=False`.
- **Lines on speckled paper are no longer read as one line.** On aged paper, specks can fill the space between lines, so an image of two or three lines looked like a single line and was read as one. heocr now also looks at the image with isolated specks removed; when that shows separate lines and the space between them is no inkier than the margins, the image is read as a page, as in 0.4.7.
- **Dense lines on textured paper are read as lines.** A row of text on aged or textured paper can be nearly solid ink, and heocr took it for a ruling and read the image as a page. A ruling must now be a thin run of solid rows standing well above the rows around it; a dense row of text, which rises gradually out of its neighbours, no longer counts.
- **Four Hebrew scan reviews are on by default.** Numeric alternatives, ink-gap splitting, wrapped rows between table rules and gazette folio order now run by default on Hebrew scans. Each acts only where its own evidence holds: dense scanned print for the first three, a recognized gazette imprint for folio order. Each has a `--no-…` option (Python `False`) to turn it off, and the record lists only an explicit choice.
- **Line images are banded as in 0.4.8 (from 0.4.8.3).** The stacked-lines test is not used to choose how a line image is read: it sent some real single lines, for example lines in Rashi script, to the page reader, which read them worse. Only an empty single-line read falls back to the page reader (below).
- **A line image that single-line OCR cannot read is read as a page.** Speckle on aged paper can make a short image of two or three lines look like one text band. Single-line OCR then returned nothing and the image was reported unread. heocr now reads such an image with the page reader and records `ocr_line_crop_page_fallback` on the page. Blank images, OCR failures and the time limit are reported as before.
- **Gazette covers preserve printed dot leaders.** When a Hebrew scan has a recognized gazette masthead and title, heocr reads long dotted leaders that connect labels to page numbers. Use `--no-ocr-print-dot-leaders` to disable it, or `--ocr-print-dot-leaders` to check other Hebrew scans too. The record lists the visible counts.
- **Opt-in separate crops for margin notes on Hebrew scans.** `--ocr-gutter-reread` lets the line reader read a right-margin note and its body line separately when adjacent rows establish the gap.
- **Opt-in scan gutter splitting.** `--ocr-verified-gutters` uses the OCR words already read to separate right margin notes and numeric table cells where multiple rows corroborate a gutter. It records affected pages and cells.
- **Opt-in comma repair for numeric lists on Hebrew scans.** `--ocr-rtl-number-commas` keeps numbers separate and in reading order where the printed separators and OCR boxes agree.
- **Opt-in same-crop numeric checks on scans.** `--ocr-numeric-alternatives` uses a corroborating line reread for certain digit disagreements and adjacent unsigned number pairs. Signed values keep their sign, separators and unit.
- **Opt-in wrapped table rows on scans.** `--ocr-wrapped-rule-tables` keeps multiline cell text together when matching horizontal rules and aligned headings establish the table.
- **Record.** Opt-in Office output adapters write `heocr_document.v1` from Docling JSON, MarkItDown Markdown, Unstructured elements and Pandoc DOCX JSON. The record names the reader in `producer.components` and `blocks[].tool`. When a reader supplies a sheet name, `checks.office_sheet` retains it. Adapter flags distinguish unreported table cells and ancillary content.
- **Opt-in box splitting at visible scan gutters.** `--ocr-ink-gap-split` separates text that OCR grouped across a gap when several rows show the same blank strip. Matching horizontal rulings can support a narrower gap between cells.
- **A number reread preserves a recognized minus glyph.** If the reread leaves out the sign but agrees on the digits and unit, heocr keeps the original minus in front of the value.

## 0.4.7 and 0.4.8

- **Cropped lines keep confidently read inline Latin codes.** Balanced parenthesized codes keep their punctuation when both readings agree on the surrounding Hebrew, the signs, and the code's letters and figures apart from common lookalikes.
- **PDF fallback catches more broken text layers and missed image text.** When different visible glyphs repeatedly decode to the same question mark, the affected page can use OCR and records the broken mapping. Image-region OCR also retries visible text lines skipped by the first read. Unresolved lines keep their page and box.
- **Standalone images of a line use single-line OCR.** The default selects among installed print models on the crop. Explicit model choices still take precedence. Lines with visible ink and no recognized text are listed as unread.
- **Native Office reading keeps more of the original structure.** Word keeps footnote links within table cells, and Word and PowerPoint record explicit bidirectional runs alongside the logical text. PowerPoint recovers list labels inherited from slide styles. Excel records individual cell directions and keeps signed numbers in logical order on right-to-left sheets.
- **Learned tables: a question on several lines stays one row.** With `--tables tableformer`, a form's question printed on several lines could be cut into two rows, with the answer beside only one part of the question. When a row holds only question lines and the row beside it holds the rest of the question and the answer, a line break apart rather than a row apart, they are one row again (`table_questions_rejoined`). When the gap is in between, the rows stay as found and their question cells are flagged `row_split_unsure` (table: `table_row_split_unsure`). A question with an empty answer, a row apart, keeps its row.
- **An empty cell says whether it is blank.** In a table found in the image of a page under someone's OCR layer, an empty cell is now flagged `empty_no_ink` when the image is blank there, and `layer_empty_with_ink` when the image has ink the layer has no text for, such as a tick, a stamp, handwriting or text the OCR missed (the table is flagged `table_cell_ink_unread`). A row with an empty answer stays in the table, and a `0` present in the OCR layer stays a value. Scanned tables already mark unread ink (`ocr_empty_with_ink`).
- **Opt-in punctuation repair on modern scans.** `--ocr-boundary-punctuation` restores a period, comma, colon or semicolon where detached ink and a second reading of the same line crop agree on its position.

## 0.4.6

- **Automatic OCR keeps the line reader.** On eligible pages, `--ocr-model auto` now runs the line reader that matches the selected page model. The page record can say why a requested line reader was skipped.
- **The record shows which OCR model ran.** When heocr substitutes a model, the record gives the requested model, the effective model and the reason. An explicit Hebrew model or Automatic with an incompatible language list now reports an error.
- **Signed numbers keep their sign in logical order.** OCR repairs put a leading sign before its number and preserve it when a reread omits a sign already observed. Table cells keep the raw readings and distinguish verifying a sign from changing the value. Time-limited number checks report which priority checks were left unfinished.

- **Mixed PDF pages report incomplete raster text.** A searchable header or footer no longer hides text in an image body. The reader checks for missed raster lines, rereads suspicious line ends in wider crops, and reports any unresolved part with its page and box. The page record marks text selection unsafe when part of the page remains unread or needed region OCR.

- **Forms ruled in light grey get their tables on scans.** heocr found a scanned table's rulings only where they are darker than mid-grey, so a form ruled in light grey (question / answer / comment tables, often printed with 0.85–0.9 grey lines) came out as loose lines of text, with no table, and its answers were not next to their questions. When no table is found, heocr now looks once more for rulings a little darker than the page's own paper. It does so only on a page that is mostly clean paper at that level, so a photo's shading isn't taken for rulings, and with the same checks as dark rulings: a closed grid on paper. Empty answers stay empty and a printed 0 stays 0.
- **A table that runs on to the next page without repeating its header is joined.** With `--join-tables`, the two parts of a form's question / answer / comment table, split by a page break, were kept apart because the second part had no header row. They are now linked when each part is the only table at its page edge, with nothing between it and the edge, and they have the same columns at the same places, and the second part's first row is not a header of its own (a row of labels with no number). The link says how it was made: `basis` is `header` or `columns` in `checks.table_continuation`. A new heading above the second part, other columns, or a new header row still keep the parts apart.

- **Forms under someone else's OCR layer get their tables.** A scanned PDF that already carries an OCR text layer has its rulings in the image, not in the PDF's drawing, so heocr found no table on it and gave a form's questions, answers and comments as loose lines. When such a page has no drawn table, heocr now looks for ruled grids in the page image, faint ones too, and fills their cells from the text layer. The page is flagged `ocr_layer_image_tables`. Some forms draw a light-grey frame but cell lines barely darker than the paper; inside such a frame, and only there, heocr now looks for those near-white lines as well, on scans as on these pages.

- **HeOCR models have versioned names.** Use IDs such as `heocr-tess-oldprint-v1.1` and `heocr-reader-print-v1.0`. The old IDs work with a deprecation notice in 0.4.6 and 0.4.7. Existing downloaded weights still work. Record components carry both names for the same weights.

## 0.4.5

- **The order network puts a page's lines in order by default.** The small network in the package (`order.onnx`), off by default until now, orders the lines and pieces of scans; where it is unsure, heocr's rules still do. Pages with a text layer keep the rules' order: on them the network could join two columns line by line. `--reading-order rules` (or `reading_order="rules"`) leaves the order to the rules as before. On forms with fields side by side, each field now comes on its own line with its value, one column of fields after the other, where the rules often put two fields on one line.

## 0.4.4

- **Scanned tables: a plus is no longer read as a minus without a word.** In a ruled table on a faint scan, the line reader could read "+2.25" as "-2.25" in an eye prescription. When a cell's readings disagree on the sign, heocr now looks at the mark on the page: a plus has ink above and below its bar. If the mark doesn't tell, the cell keeps its reading, and the record lists it with all its readings (`table_cell_sign_unconfirmed`). A figure the line reader read differently from both other readers ("1.157" against "1.75") is not changed, but the cell is flagged as unconfirmed and the record lists all three readings. New cell flags: `table_cell_sign_checked`, `table_cell_figures_differ`.
- **A centred title over a poem in two halves comes first again.** Since 0.4.3, on such a page, a short title that the detector drew a little off the middle could be read as the first line of the left half, after the whole right half. A short line that reaches over the space between two columns, further than that column's lines end, is now taken for a heading over both.
- **Faint or thin print in pieces keeps its lines.** Pages that heocr reads piece by piece, such as photos and old books given as JPEG files without a resolution, could lose lines whose thin strokes Tesseract broke into specks: it found no line in the piece and gave no text. Such a piece is now read once more as a single line, at twice the resolution, and kept when it gives three words or more. When Tesseract's page layout cuts a page into rows that stand upright across the printed lines, the reading by pieces is taken instead, also when Tesseract is unsure of its words.
- **Otherwise, reading is level with 0.4.3.** The [benchmark page](https://heocr.org/en/benchmarks.html) has 0.4.4's figures on every set. On real documents as simulated scans (wide-modern v1), 0.4.4 makes 42 more character errors than 0.4.3 in about 740,000 characters, less than a hundredth of a point.

### Known limits

- **A figure the line reader misread in a ruled table is flagged, not corrected.** For example, "+1.75" can be read as "1.157" in an eye prescription; the cell is then flagged `table_cell_figures_differ` and the record lists all readings. Check signed figures against the original.
- **A temperature sign can reverse silently in a scan** outside a table ([#397](https://github.com/HeOCR/heocr/issues/397)).
- **A small image without its own resolution is read as if scanned at 300 dpi and is not enlarged,** so very small letters can be lost. Enlarge the image first, or read the original PDF.

## 0.4.3

### Photos are read better

- **Bent sheets are read flat.** On a curled or steeply photographed sheet, the text detector joined or missed lines, sometimes whole paragraphs. A small network ([UVDoc](https://github.com/tanguymagne/UVDoc), MIT licence) now works out how the sheet lies. A bent sheet is read both as it lies and flattened, and the surer reading is kept. Boxes stay those on the photo. The file is in the wheel and adds about 8 MB. New page flag: `ocr_sheet_flattened`.
- **Tables with ruling lines are read cell by cell**, also on a sheet that leans, folds or curls. A cell of several lines stays whole instead of being read straight across the table (flag `ruled_table`). A table with too many broken or faint lines is read as before.
- **Tables whose rows are set apart only by white space** keep the lines of each cell together (flag `unruled_table`).
- **Rows stay rows:** a label keeps its amounts when a column of notes beside them is mostly empty, and the rows of a table on a curled sheet stay together.
- **Columns come out in the right order more often,** above all on photos taken at an angle and on folded or curled sheets. A heading of three or more lines is no longer taken for a column. Lines that the detector joined across a column gap are cut there. Three columns side by side are no longer read as a table.
- **A margin note in a regulation stands before its section**, as on scans, instead of line by line inside the text.

### Scans are read better

- **Tables drawn with lines keep their rows and cells in four more cases:** a table whose cells were misread one by one, a table with no closing line on one side, a table whose fine lines a black-and-white scan broke up, and a page with tinted cells or pictures that has a straight, closed grid.
- **Tables keep what belongs around them:** section titles and nearby form fields outside the grid, notes beside the table in their own order, and the grid itself when the OCR lines already run across each row.
- **Short figures survive a second reading.** When a table on a low-resolution scan is read again in pieces, figures that the first reading confirmed are kept.
- **Headed panels are read down each panel**, and signature captions stay with their signers, also on pages with a ruled table.
- **heocr can suggest the pointed reader.** A scan of two or more pages with vowel marks throughout gets the hint in the record and on the command line. Use `--no-ocr-pointed` to turn it off.

### Digital pages

- **Two columns are read one column at a time when a page number or mark stands far above or below one of them.** The mark used to make the column look wider, and the page was read across both columns.

### Reading order: a network you can turn on

- **The package holds a small network that orders the lines of scans and of pages with a text layer.** It is off by default. Turn it on with `--reading-order network` (or `reading_order="network"`). It sees all the lines of a page at once, cuts those that run across two columns, and orders columns, headings, margin notes and boxes. It sees no words and adds 2.5 MB. Where it is unsure, the rules' order stays. Photos keep the photo route's order. On our test pages it did not yet beat the rules clearly enough to be on by default. The record names the model in `options.reading_order`, and pages it ordered carry `reading_order_network`. See [the guide](docs/guide.md#the-order-network).

### In the record

- **A temperature whose sign only one of the two readers saw** is in `checks.number_readings` with its sign (`-17`), so a plus read as a minus can be found.

### Size

- The wheel is about 31 MB (0.4.2: about 24 MB), because the flattening network and the order network are in it.

### Known limits

- **On a page in two columns with a centred title over them, the title may come after the first lines.** This happens on poems printed in two halves side by side and on pages that compare two versions. It will be fixed in the next version.
- **In a ruled table on a faint scan, a plus sign can be read as a minus, or a figure can lose its point.** For example, "+2.25" can be read as "-2.25", or "+1.75" as "1.157", in an eye prescription. The page then carries a warning that a table cell is unconfirmed, but the warning doesn't name the sign. Check signed figures against the original.
- **A small image without its own resolution is read as if scanned at 300 dpi and is not enlarged,** so very small letters can be lost. Enlarge the image first, or read the original PDF.

## 0.4.2

### Scans are read better

- The release wheel includes HeOCR's line reader for ordinary scans of modern documents. Tesseract finds the lines, reads mostly English lines and supplies many signs in Hebrew lines. Its text also stays where the line reader is unsure. If the two readers disagree about a number, the JSON record carries both readings so you can check the scan. Use `--no-ocr-line-reader` on the command line or `ocr_line_reader=False` in Python to use Tesseract alone (#372, #376).
- A line model supplied with `crnn_model` now works with more of HeOCR's scan and photo layout paths, including turned pages and table rereads. The optional `--crnn-word-confidence` adds letter scores and uncertain words to the record (#349, #357).

### Reading order on official pages

- Margin headings, list amounts, form dates and phone numbers stay beside their labels. Scanned signers stay with their offices. Detached short form values can rejoin their captions, and a date or reference beside the issuer stays above the title (#394). Slightly tilted scans use levelled positions to find which items belong together (#347, #367, #373, #378).
- Scanned tables keep wrapped and spanning headings together, and tables with only horizontal rules keep their rows. A caption, its table and the text below it stay in order. Upright and slightly tilted scans use the same rule for deciding where a table interrupts a paragraph (#391). Levelling a tilted scan preserves the spacing evidence that keeps table rows together. A faint table that was read with only some of its columns can get a second reading (#364, #367, #370, #379, #382).
- Close columns are read one at a time, including on yellowed scans and in some PDFs printed by a browser. A vertical rule can separate two columns of print. In a Hebrew PDF, numbered notes can establish right-to-left column order even when the notes are mainly in English (#355, #359, #365, #369, #384).

### Older and pointed print

- Old, literary and pointed scans have a line reader of their own. For example, `heocr --download-model pointed` installs the pointed model and its shared line reader. Select the kind with `--ocr-model pointed`, `--ocr-model old-print` or `--ocr-model modern-literature`. If the line reader is missing, HeOCR reports it and reads with Tesseract. Single pointed words can keep the niqqud that Tesseract found (#374).

### Other fixes

- Scanned form marks produce the same output with less repeated work (#380).
- The CRNN line reader restores logical text order and keeps niqqud with its letters without a `python-bidi` dependency (#339).

- HeOCR corrects implausible PDF scan sizes from the embedded image. A page it still cannot load or render is marked unread in the record, and the rest of the document is read (#381, #383).

### Known limits

- Scan OCR can silently reverse the sign of a printed temperature. Check signed values against the original when the sign matters (#397).
- Review `#` and `&` inside Hebrew lines, especially beside numbers. Formulas, mathematical notation and file paths can still lose signs or come out in the wrong order.
- Note marks and the vertical bars between fields can be mistaken for text or left out. Check the original when these marks or a figure matter.
- Scans set in a digital Rashi font can read worse with the older-print line reader. Use `--no-ocr-line-reader` to compare.

## 0.4.1 (2026-12-03)

### What was wrong in 0.4.0 and is fixed

- **PDFs: "<" and ">" reversed.** A line or table cell with only Latin letters or numbers, such as "(x > 0, y < 0)", could come out with a sign turned round, and in a few files a sign beside Hebrew too. If such signs matter to you, read those files again.
- **PDFs: formulas in Hebrew sentences** came out in the wrong order: "x + 2 = 5" as "5 = x + 2".
- **PDFs: mixed columns and words run together** in some fonts (Heebo, Alef, Noto Sans Hebrew, Segoe UI).
- **Scans and photos: "<", ">" and brackets turned round,** and expressions such as "(p < 0.05)" with their words in the wrong order.
- **Scans and photos: dates cut in two,** which put the year first: "2031 /17/04" for 17/04/2031.
- **Scans: short pieces of text left out with no word about it,** such as a figure alone in its column or a page number. A page with only a page number on it was taken for blank.
- **Scans: lists of names and amounts without ruling lines** could come out as all the names and then all the amounts. They are rows now.
- **Scans: tables that came out garbled** are noticed by heocr itself and read again with the photo reader.
- **Scans of forms: ticked boxes read as "₪" or a letter,** when the tick left the box or the box was scribbled full, and a line below a table placed above it.
- **Photos: pages turned on their side by mistake** when a table held many single digits. They came out as next to nothing.
- **Photos: single figures in tables read as another figure** because the ruling line beside them was read with them. Doubtful ones are now read again without the line. A cell whose readings don't agree stays empty, and `unread` says so.
- **Photos: columns on a folded or curled sheet** were read in pieces, the top of both columns and then the rest of both.
- **Photos: cells with several lines** came out as several rows, two tables side by side were read across both, and tables on a tilted sheet were often not found.
- **Photos inside PDFs** were read as scans. They are now read like the same photo as an image file.

### What is new

- **Hard photos are read better:** folded, crumpled, taken from the side, badly lit or a little out of focus. A photo that still reads badly always carries a warning.
- **Tick boxes on scans** come out as ☐, ☑ or ☒, and boxes printed as "[X]" and "[ ]" on photos as such.
- **Numbers written one digit to a box** on scans are read as one number.
- **Print under coloured stamps and pens** is read on colour scans.

### What a default run uses

The models are those of 0.4.0. New in the parts around them: the photo reader also reads photos inside PDFs and scans with misread tables, heocr reads the short pieces that Tesseract's page layout leaves out, and it sets comparison signs and brackets by their shape on the page.

### When you upgrade from 0.4.0

- **Time.** Photos take about a third more processor time per page than with 0.4.0, because their lines are levelled and their light evened out before they are read, and doubtful pieces and figures are read again. Scans take about a twentieth more: heocr also looks for boxes, left-out text and turned signs, and the second reading of numbers has become cheaper.
- **New signs in the text of scans:** ☐, ☑ and ☒ where the page has boxes.
- **A mark on a figure means look, not wrong.** Figures in tables on photos, and in scans whose table was read a second time, are flagged `table_figures_unconfirmed` when no other reading bears them out, and the command line says so. Most of them are right. `--check-numbers off` turns this off for photos.
- **Empty cells on photos:** a figure of one or two digits that stays in doubt is left out of its table cell. `unread` names the cell and what was read (`table_figure_unconfirmed`).
- **To switch a change off:** `--no-ocr-tick-boxes`, `--no-ocr-digit-boxes`, `--ocr-under-stamps off` and `--no-ocr-photo-pieces` (the photo reader, in scans and PDFs too).

### Known limits

- **A wrong figure can look right.** The recognizer can misread a digit and be sure of it. Check the figures that matter against the page.
- **Photos with strong motion blur** are not helped. Boxes to tick or to write digits in are found on scans only.
- **Short numbers written one digit to a box,** beside another such number on the same line, are often read wrong or in pieces. Rows of fewer than five boxes are not looked for.
- **On a scan that is slightly tilted,** by a little under one degree, the amounts of a list without ruling lines can still come out apart from their labels. heocr turns pages without ruled tables straight from one degree on.
- **In a PDF table cell with only a sign and a number,** the sign can still come out after its number.
- **Formulas in PDFs that Chrome printed in some variable fonts** can keep a wrong order.
- **A QR code** can be reported as text that was not read, so that the page counts as read in part.
- **Old scans in two columns that stand close together,** as in many periodicals, can be read straight across both columns when their paper is yellowed or darker on one side: heocr takes such a scan for a photo. Every word is there, but in the wrong order. `--no-ocr-photo-pieces` reads them as scans. 0.4.0 has this fault too.

### Details


- **Single figures in photographed tables are read without the lines beside them.** The text detector's box around a figure alone in its cell can take in the table's ruling line, and the two were read as another figure, often a 2 or a 9, with nothing to show that it was wrong. heocr now cuts a doubtful figure out by its own ink and reads it again, with the page's recognizer in two sizes and with the `eng` model. One to three digits become what two of the readings agree on. Where they don't, a cell with one or two digits stays empty and `unread` says where it is and what was read (`table_figure_unconfirmed`); longer numbers are kept and flagged (`table_figures_unconfirmed`). `--check-numbers off` turns it off. A mark on a figure means "look", not "wrong": most of the marked ones are right.
- **Photos of tables with many single figures are no longer turned on their side.** Such a figure is taller than wide, and heocr took the page for one that lies on its side and read next to nothing.
- **The second reading of numbers on scans costs far less time, with the same result.** Each number and each table cell had a Tesseract process of its own, and starting one takes longer than reading a small crop. A page's crops now share a few processes (`Tesseract.read_ahead`). With a time limit, each crop still has its own.
- **A date that Tesseract cut in two is put back together.** Tesseract can see a space inside a printed date and give two words. In a Hebrew line the year then came first and the mark jumped to the other side ("2031 /17/04" for 17/04/2031), with nothing to show that it was wrong. Neighbouring words on a Hebrew page are now joined when they are only digits and date marks, a mark hangs loose at an end of one of them, they stand closer than words do, and from left to right they make one full date (`heocr.ocr.dates`). Two-digit years are joined after slashes only. Telephone numbers, ranges, section numbers and dates printed year first stay as they are. It covers photos and scans, tables included.
- **"<" and ">" in a Latin line or cell of a Hebrew PDF are the ones the page shows.** A font that a Hebrew line used first can call the glyph "<" by the name of ">" from then on, so "(x > 0, y < 0)" alone in a cell came out as "(x > 0, y > 0)". 0.4.0 looked at the sign's shape only beside Hebrew. In Hebrew lines too, a sign could still come out reversed where the font in the file holds only one of "<" and ">" by name and the page shows the other: "(p < 0.01)" was read as "(p > 0.01)", and "≥" as "≤". heocr now knows the sign by its mirror image.
- **Boxes printed as "[X]" and "[ ]" on photos come out as such.** The recognizer made "]xX(" or "1 ]" of them, so an empty box could look ticked. heocr now tells them by the ink between the brackets, also where the box was missing from the text. It keeps what was read when it is not sure. The page signal `ocr_bracket_boxes` counts the boxes written. Scans whose tables are read a second time are covered too.
- **"<", ">" and brackets keep their side on scans and photos.** The Hebrew OCR models read these marks well in Hebrew text, but often write them turned round in a left-to-right stretch: "(p<0.05)." in a Hebrew sentence came out as ".)p>0.05(", and signs in English lines could turn too. heocr now looks at the mark's own ink on the page image: which side it opens to, and which way the text runs at that place. Both must be clear, and a line whose brackets match is not taken apart; otherwise the mark stays as it was read. A comparison sign that could not be confirmed gives its block the flag `ocr_sign_unsure`. "<" over a bar becomes "≤", and ">" becomes "≥"; an arrow read as ">" stays as it was read. Letters and digits are never changed. In a line that changes, the invisible direction marks Tesseract put in go too where the characters are seen in the same order without them, so a search for "נבדק [X]" finds it. Repair `ocr_mark_shape`, off with `repairs=False`. (`heocr.ocr.signs`)
- **Expressions such as "(p < 0.05)" and "(CI: 3.1-4.8)" keep their order in Hebrew lines of scans and photos.** Tesseract gave their words from right to left: "(0.05 > )p". Latin letters followed by a comparison sign, "=" or ":" and a number are now written as the page shows them, with the brackets around them; so is a name with its year in brackets, "(Cohen 1998)". A stop or bracket beside Latin text that belongs to the Hebrew around it goes to its place: ".(6mA" becomes "6mA).". "Word (2016)" stays as it was read, since a number beside a Latin word can belong to either side.
- **The second reading of numbers on scans no longer drops a comparison sign or turns a bracket** that the page clearly shows ("משקל < 50" came out as "משקל 50"). Beside a comparison sign its number is taken only when it has as many digits as the first reading.
- **Columns on a folded or curled photo are read to their end.** The strip between two columns bends with the sheet, so that a line seemed to cross it. The page then fell into parts one below the other, and each was read column by column: the top of both columns, then the next part of both. Parts with the same two columns and nothing between them are now put together.
- **Short pieces of text that Tesseract leaves out of a scan are read by themselves.** Tesseract's page layout can drop a figure alone in its column, a page number or one word at one size or angle of the page and find it at another, and nothing said so. On image files and PDF pages read by OCR, heocr now looks at the ink outside every line and table for marks as high as the page's own words, reads each spot by itself at two sizes, a figure also with the number model (`eng`), and puts what is read surely in its place: in its column when Tesseract read the column by itself, else in the line of its row. Frames and rules are taken out before the search, worn ones too, so a figure in a drawn box is found; faint print is judged by the page's own ink; and a doubtful letter that stands for a whole box is dropped for what is read in it. Page flag `ocr_short_text_recovered`. What looks like text and is not read surely has an `unread` entry `ocr_short_text_unread` with its box, and the page is `partial`. Photos read piece by piece and pages with nothing left out are read as before. `ocr_recover_lines=False` (`--no-ocr-recover-lines`) turns it off.
- **A page with only a page number or one short line on it is read.** An image file with very little ink was taken for a blank page (`ocr_skipped_no_ink`) and never read. heocr now looks for marks shaped like letters or digits before it skips a page; the same holds for images in Word files and image regions of PDF pages. Dust, hairs, rules, punch holes, the paper's edge and print that shows through are no such marks, and a blank page stays empty. Page signal `few_text_marks`.
- **Photos that are folded, crumpled, taken from the side, badly lit or a little out of focus are read better.** Before a piece of a photo is read, heocr now follows its line by its own ink and makes it level, stands up letters that lean because the page was photographed from the side, evens out the light, stretches the contrast and sharpens the edges a little (`heocr.ocr.hardphoto`, numpy and Pillow only). A photo whose pieces still average under 85 confidence is tried on a few long pieces with two softer preparations and with none, and read again with the one that reads surely; a piece under 80 is read a second time and the surer reading stays. A photo whose words average under 70 in the end, however it was read, now always carries the `ocr_short_for_ink` warning: its text and figures may be wrong though they look right. Where a photo is read both ways, the two readings are weighed without a hard limit: a large block just under it used to count for nothing. Strong motion blur is not helped. The same preparation is used for photos inside PDFs, and when the tables of a scan are read a second time; other scans and PDFs are read as before. `--no-ocr-photo-pieces` turns all of this off with the photo reader.
- **Printed tick boxes on scans are read.** heocr finds square and round boxes and writes ☐, ☑ or ☒ before their option. A box whose state is not clear gets no sign and is listed in `unread`. `--no-ocr-tick-boxes` turns it off. A box counts also when its tick leaves it at a corner, when it is scribbled full beside an empty one of its size, and when it is only a little taller than the letters but just like a sure one. Digits written one to a box are never taken for marks.
- **A line below a table on a scan stays below it.** With the table painted out, Tesseract can give the lines above and below it as one paragraph, and the last line then came out above the table.
- **The amounts of a small list stay beside their labels on scans.** Tesseract can read a list of charges without ruling lines ("visit", "part", "to pay", each with its amount at the other side of the page) as two columns: the labels, and the amounts after the text. heocr puts such columns back into rows, but only when the rows were close together. Rows of a label and its amounts may now stand up to three and a half line heights apart. The list comes out as a table, with the column names above it.
- **Numbers written one digit to a box are read as one number on scans,** when the readings agree on every digit. Otherwise `unread` says where the number is. `--no-ocr-digit-boxes` turns it off.
- **Print under coloured stamps and pens is read on colour scans.** The coloured ink is taken out of the image that is read, and what a stamp itself says is read apart. Words under it that were not read surely are flagged. `--ocr-under-stamps off` turns it off; `all` also takes out paler ink and grey shading.
- **Scans whose tables the ordinary reading knows it misread are read again, piece by piece.** When heocr's own reading of a scanned page reports several table cells that came out as letters and marks no cell holds, or columns of numbers with cells that have no digit (four cells, or 8% of the filled ones), or when a table without lines came out as columns of text, the page is read with the photo reader (the detector's pieces, each cut out and read by the page's Tesseract model) as well. That reading replaces the ordinary one unless the ordinary one has clearly more sure letters. A page that reads well is not touched and its output stays the same. The page has the flags `ocr_photo_pieces` and `ocr_pieces_for_misread_tables`. Every figure in its tables is then read once more by itself. One that neither the same recognizer in two sizes nor Tesseract's `eng` model bears out is flagged `table_figures_unconfirmed`, on the cell or line, its block and the page, and the command line asks to check it. Figures torn in pieces ("15 1 2000") are flagged as well. In a price list where most rows have count × price = amount, a row that doesn't is flagged, and a row that does is cleared.
- **A photo placed on a PDF page is read like the same photo as an image file.** A page that is one picture and nothing else, with no usable text layer, and whose picture is a photo by its light (what a phone scanning app writes), is read at the picture's own resolution, piece by piece, with its boxes in the page's coordinates. A page's `/Rotate` entry and its crop box are applied. The page has the flag `ocr_photo_pieces` and the signal `photo_in_pdf_dpi`. `--no-ocr-photo-pieces` turns both off.
- **More tables on photos come out as tables.** One longer label in a row no longer leaves that row out, sums below a table at other places no longer undo it, a label that goes on in a second line no longer ends it, and a shadow or stray mark beside it no longer runs its rows together.
- **A table cell with several lines of text is one cell of one row on photos,** where it came out as several rows. A line that stands under a cell of the row above, one line gap away, is that cell's next line: the cell keeps both lines, joined with a line break. A table whose rows are as close together as the lines of one cell, or whose cells all wrap alike, keeps one row to a line.
- **Tables on a tilted photo are found more often.** The columns of a table lean on a tilted sheet; they are followed now, and a strip between two columns may be narrower than before when the first try leaves two cells in one column. On a sheet that curls or was taken from the side, the rows themselves now tell how it has to be levelled: the slope of a short cell says little.
- **Two tables side by side on a photo are two tables,** when their rows are not at the same heights, where they were read across both.
- **Fonts with tall letter boxes no longer mix columns or run words together in PDFs.** Some fonts (Heebo, Alef, Noto Sans Hebrew, Segoe UI) leave much room above and below their letters. heocr took that room for the size of the letters. Two columns 10 points apart were read straight across, and the narrow spaces of a tight line were dropped ("אישלאידע"). For spaces between words, and for telling columns from tables, it now goes by the type size where the box is more than 1.2 times that. Pages in other fonts are read as before.
- **Formulas inside Hebrew sentences are read in order in PDFs with a text layer.** "x + 2 = 5" came out as "5 = x + 2", and "f(K) = K² − 2" as "2 − f(K) = K2", because heocr takes two numbers with a space between them for two parts of a right-to-left line. A formula is now read from left to right as one unit, and its brackets are paired. Only sure formulas count: with variables or functions ("sin"), a relation such as "=" or "<" (or operators inside brackets), and brackets that match. A remark after a number, "44% (p < 0.05)", keeps its place and its brackets too. Dates, ranges, prices, phone numbers and calculations with numbers alone are read as before. A formula that starts with a number and was typed straight into a Hebrew paragraph ("3 + x = 8") is laid out on the page as "x = 8 + 3". It is read as it was typed where the PDF shows the parts it was drawn in. Known limits: where the PDF draws each character by itself, as Chrome does with variable fonts, it is read as "x = 8 + 3", and the block has the flag `bidi_ambiguous_ltr_run`; raised and lowered figures stay plain ("K2").

## 0.4.0

### What you will notice

- **`pip install heocr` and Tesseract are enough.** The default Hebrew recognizer and the photo reader's files are in the package. Nothing more is downloaded.
- **Photographs have a reader of their own.** heocr finds the lines and table cells of a photo itself, follows the bend of the sheet, and reads two to four columns and open books in order. It warns when it found text it could not read.
- **Photos can be taken any way up.** A page on its side or on its head is turned before it is read, and takes about as long as an upright one.
- **Text and Word output has whole paragraphs** where a page has running text, not a break at the end of every printed line. Headings, tables, forms, lists and verse keep their lines, and so does anything in doubt.
- **PDFs with text in columns are read column by column,** also when the space between the columns is narrow.
- **Digital PDFs lose less and turn less round:** slanted text is read, fractions stay with their number, "<" and ">" beside Hebrew keep their meaning, and English sentences with Hebrew in them keep their order.
- **Scans are read as with the 0.3.1 command,** with the same recognizer, page layout and second reading of numbers. New for them: a page on its side or on its head is turned, a page that comes out almost empty is read once more, and a short Hebrew line with English in it keeps its word order.

### What a default run uses

heocr 0.4.0 from PyPI, with no options, reads page images with these parts together:

- **Finding the text:** on photos, the PP-OCRv5 mobile detector by PaddlePaddle (`ppocrv5_mobile_det`). On scans, Tesseract's page segmentation.
- **Which way up:** on photos, our own classifier `orient-v1`. Any page that still reads badly is tried at the four quarter turns.
- **Reading the letters:** `heocr_modern_measured` (Modern MEASURED v1.0), run by the installed Tesseract.
- **Numbers:** on scans, read a second time with Tesseract's `eng` model. On photos, read once.
- **Order of the text:** on photos, heocr's rules for columns and open books. On scans, Tesseract's order.
- **Tables:** heocr's rules: from the places of the pieces on photos, cell by cell inside ruled lines on scans.

### When you upgrade from 0.3.1

- **Python reads with a different model.** `heocr.extract()` now has the command line's default, `heocr_modern_measured`. For the earlier one, run `heocr --download-model heocr_modern_v1` once and pass `ocr_model="heocr_modern_v1"`.
- **Plain text from scans and photos no longer has one printed line per line.** To compare with older output, or to count lines, use `--no-join-paragraphs` (`join_paragraphs=False`) or read the JSON record, which still has every line with its box.
- **A model you name and have not installed is reported,** with the command that installs it. Before, stock Tesseract could read in its place.
- **New dependencies:** numpy and onnxruntime. They are imported only when a photo is read.
- **To switch a change off:** `--no-ocr-photo-pieces`, `--no-ocr-try-turns` and `--no-join-paragraphs`.

### Details

- **A page of English read by OCR is saved to Word left to right.** OCR states "right to left" for every block, and the Word writer took that at its word, so an English scan came out with `w:bidi` on every paragraph and its full stops at the wrong end. For blocks read by OCR the writer now decides from the letters: a paragraph, heading, list item or table cell is left to right when its strong letters are Latin (no Hebrew or Arabic letter, or it starts with a Latin letter and Latin letters are at least three times as many); a paragraph with any other mix stays right to left. A line with no letters (a number, a date) and a short Latin-only line (at most three words, no sentence: an address, a name, a code) take the direction of the nearest paragraph that decides for itself, before it, else after it; the line's own runs carry no right-to-left mark. A table is right to left (`w:bidiVisual`) unless its cells are mostly English by the same rule. Sources that state their own direction (text layers, DOCX, HTML, spreadsheets, slides) keep it. The JSON record, text and Markdown are unchanged.
- **`heocr.extract()` reads with the command line's default model.** The Python default `ocr_model` was `heocr_modern_v1`; it is now `"modern-documents"`, the model `heocr_modern_measured` that the command line has used since the measured models, with the same stock Tesseract fallback when its file is missing (flag `routed_model_unavailable`, as on the command line, no longer `bundled_model_unavailable`). **Python output will differ from 0.3.1** wherever OCR reads a page. To keep the old model, pass `ocr_model="heocr_modern_v1"` (or `"modern"`). That model is not in the wheel: install it first with `heocr --download-model heocr_modern_v1`. Explicit choices are unchanged: a model named by the caller, `"heb"`, `"stock"`, `None`, a path, `"auto"`, and the fixed profiles, the capture router and the phone specialist, which keep `heocr_modern_v1` as their model when `ocr_model` is not given (a document the phone specialist passes over is read as without the profile, so with the new default). Every other default of `extract()` already matched the command line's, and a test now checks that they stay the same (`tests/test_cli.py`, `DefaultsAgreeTest`).
- **Text, Markdown and Word join the lines of an OCR paragraph.** Tesseract often reads each printed line as its own paragraph, or a whole column as one, so the output was cut at the end of every printed line. The three views now join the lines of running text from the boxes the record already keeps, with an empty line around each paragraph (a Word paragraph each). A line stays on its own unless everything says that it runs on: it is long, it reaches the edge its column's other lines reach, and the next line lies right below it, starts at the same edge and has the same size, and the joined lines have marks inside them and a sentence that ends. So headings, cells, forms, lists, addresses and verse keep their lines, and an unclear paragraph does too. An unfinished sentence goes on in the next column or page. Pages that were turned for reading are measured the way they were read. A hyphen at a line end is kept, with no space after it, and is dropped only when the word without it is written elsewhere in the document and the word with it is not; a maqaf is never dropped. On photos read piece by piece, two or more rows in a row whose pieces stand a clear gap apart (wider than a word space), such as the rows of a table the detector did not take for one, now fall in a block of their own, flagged `ocr_rows`, which the views write one row to a line. The record is unchanged, byte for byte, except for that block and its flag: the joining is done when the text is rendered (`heocr.paragraphs`), and text layers, DOCX, HTML and the other formats are not touched. `--no-join-paragraphs` (`join_paragraphs=False`) gives the line-by-line text.
- **Which way up a photo is, is settled before it is read.** The text detector's pieces show a page lying on its side: its lines run up and down. Its head is found by a small classifier of our own that looks at a few of the longest lines (`orient-v1.onnx`, 255 KB, part of the package). When it says they stand, nothing more is done; when it says they are on their heads, the page is turned unless those lines read well as they are; when it can't tell, the lines are read both ways up. The photo is then read once, the right way up. Before, a turned photo was read whole as it stood and then at its other turns. `ocr_page_turned`, `ocr_page_turn_degrees` and the boxes in the page's own coordinates are as before, and `--no-ocr-try-turns` leaves every page as it stands. Scans, and photos read without the detector, are turned as before.
- **Photos with three or four columns are read column by column.** The photo reader told two columns apart but read across the rows of three, or of the two pages of an open book with two columns each. A side of the page can now hold several columns itself, so the right page of a spread comes first and each column is read to its end. Columns are also looked for along their lean on a sheet that is turned a little or seen from the side. Tables keep being read in rows. A narrow column beside a wide one (the side column of a CV) is told from a table by its lines, which stand at heights of their own, and a column stays one when half of its lines are headings or short.
- **`pip install heocr` reads at its best with no further download.** The wheel (and the sdist) now holds two files, about 10 MB together: the default Hebrew recognizer `heocr_modern_measured.traineddata` and the photo text detector `ppocrv5_mobile_det.onnx` (PP-OCRv5 mobile by PaddlePaddle, Apache-2.0). Wheels up to 0.3.x held no weights, so an empty model cache meant stock Tesseract for the default (`routed_model_unavailable` or `bundled_model_unavailable`) and the old reading of photos (`photo_detector_unavailable`). The files are fetched by the release build at their pinned revisions, checked by size and sha256 (it fails if either differs), and never committed (`scripts/fetch_models.py`, now with the detector and `--check-sdist`; `.gitignore`; the publish workflow). Each file is looked for in `$HEOCR_MODELS` or the user cache first, then in the package, and its sha256 is checked: a wrong file in the cache (a partial download) no longer hides a good packaged copy. `heocr --download-model NAME` still works for these names too. An install from GitHub has neither file and behaves as before, with the same flags and warnings; the stderr line for `photo_detector_unavailable` now names the file and `--download-model ppocrv5_mobile_det`. Their licences and notices are in `heocr/models_data/`, and `NOTICE` and `THIRD_PARTY_LICENSES.md` say what the wheel bundles. `heocr_modern_v1` and `heocr_oldprint_v1` are no longer marked `bundled`, since no wheel holds them: asked for by name and not downloaded, they are reported unread with the `--download-model` command instead of falling back to stock Tesseract. A model named by the caller that the wheel does bundle (`heocr_modern_measured`, `modern-documents`) and is missing falls back to stock with `bundled_model_unavailable`. The tests no longer depend on whether the files are in a checkout.
- **A scan with a tinted column or heading is not taken for a photo.** A photo is told by uneven light. An image file that names a scanner's resolution, and is a sheet of paper at it or a PNG or TIFF, is now a photo only when its light falls off by degrees; a few even tones are print.
- **The numbers of photos are read once by default.** Until now the numbers of every OCR page were read a second time with Tesseract's `eng` model. On photos that breaks more numbers than it mends and takes much longer, so a photo's numbers are read once unless `--check-numbers suspect` (or `tables`, `all`) asks for more. Scans and scanned PDF pages are read as before, and so are the reversed digit groups of text-layer PDFs. `options.ocr.reread_numbers` is `"scans"` when the default decides.
- **Photographed pages are read piece by piece.** The detector is in the wheel, so photos need no download. heocr finds the text of a photo with a small text detector (PP-OCRv5 mobile by PaddlePaddle, Apache-2.0, run by onnxruntime on the CPU), cuts each line or table cell out along its own bend, reads it with the page's model, and puts the pieces in order by their positions: columns one after the other, tables in rows. Tesseract's own layout, made for flat scans, dropped lines, joined cells and read tables column by column on such pages. It applies to image files whose paper is unevenly lit, and to JPEGs that name no resolution (a chat app's); scans and PDFs are read as before. It runs after a page has been turned upright. A reading whose words average under 85 confidence is checked against the ordinary one, and the fuller reading stays. Page and block flag `ocr_photo_pieces`, page signal `ocr_pieces`. Without the detector, photos are read as before and the document says `photo_detector_unavailable`. `--no-ocr-photo-pieces` (`ocr_photo_pieces=False`) turns it off. numpy and onnxruntime are now dependencies; they are imported only when a photo is read.
- **The warning about missing text on a photo goes by its text.** On a photo read piece by piece, `ocr_short_for_ink` (page flag and `unread` entry) and the status `partial` now mean that at least a tenth of the text found, by its length, gave no words or only doubtful ones. Measured by ink, as on scans, the desk and the shadows around the sheet counted as unread text, and nearly every photo was reported. `coverage.pieces_unread_share` takes the place of `ink_outside_ocr_share` on these pages. What is read does not change; scans, PDF pages and photos read the ordinary way are measured as before.
- **Pages on their side or on their head are turned by default.** heocr reads a page as it stands first. Only when that reading is poor (lines standing on end, fewer than five words, or words averaging under 70 confidence, table cells counted) does it read the page at the other quarter turns, and it takes one only when it reads far better; a page that reads well costs no extra reading. The whole page is then read that way, its ruled tables among it. Boxes stay in the page's own coordinates. `--no-ocr-try-turns` (`ocr_try_turns=False`) leaves pages as they stand. Opt-in readers and layouts, and the fixed profiles, keep their behaviour; `ocr_try_turns=True` adds the turns to the readers that allow them.
- **A CRNN model can read many lines in one run.** A model whose ONNX batch axis is dynamic (image `[batch, 1, H, width]`, logits `[batch, frames, classes]`) now reads the lines of a page, and the lines of a table cell, together: sorted by width, at most 16 per run, the widest at most 1.15 times the narrowest, padded with blank paper (`CrnnReader.recognize_many`; `BATCH_LINES`, `BATCH_SPREAD`). A model with a fixed batch of 1 reads one line per run as before; the confidence gate is applied to each line on its own frames. Opt-in with the CRNN reader; nothing changes without `crnn_model`.
- **A page that comes out mostly unread is read once more, plainly.** When at least 80% of a page's ink lies outside every OCR line, a table with ink reads empty, or no text is found, heocr reads the whole page again without the ruled-table and layout steps, at 200 dpi whatever the file declares (phone cameras write 72 into every file, and at that size Tesseract can miss most of a page). The plain reading replaces the page only when its confident letters and digits (words at 70 or more) come to at least 1.1 times everything the page had, and at least 40, and it has not left a table's cells in columns; otherwise nothing changes. Its unruled tables are put in rows as usual. A page that is still mostly unread keeps its `unread` entry. Signal `ocr_plain_reread` (`kept` or `rejected`); page and block flag `ocr_plain_reread`. It costs one more Tesseract call on the pages it looks at. Not used with the CRNN, hybrid or handwriting readers.
- **Temporary model folders are removed in worker processes and when the command line is stopped with SIGTERM.** An engine made directly with `Tesseract.find(model=...)` copies the model into a `heocr-tessdata-*` folder in the temp folder; worker processes of `multiprocessing` (fork) and `concurrent.futures` left one behind per call, and `heocr` ended by SIGTERM (`kill`, a service manager, a container stop) left it and any `heocr-ocr-*` folder. Workers now remove their folders as they exit (never a folder made by their parent), and the command line (only the command line; library use installs no signal handler) leaves on SIGTERM through the normal path with status 143, no traceback, and its running Tesseract stopped. Not covered: SIGKILL, and `multiprocessing.Pool.terminate()` (also the end of `with Pool(...)`), which stops workers with SIGTERM; use `close()` and `join()`. `heocr.extract` was not affected.
- **Spaces next to a leaning letter are kept in PDFs with a text layer.** A letter that reaches into the space beside it ("f", "j", most italics) left a gap too narrow to count as a word break, so words ran together ("inJune", "ofsoil"). Where the PDF has a space between two words of Latin text or numbers and the page shows some of it, it's now kept.
- **English sentences with Hebrew in them keep their order in PDFs with a text layer.** One Hebrew word on a page made every line with Hebrew in it a right-to-left line, so "Our partner group, גינת הנחל, sent twelve members" came out end first, and a bracket after the Hebrew was turned round. A mostly English line now runs left to right when the page shows that it does: by the side on which commas and full stops stand between the two scripts, by the edge at which its paragraph starts, or because the document is English. Any sign of a right-to-left line wins, and without a sign a line in a Hebrew document is read as before.
- **Short Hebrew lines with English in them keep their word order.** Tesseract gives each paragraph one direction by counting words, and a tie goes left to right, so a heading, table cell or lone line such as "הרצאה על Machine Learning" came out with the English first. heocr now puts the words of such a line back in reading order from their boxes (`heocr.ocr.wordorder`), on by default. Only lines Tesseract read left to right on a Hebrew page change, and only when they hold a Latin word and a Hebrew one; lines of Hebrew, numbers and marks are never touched, nor is a formula with a few letters misread as Hebrew. Signal `ocr_word_order_lines`, cell flag `ocr_word_order`. Known limit: a number beside an English word stays on the Hebrew side, which is right for "מחיר 50 USD" and wrong for "מערכת Windows 11"; the two look the same on the page. The rule follows ocrmypdf-hebrew (RivoksLab, Apache-2.0).
- **A CRNN model can declare a minimum confidence.** The optional ONNX metadata `heocr.crnn.min_confidence` makes a line whose mean best-class probability (over the frames that emit a character) is below it keep Tesseract's text instead of the CRNN's (prose blocks: flag `crnn_low_confidence` or `crnn_low_confidence_lines`; table cells and recovered form entries keep Tesseract's reading). Without the metadata nothing changes.
- **The CRNN line reader (`--crnn-model`) also reads table cells and recovered form entries, and takes its input height from the model.** With a CRNN model, the lines Tesseract finds inside each ruled-table cell and the separately recovered blue form entries are read by it too (cell flag `crnn_cell_read`; entry flag `crnn_form_entry_read`); a cell or entry whose box is empty, or read after the time limit, keeps Tesseract's text. The input height is the model's own (32 or 48, from its ONNX input shape; metadata `heocr.crnn.height` must agree when present), no longer fixed at 32. Every line crop it reads now carries a margin of 15% of the line's height at both ends and 5% above and below (`CROP_MARGIN_X`, `CROP_MARGIN_Y`), because Tesseract's tight boxes can clip end glyphs. Entries are read from the same blue-only crop they were confirmed on, a cell line Tesseract read as blank is not re-read, and a CRNN cell has no confidence of its own. Opt-in: without `crnn_model` nothing changes.
- **PDFs with text in columns are read column by column.** A page that carries its own text was read straight across two columns when the space between them was narrow, or when a heading or a list put the lines of one column at other heights than its neighbour's. heocr now looks for the strip no letter crosses and reads what is above, each column from its top to its end, and what is below; also with three columns, a heading over some of them, or a ruled table inside one. It does so only for running text: tables, forms, margin headings and labels beside their text are read as before. The page says `reading_order_column_major_unverified`. Known limit: blocks of short lines side by side (a letterhead, a CV's side panel, a list of ingredients beside the steps) are still read across.
- **Slanted text in PDFs is read.** Browsers, Word and LibreOffice lean the letters of a font that has no italics of its own, as most Hebrew fonts haven't. heocr took such letters for rotated text: the line or word was left out and reported as `rotated_text_not_read`. It now goes by the line the letters stand on, and reads them in their place in the sentence, heading or table cell with their spaces. Text whose line is really turned is reported as before.
- **Fractions in PDFs keep their number.** "2½ כוסות" came out as "1/22 כוסות": the PDF library spells ½ out as 1/2 in a right-to-left line, and its figures joined the 2. The sign is now kept as the page has it, after its number, also where a program draws the two the other way round. The same goes for the other fractions and for №, ™, ℠, ℡, ℃ and ℉, which came out as "No" or "TM" on the wrong side of a number. A fraction written with three characters, such as "2 1/2", stays as written.
- **"<" and ">" keep their meaning in Hebrew PDFs.** In a right-to-left line "<" is drawn as ">", and programs store either the one or the other. "משקל < 50" came out as "משקל > 50" from PDFs made by browsers and LibreOffice, and in some lines from Word. heocr now looks at the sign itself, at the side its point is on, and at the direction of the text around it. This covers < >, ≤ ≥, ≪ ≫, « », ‹ ›, ∈ ∋, ⊂ ⊃ and ⊆ ⊇, in lines and in table cells, for fonts that are part of the file. In an English line with Hebrew in it, the sign is the one the page shows. Arrows, and left-to-right lines with no Hebrew, are not touched. Each change is in the record (`pdf_bidi_punctuation`). Known limit: "<" and ">" can still come out reversed in a line or table cell that holds only Latin letters or numbers, such as "(x > 0, y < 0)", and in a few files elsewhere too.
- **Brackets beside numbers in Hebrew PDFs.** "(כולל 18 אחוז)" could come out as ")כולל 18 אחוז)", and "(1)" as ")1(". The check that looks at a bracket's own shape passed over every line with a number or a Latin letter. It now covers them, and is followed where it leaves fewer brackets without a partner.
- **The last line of an English reference in a Hebrew PDF.** A line with no letters took the document's direction, so "1995." under "London: River Press," came out as ".1995". A short one at the left edge under left-to-right text now belongs to it.
- **Compact borderless PDF tables can retain cells.** Stable, tightly spaced text-layer rows with two numeric lanes and labels get a second look at their gutters.

### Record

- **Opt-in number omission flags and boxes.** `--ocr-flag-numbers` (`ocr_flag_numbers=True`) asks the number reader about scanned cells and ink outside OCR words. Possible body omissions use `unread` entries with `scope: "part_line"` and the suspected word's box. The schema also accepts `line` for a whole line. The record keeps both readings and locates emitted numbers when their source word boxes match. Exports keep the original text.
- **OCR grid cells have a page-frame `bbox`.** Cell boxes follow the table back through deskew, rotation and perspective correction. Empty grid cells also have boxes.

### Fixed

- **Text-layer PDF bracket repair handles short pages.** An unmistakably reversed inline pair can be repaired from its own line. Direct glyph evidence and already resolved Latin pairs keep their positions.

- **PDF ligatures, word gaps and unread text.** The text-layer reader expands Latin presentation ligatures and recovers position-only word gaps from the same spacing rule in both directions. Glyphs without recoverable Unicode and pages with no resulting text are recorded. The CLI reports unread pages on stderr and preserves exit status 0 when export succeeds.

- **The two experimental photo options keep only a confident reading.** With `--ocr-retry-empty` or `--ocr-straighten-photos`, a retried or straightened reading is now kept only if its words' confidence averages at least 50; otherwise the page is read as without the option. Before, both could return words from pictures with no text. **They stay off by default and haven't passed their gate:** on made-up pages the floor stops most of those words, but some textured pictures still yield them, and a kept straightened reading can occasionally read less than the page as it was.

- **Possible outlined headings are marked unread on text-layer PDFs.** The page records the bounding box and partial coverage, and the CLI warns on stderr.

### Added

- **Missed-line recovery on standalone images.** PNG, TIFF and other formats now use the same OCR text-gap recovery as JPEG. The page signal `ocr_line_recovery` records attempted gaps and added lines. Use `--no-ocr-recover-lines` to restore the previous format coverage.

- **Experimental, off by default: removing dotted leaders before OCR.** `--ocr-drop-leaders` (`ocr_drop_leaders=True`) paints over long rows of small, evenly spaced dots, such as a fill-in form's leaders, in the image Tesseract reads. The page flag `ocr_leader_dots_removed` and the signal `ocr_leader_rows` say when it did. **Opt-in, and it hasn't passed its gate:** on made-up pages no page read fewer words with it, but a few read some extra wrong words along with many more right ones. Not measured on a held-out set yet.

## 0.3.1

### Fixed

- **`pypdfium2>=5.14` is now required** (was `>=4.30`). With older versions `heocr` installed but did not work: before 5.0 PDF reading raised errors, and from 5.0 to 5.13 some bracket repairs gave different results.
- **A PDF page box inherited from the page tree is read.** A page may leave out its `MediaBox` or `CropBox` and take it from a parent `/Pages` node. `heocr` read only the page's own entries and took 612 × 792 points (or, for an inherited CropBox, the whole MediaBox) instead. Text outside that box was dropped (reported as `text_outside_page`), and the page size and positions were wrong. The page's box is now the one pdfium renders. Also fixed: a CropBox wholly outside the MediaBox left pdfium a 0 × 0 page that cannot be rendered, so on a scanned page `extract()` raised `ValueError`, and a page with nothing on it was recorded as 0 × 0. Such a page is now read as its MediaBox. Both fixes are on by default; 0.3.0 has both bugs.
- **A tessdata folder without `configs/tsv` is named as the cause.** Tesseract exits with code 0 and writes no TSV from such a folder. With a stock Tesseract model, pages came out as failed OCR calls saying only "no TSV output". The `unread` detail now says that the folder has no `configs/tsv`; HeOCR models already said so. This is on by default.
- **Checksum pins accept the record's `sha256:` prefix** (`phone_model_sha256`, `crnn_sha256`, the handwriting pins and specialist routing configs).
- Clarify PDF page coordinates in the record guide and schema. The `text_sideways_on_screen` flag means the page dimensions and boxes use the visible page before applying `/Rotate`.

### Added

- **A page flag for an empty reading.** A page that OCR reads and gets no text from now has the page flag `ocr_found_no_text`, beside the `unread` entry of the same name. This is on by default.
- **Experimental, off by default: a retry for empty pages.** `--ocr-retry-empty` (`ocr_retry_empty=True`) reads a page with no word again, with Tesseract's local (Sauvola) threshold, and keeps the second reading only if it has a word. Not measured on a held-out set yet.
- **Experimental, off by default: straightening turned photos.** `--ocr-straighten-photos` (`ocr_straighten_photos=True`) looks on image inputs for a turn between 3 and 44 degrees and straightens the image before OCR. Boxes stay in the page's own coordinates. Not measured on a held-out set yet.

The `fast-mix` profiles keep their fixed settings and do not accept either option.

### Record

- **Cells of ruled PDF tables have their own `bbox`** (optional, on by default). It is set from the ruled grid for the cells of tables read from a PDF's text layer, including empty and merged cells. Cells without a known position have none. [docs/record.md](docs/record.md#table-cells) now also documents the cells' logical (right-to-left) order and which page a cell is on. The schema and `heocr.validate` check the field. Text, Markdown, CSV, XLSX and DOCX output do not use it.

## 0.3.0

### Changed

- The CLI defaults to the fixed Modern MEASURED model for Hebrew OCR. Set it up with `heocr --download-model heocr_modern_measured`.
- Source and wheel installs use local OCR weights. When the legacy default `heocr_modern_v1` is unavailable, the reader falls back to installed stock Tesseract `heb` and flags `bundled_model_unavailable`. Package publication is a separate, manually approved step.
- **Model provenance records the final deposits** for the previously distributed bundled models. The weights and their SHA-256 hashes did not change. `heocr_modern_v1`'s notice is from the v4 deposit.

### Added

- **Experimental Automatic OCR.** Opt in with `--ocr-model auto` or `ocr_model="auto"`. It selects from four pinned measured routes for modern documents, old print, modern literature and pointed Hebrew. The same model setting accepts a manual domain selector. The document and OCR block records include the route decision.
- **One-time model setup.** `heocr --download-model auto` installs all four measured weights in the local cache, checking the pinned release revisions, sizes and SHA-256 digests. Document extraction runs offline.
- An optional local CPU CRNN model can read printed Hebrew lines on OCR pages using Tesseract’s line boxes.
- `heocr regress` runs the frozen local engineering checks for a release candidate and writes a private report.

### Fixed

- **Balance automatic OCR on scans.** Unpointed probes choose a clear score winner or the nearest calibrated domain profile. Born-digital inputs keep the modern documents route.
- **Retry empty rectified table cells at native scale.** When a reduced crop reads blank, a confident native-scale reading can keep its text and let the existing grid validation accept the table.
- **Bridge thin stroke dropouts in closed table cells.** Scanned PDF cells can use a repaired OCR crop when repeated gaps cut across printed strokes. The table grid and page geometry are preserved.
- **Bridge thin dropouts in scanned PDF text.** Repeated gaps across printed strokes can be repaired in the OCR working raster when the reading corroborates a prose column. A shallow turn is applied when it exposes those gaps and the repaired reading confirms the column. Page geometry is preserved.
- **Prepare low-resolution grayscale scans for OCR.** Page-sized continuous-tone PNG and TIFF scans with a declared low DPI use a larger working raster while retaining the source resolution and point geometry.
- **Recover corroborated blue form entries.** Sparse blue words or numbers on a mostly neutral scan can be read separately and added with their own boxes when the original OCR leaves that region uncovered.
- **Restore Hebrew prose ellipses after OCR.** A three-dot run attached to Hebrew prose can be restored to an ellipsis. The text-layer and `--no-repairs` paths preserve the original reading.
- **Recover ruled tables from camera JPEGs with broken strokes.** If ordinary grid detection fails, corroborate the grid against ink on each cell edge before attempting the existing validated cell reads.
- **Read corroborated blue checkmarks on scanned forms.** A visible tick inside a printed box is emitted with its location when companion empty outlines corroborate the form geometry.
- **Recover missed narrow prose on partially read camera JPEGs.** Add a line only when two crop reads corroborate it and its box is separate from existing text. Keep the original page reading.
- **Join reversed Hebrew line fragments on camera JPEGs.** Confirm that both fragments form one row inside a text column with two crop reads before joining their original words.
- **Recover missed text bands on scanned PDFs.** HeOCR proposes line boxes from unread pixels and adds corroborated, non-overlapping reads within an existing text track.
- **Recover text on shaded bands in partially read scans.** A crop-confirmed line can be added when its background is consistently darker than the paper and it fits an existing text track.
- **Recover narrow prose and remove spurious overlapping fragments on scanned PDFs.** Two independent crop reads corroborate each change. Narrow lines are placed in their own paragraphs to preserve native reading order.
- **Preserve corroborated cell text on scanned forms.** On grids with tall cells, a native page reading can recover cell text omitted by isolated cell OCR when a crop confirms the same words.
- **A number beside a Latin parenthetical keeps its place in RTL text-layer lines.** In a line like "משנת 2018 (Assigning responsibilities), ..." the year and the parenthetical were read as one left-to-right run, so the year came out after the Latin text, with a bracket on each side ("Assigning responsibilities) 2018)"). Where the document's brackets were mirrored, both brackets then opened the same way. The brackets now take the paragraph's direction when the number stands outside them, as the page shows it, and the pair is read "(" then ")" whatever characters the layer gives it (LibreOffice writes both as ")"). A number inside the brackets ("(Annual Report 2020)") stays in the Latin run.
- The document's bracket mirroring (`rtl_bracket_order`) never changes a block twice.
- Reported by an outside tester on an invented LibreOffice PDF, on 0.1.2 and 0.2.0rc1. Its effect is not measured on a held-out set yet.
- **Tesseract runs with a one-thread limit.** The configured limit is recorded as `tesseract:threads` in `producer.components`.
- **Unruled tables on OCR pages are returned in row order.**
  - Tesseract reads a page block by block. On a table without rulings it can read each column as a block of its own, so every cell of one column came out, then every cell of the next.
  - heocr now finds such a table from the boxes of Tesseract's words (`heocr.pdf.ocrrows`): runs of at least 3 rows of short pieces a column gap apart, whose rows Tesseract read as lines of their own, with columns that line up in every row. Its cells are given back in rows, as a table block (`unruled_table`) placed among the page's blocks by its top edge.
  - A table Tesseract already read row by row keeps its order, and so does prose in columns. A run whose columns do not line up is left as Tesseract read it.
  - A number Tesseract split over two blocks, and the number model read again whole, could come out twice; in such a table the repeat is dropped, and the block records it (`ocr.duplicate_lines_dropped`).
  - Its effect is not measured on a held-out set yet.

### Record

- On OCR pages: the block flag `unruled_table`, the page flag `unruled_tables` and the key `ocr.duplicate_lines_dropped` (additive, within v1).

## 0.3.0a2 (2026-11-20, a pre-release of 0.3.0)

Documentation only beyond 0.3.0a1: the same code, with results measured on generated documents removed from the README, the changelog and the release notes, as in 0.2.1, and the guide to consuming heocr's output (`docs/agent-guide.md`).

## 0.3.0a1 (2026-11-20, a pre-release of 0.3.0)

A pre-release from `main`, to try what comes after 0.2.0: Word output, the command-line warning for a missing OCR model, and a fix for correct OCR layers over pages of amounts, dates and codes. Its changes are not measured on a held-out set yet.

### Added

- **Word output:** `doc.to_docx()`, `heocr.write_docx(doc, path)`, and `-f docx` on the command line (or `-o name.docx`).
  - Paragraphs are right to left, with Hebrew runs marked right to left, in Arial at 12 pt.
  - Headings use Word's Heading 1–6 styles. List items keep their labels as read. Tables are Word tables, right to left when the table is, with their merged cells. Each page of a PDF starts on a new page.
  - Notes, comments, headers and footers follow the body in their own sections, as in `doc.text`. Their titles are Hebrew when most of the body is Hebrew ("הערות שוליים", "כותרות עליונות"), else English.
  - Known limitation: footnote and endnote references are not marked in the body, as in `doc.text`; the notes are listed, with their numbers, in their section.
  - The file is a plain OOXML package written with the standard library: no new dependency. heocr's own DOCX reader reads it back to the same body text.
  - Writing a Word file to a terminal is refused: give `-o` or redirect the output.
- **A missing OCR model is reported on the command line.** An install from the repository has no bundled models, so the default model falls back to stock Tesseract, flagged `bundled_model_unavailable`. The command line now prints a warning on stderr whenever that happens, even with `-q`,.

### Fixed

- **A correct OCR layer over a page of amounts, dates and codes is no longer dropped as foreign.**
  - A page under an OCR layer with little Hebrew was taken for another language's OCR (`foreign_ocr_layer`) and read again, its layer ignored. A table of numbers and codes has no Hebrew either, and its layer may well be right, so correct layers were dropped.
  - Foreign now needs Latin text: at least 10 Latin letters in words without a digit, and at least a quarter of the layer's letters and digits. A code such as `QX-418` is not a Latin word. Real foreign layers hold far more.
  - A layer with neither (`ocr_layer_numbers_and_codes`) is kept when its digits agree with a second reading of a few of its lines by the number model (`ocr_layer_kept_by_digits`). Otherwise, or without OCR, the page is read as foreign, as before. Digits never replace a layer that was kept before.

### Record

- New page flags `ocr_layer_numbers_and_codes` and `ocr_layer_kept_by_digits`, and page signals `latin_word_letters`, `latin_word_share`, `ocr_layer_digit_agreement`, `ocr_layer_digits` and `ocr_layer_digit_confidence` (all additive, within v1).

## 0.2.1 (2026-11-20)

Documentation only: the code is 0.2.0's, with the version changed. Results measured on generated documents are removed from the README, the changelog and the release notes; heocr reports results on real material only (PS-v1, NQ1 and handwriting). 0.2.1 supersedes 0.2.0 and the 0.1 releases.

## 0.2.0 (2026-11-20)

0.2.0 is the code of `0.2.0rc1` with its version and documentation updated. The default OCR model is HeOCR's own `heocr_modern_v1`.

### Note: no niqqud from the default model

The default model, `heocr_modern_v1`, does not output niqqud: on HeOCR's held-out pointed-print test (NQ1) it wrote no vowel marks, so pointed text comes out unpointed. Stock Tesseract's `heb` model recovers some of them: 24.6% of the vowel marks with tessdata_best and 32.6% with tessdata_fast, read by plain Tesseract. To read pointed text with stock Tesseract, use `--ocr-model heb` (or `ocr_model="heb"`); it reads with the `heb` model installed with your Tesseract, which is tessdata_fast in Homebrew and most Linux packages. Pointed-text support is planned.

### Held-out results (real pages only)

All figures come from real held-out sets: photographs of real printed or handwritten pages that no HeOCR model was trained, tuned or chosen on, scored once under rules fixed before the run. They were measured with heocr 0.2.0. 95% intervals are in brackets.

**Printed pages photographed by phone (PS-v1).** 12 pages of modern printed Hebrew, typeset by us, printed and photographed with three phones (154 photos).

- heocr's own model adds nothing here: +0.08 points of character error against stock Tesseract's model inside heocr [−0.74, +1.28].
- Against plain Tesseract (tessdata_best), heocr is slightly worse on flat photos from all phones: +3.6 points [+1.5, +6.3]. On the headline photos (flat, main phone) the difference is +1.0 [−0.3, +2.6], not significant.
- heocr finds more of the numbers: 76.8% against 69.9% on the headline photos.

Not a sample of real-world documents: one printer, three phones, our typesetting.

**Pointed print (niqqud) photographed by phone (NQ1).** 25 pages of modern pointed Hebrew in open fonts, 101 photos.

- heocr's default model writes no niqqud: pointed text comes out unpointed.
- Stock Tesseract (tessdata_best) recovers 24.6% of the vowel marks.
- On the letters alone, heocr matches stock Tesseract's model inside heocr: +0.6 points [−0.1, +1.3].

Modern pointed print in open fonts, not old pointed books.

**Handwriting (not supported yet).** On 225 held-out handwritten lines by 10 writers, from ivrit.ai's [Hebrew handwriting OCR benchmark](https://huggingface.co/datasets/ivrit-ai/hebrew-handwriting-ocr-benchmark) (test split), every reader gets most characters wrong: heocr 83.1% character error [79.3, 88.0], stock Tesseract 75.4% [71.0, 80.4]. No HeOCR model is trained on handwriting.

### Added

- **The default OCR model is HeOCR's modern-print model, `heocr_modern_v1`**, for every document, when `--ocr-lang` is `heb`.
  - `--ocr-model heb` (or `stock`; `ocr_model=None` in Python) reads with stock Tesseract, as 0.1 did. With another `--ocr-lang`, such as `heb+eng`, stock Tesseract reads with it.
  - `--ocr-model oldprint` reads with the old-print model, `heocr_oldprint_v1` (and `modern` names the default).
- **`--ocr-model auto`** (`ocr_model="auto"`), opt-in, picks one OCR model per document from the route table (`heocr.ocr.routes`: modern and old print).
  - When the table offers one model, there is no probe.
  - Otherwise a probe samples up to 8 lines from up to 3 OCR pages, read again by each other candidate, and switches only when one scores clearly better. The deciding page is then read again by it.
  - Every OCR block records `ocr.model_route` (mode, domain, reason, and the probe's scores).
- **Bundled models:** the models in `MODELS` gain a `domain` and a `bundled` flag, and a model shipped inside the package (`heocr/models_data/`) resolves without a download, after the download cache.
- **HeOCR's own models ship inside the wheel:** `heocr_modern_v1` (modern and office print, [10.5281/zenodo.24395097](https://doi.org/10.5281/zenodo.24395097)) and `heocr_oldprint_v1` (old and rabbinic print, [10.5281/zenodo.24395013](https://doi.org/10.5281/zenodo.24395013)), both Apache-2.0, with their notices. The default's held-out results are above; `heocr_oldprint_v1` is not measured on a held-out set yet.
  - Without the bundled files (an install from the repository), stock `heb` reads instead, and the document is flagged `bundled_model_unavailable` (with `auto`, `routed_model_unavailable`).

### Fixed

- **Table cells keep their order in right-to-left rows of numbers and codes** [#112].
  - A band of the page with no Hebrew letter took its direction from its own letters. A row of amounts and dates has none, and a single Latin code among them made the band left to right, so its cells came out in reverse. Such a band now follows the document's direction, unless half its words or more are Latin words.
  - Inside a row, a Latin code next to numbers was one left-to-right run, so the cells around it came out in visual order. A gap between cells holding digits is now a segment separator: no direction run crosses it. Latin text is never split this way.
  - Some rows still come out in order but split over several lines, where cells lie a column gap apart.
  - Its effect is not measured on a registered held-out set yet.
- **A page of short cells under an OCR layer is checked, and a wrong layer there is replaced.**
  - The check of a foreign OCR layer reads a few of its lines again, but only lines of at least 8 letters. A table of one-word cells (codes, numbers, dates) had none, so its layer was never checked and was kept by default, wrong or right.
  - Such a page's short lines are now pooled until a group reaches 8 letters (`LAYER_CHECK_POOLED`), so the check runs and a disagreeing layer is flagged.
  - Replacing such a layer is possible but off by default (`LAYER_POOLED_REPLACE`): on a pooled page where neither side has words enough to spell-check, a reading at least 85% confident that shares under 35% of the layer's letters would replace it. Its evidence is one tuned page, and evaluation's held-out check found no page for it to act on, so the page is flagged (`ocr_layer_disagrees_kept`) instead.
- **A Tesseract call that fails or times out is never silent.** A second reading of numbers, a layer check, the page-number pass or a table cell caught the failure, carried on without its reading, and left no trace, so a slow or paused machine could change the output unseen. Every failed call is now counted: its page is flagged `ocr_call_failed` (with `signals.ocr_calls_failed`), and the document is flagged and gets an `unread` entry, `ocr_call_failed`.

### Record

- New page signal `ocr_layer_check_pooled` (additive, within v1).
- New flag and unread reason `ocr_call_failed`, and page signal `ocr_calls_failed` (additive, within v1).
- New document flags `bundled_model_unavailable` and `routed_model_unavailable` (additive, within v1).

## 0.1.2

### Added

- **`--force-ocr`** (`force_ocr=True`): reads every PDF page by OCR, its text layer ignored. It's a workaround for a text layer heocr reads badly, such as the pointed OCR layers in the known issues. The page keeps its class; its route is `ocr` and it is flagged `ocr_forced`. It needs OCR, so it cannot be combined with `--no-ocr`.

### Fixed

- **Pointed text in an OCR layer that gives each mark its own slot is read whole.**
  - Some OCR layers, Internet Archive's among them, give every character of a word, its niqqud and cantillation marks included, an equal share of the word's box. A mark then sits beside its letter, not on it.
  - heocr attached each mark by position to the nearest letter, often the wrong one, and the slot it left read as a gap between words, so pointed lines came out in fragments.
  - A mark on no letter now joins the letter before it in the layer's stream, which such layers write in logical order, and that letter's box takes in the mark's slot. Marks on their letter are read as before.
  - Unpointed layers are unchanged. Its effect is not measured on a held-out set yet.

- **A scrambled OCR layer over a table page is replaced when our reading strongly disagrees.**
  - A foreign OCR layer is replaced only when our confident reading disagrees with it and the layer is misspelt on its own evidence (at least 15% of its words) and well beyond our reading.
  - A table page's layer is mostly short cells, numbers and dates, which a scrambled layer misspells less, so such a layer could stay under that floor and be kept, though the two readings shared few of their letters.
  - When they share under 35%, and our reading is clearly credible (confidence at least 80, with enough words of its own to be spell-checked), the layer's own floor is now 10%; the margin over our reading still holds.
  - It fixes one known case, not a class.

### Record

- New option `force_ocr` in `options`, and page flag `ocr_forced` (both additive, within v1).

## 0.1.1

### Fixed

- **A number reading that starts with a slash no longer makes the record invalid.**
  - The path guard checked the OCR readings in a block's `checks.number_readings` (`first`, `second`, `replaced`) as if they were provenance.
  - A reading of a digit run such as `/2.` matched the guard, and `to_dict()` raised ContractError, so the document had no record at all.
  - Those readings are now treated as content, like block text. Every other key is still guarded, including a reading's `model`.
  - Found during development.

- **A scanned page with a small table no longer reads its bare paper as text.**
  - A page's ruled tables are read cell by cell, and the rest of the page is read once with the tables taken out.
  - When that rest was bare paper, Tesseract's global threshold fell inside the paper's texture, and the page gained thousands of characters of symbols and single letters.
  - When no ink is left, not even faint ink (the same tests as for a table cell), the rest is no longer read.
  - Found during development.

- **Faint text beside a scanned table is no longer skipped as bare paper.**
  - The check that the rest of a page holds no ink measured ink as a share of the whole page. A short faint line, 43 to 65 grey levels under the paper, held fewer such pixels than that share, so the rest was skipped and its text lost.
  - Ink is now looked for in 30 pt tiles: the rest counts as bare only when no tile holds 50 pixels 25 levels or more under the paper.
  - Found during development.

- **A cut outline label that two readings agree on is restored.**
  - On a scan whose labels heb cut ("2.2.4." read as "4."), the number model's deeper reading of a low-confidence label is used only when a neighbouring label vouches for the sequence. When the neighbours are cut too, nothing vouches.
  - Now a deeper label that the word's crop and the whole-page reading both give, level for level, is used when no known label next to it contradicts the sequence. It is logged with `agreed: true`.
  - It can be turned off (`LABEL_AGREEMENT`).

### Record

- New page flag `ocr_rest_blank` (additive, within v1): the page's tables were read, and nothing else on it had ink.
- New key `agreed` (additive) on a number reading in `checks.number_readings`: a cut label restored because two readings agree.

## 0.1.0 (D5, release readiness)

0.1.0 is `0.1.0rc1` with only its version changed. Its notes are in `docs/release-notes-0.1.0.md`.

### Record

- `heocr_document.v1` is frozen. A JSON Schema ships with the package, and v1 may only change by adding (docs/contract-v1.md).
- New flags and coverage counts since D4 (all additive, within v1):
  - `table_cell_unconfirmed` (cell flag and unread reason);
  - `repeated_image_text` and `checks.repeated_image`;
  - `image_regions_repeated`, `image_regions_text_in_layer`, `image_regions_blank`, `image_regions_layer_scan`;
  - `rotated_text`, `rotated_text_read`;
  - `deskewed`, with `signals.deskew_degrees`;
  - `numbers_from_second_reading` and `checks.number_readings`;
  - `font_cp1255_shifted`;
  - `ocr_layer_disagrees_kept`, `ocr_layer_unchecked`;
  - `table_cell_garbled` and `table_cell_not_a_number` (cell flags and unread reasons), `faint_ink_read`, `number_read_at_half_resolution` [83, 85];
  - `time_limit_reached`, the unread reason `time_limit` and `options.time_limit` [88];
  - the repair rule `latin_wrap_brackets` [86];
  - in `checks.number_readings`: `label_levels`, `crops`, `chained`, `through_cut_labels` and `page_pass` [77, 80, 82, 84, 89].
- The JSON Schema and the frozen-contract rules [71]; a reference for the record, and CONTRIBUTING [72].
- `image_region_text_in_layer` and `image_region_blank` are no longer unread entries. They are no loss, and are now counted in coverage [65].

### Fixed during development

- **Fonts and layers:**
  - a font that carries Hebrew as its cp1255 byte is decoded (`cp1255_shifted_font`) [56];
  - an invisible OCR layer is checked against a second reading and replaced only when ours is the credible one [57];
  - a kept OCR layer's scan is not read again, unless the layer leaves ink uncovered [62].
- **Line building:**
  - the RTL word space after punctuation is kept;
  - two numbers apart in an RTL line are two runs (UAX #9 N1) [58];
  - a full stop with equal gaps on both sides stands alone [73];
  - a bracket between two numbers in an RTL line takes the paragraph's direction [75].
- **Brackets around Latin text:**
  - a Latin reference's brackets in RTL text are read as shown, and kept through the bracket repair [81];
  - the two brackets of a Latin parenthetical split by a line wrap are paired [86];
  - only lines valid one way and not the other vote on a document's bracket order [87].
- **Numbers on OCR pages:**
  - words with digits get a second reading by the number model [59];
  - so do number segments and split number pieces [70], and a segment's reading replaces only the words its tokens cover [74];
  - one number-model reading of each OCR page restores numbers heb cut, never adding any [80];
  - cut section labels are read whole, guarded by the label sequence [77]: candidates vouch for each other in strict sequence [82], through the cut labels between them [89], and a label read as noise is read again on a few more crops [84];
  - scanned table cells take the number model's reading more often [60], and a cell whose two readings disagree is flagged [61];
  - number cells are read at half resolution too, faint cells are read, and garbled ones flagged [83].
- **Flag precision:**
  - a repeated image is read once, and its later pages get a flagged copy [64];
  - no-loss region outcomes left `unread` [65];
  - vertical layer text is read as its own lines [66];
  - scanned table cells are flagged by uncertainty, not by a disagreement a third reading settles [85].
- **Fonts and image regions:**
  - an OCR reading a private-use code cannot stand for is not a vote [76];
  - small images that hold text are read, and region text is placed in reading order by the box its text covers [78, 79].
- **Safety:** a per-document time limit, off by default, with what is left recorded as unread (D5c) [88].
- **Layout:**
  - a long repeated line is furniture only if one of its numbers varies [63];
  - bracket labels decide a paragraph's bracket order [67];
  - skewed scans are turned straight: ruled tables from 0.3°, text from 1° [68, 69].

### Packaging and safety

- The built package is checked in CI on three systems, with a licence audit of the dependencies [54].
- Hostile and broken input is gathered in one test module. Repository rules forbid corpus text and document files [55].
- The README was rewritten. NOTICE gives a general credit for ported code [50].

## D4: every input format

- **Office files:**
  - DOC, RTF and ODT through LibreOffice to DOCX [34];
  - ODS and XLS to XLSX; ODP and PPT to PPTX [42];
  - each read by our own reader.
- **Images:** image files, each frame a page for OCR [35].
- **PDF:**
  - a spread of two pages is read as two, right page first [36];
  - a web page printed to PDF has its site menu and footer menu given the `navigation` role [38, 51].
- **HTML:** pages read with the standard library's parser [37].
- **XLSX:** each sheet a table block [39].
- **PPTX:** slides in order, with tables, notes and pictures [41].
- **PDF geometry:**
  - positions are in the page's visible box, and text outside it is unread [47];
  - a rotated page is read as displayed, unless its layer is sideways on screen [49, 52];
  - ruled tables inside image regions are read cell by cell [48].
- **Fixes:**
  - masks before OCR use the paper's grey [40, 43];
  - column and table guards [45, 46].

## D3: tables, columns and numbers

- **Page furniture** (running headers and footers) gets the `header` and `footer` roles [23].
- **DOCX** footnote and endnote references are tied to their place [24].
- **Ruled tables:**
  - read from the layer, RTL per document [25];
  - on OCR'd pages, found in the image and read cell by cell [29];
  - repairs in cells and furniture are applied and logged [30].
- **Unruled tables and running-text columns:** read, flagged as never `selection_safe` [28].
- **Numbers:**
  - read a second time by OCR, with reversed digit groups repaired only on confirmation [26];
  - table cells checked and read a second time in `eng`, keeping both readings [31, 33].

## D2: a route for every page class

- **T2** (visual order) is read through the geometric line building [9].
- **Repairs:**
  - the repair framework, with its off switch [10];
  - direction marks, `ð` per font, RTL bracket order, flagged digit groups [15];
  - symbol fonts [20].
- **T3** (broken font mapping): private-use codes are learned from the page by OCR [21].
- **OCR route:**
  - the OCR route through stock Tesseract [12];
  - images embedded in DOCX [18];
  - HeOCR's released models as an option [19].
- **Image regions** are accounted on every text-layer page; OCR that leaves ink unread is flagged [17].
- **DOCX:** `startOverride` restarts its level once [11].

## D1: the package and the contract

- **The package:** its skeleton, the `heocr` CLI and the `heocr_document.v1` contract [2].
- **Identification:** by magic bytes and container parts, never by file name [3].
- **DOCX:**
  - our own `numbering.xml` renderer with Hebrew counting [4];
  - a reader with headings, hidden text, tables and separate notes [5].
- **PDF:**
  - the T1 text-layer route with our own RTL line building [6];
  - page signals and the T1–T6 classifier [7].
