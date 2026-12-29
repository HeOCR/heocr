- **More raised footnote numbers are kept on scans.** HeOCR can recover a small raised reference after a word ("בחוק9,")
  or a number at the start of a note. It checks the surrounding column and looks for a matching note or
  consecutive references on separate lines. It settles page order first and skips all proposed numbers on a
  page if they would change other text or reorder lines. This can leave isolated or misread marks in place.
  The page flag and count are named `ocr_note_marks_read`.
