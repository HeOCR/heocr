- **A block arrow or bar drawn across table cells of a scan is no longer read as letters or digits.** heocr paints over a
  solid, even-toned shape that comes in from a cell's edge before it reads the cell, and flags the cell `drawn_shape`. This
  also takes off large grey letters of a watermark over a table. A shaded cell, a large cell that a shape only touches, a
  shape with text on it, and a mark inside a cell are read as before. Small arrows in a narrow column, and what is left of
  a watermark, can still be read as text.
