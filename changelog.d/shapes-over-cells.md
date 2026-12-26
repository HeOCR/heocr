- **A block arrow or bar drawn across table cells of a scan is no longer read as letters or digits.** heocr paints over a
  solid, even-toned shape that comes in from a cell's edge before it reads the cell, and flags the cell `drawn_shape`. A
  shaded cell, a shape with text on it, and a mark inside a cell are read as before. Small arrows in a narrow column can
  still be read as text.
