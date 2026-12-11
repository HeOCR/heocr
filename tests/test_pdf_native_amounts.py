import unittest

import heocr
from tests.synth.native_tables import cases, expected, pdf


class NativeAmountTest(unittest.TestCase):
    def test_native_amounts_match_authored_rows_and_cells(self) -> None:
        for case in cases():
            with self.subTest(case=case.id):
                data = pdf(case)
                doc = heocr.extract(data, ocr=False)
                raw = heocr.extract(data, ocr=False, repairs=False)
                (table,) = [block for block in doc.blocks if block.kind == "table"]
                (raw_table,) = [block for block in raw.blocks if block.kind == "table"]
                cells = [[(c.text, c.colspan, c.rowspan, "merged_above" in c.flags) for c in row]
                         for row in table.cells]
                self.assertEqual(cells, expected(case))
                changed = 0
                for row, raw_row in zip(table.cells, raw_table.cells, strict=True):
                    for cell, original in zip(row, raw_row, strict=True):
                        if cell.text != original.text:
                            changed += 1
                            self.assertEqual(cell.readings, [
                                {"model": "pdf_text_layer", "text": original.text, "confidence": None},
                            ])
                logs = [r for r in table.repairs if r["rule"] in {"pdf_cell_amount_order", "pdf_cell_sign_order"}]
                self.assertEqual(sum(r["count"] for r in logs), changed)
                self.assertEqual(heocr.validate(doc.to_dict()), [])
