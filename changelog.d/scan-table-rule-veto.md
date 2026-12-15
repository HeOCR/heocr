- **A scan-table join the link head rules out is undone (`--ocr-scan-tables` with `--join-tables`).** Where heocr's
  rules join two scan tables on adjacent pages and the detector's link head is sure they are two tables (logit −12 or
  less), the join is undone; `checks.scan_table.rule_join_vetoed` names the rules' basis. Default output is unchanged.
