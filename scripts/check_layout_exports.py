"""Offline conformance check for the synthetic layout fixtures.

Install hocr-spec and lxml in a development environment, then run from
the repository root with the two local Library of Congress schemas.

    PYTHONPATH=src python -m scripts.check_layout_exports alto-4-4.xsd xlink.xsd

https://www.loc.gov/standards/alto/v4/alto-4-4.xsd
https://www.loc.gov/standards/mets/xlink.xsd
"""

import argparse
from io import BytesIO
from pathlib import Path

from hocr_spec import HocrValidator
from lxml import etree

from heocr import extract
from tests.synth.layout_export import columns, raster
from tests.synth.pdf import PdfPage, lines_block, make_pdf


def samples():
    yield "columns and table", columns(), None
    empty = columns()
    empty.blocks.clear()
    yield "empty", empty, None
    yield "raster", *raster()
    pdf = make_pdf([PdfPage(lines=lines_block([text])) for text in ("שלום עולם", "בוקר טוב")])
    yield "PDF", extract(pdf, ocr=False), pdf


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("alto", type=Path)
    parser.add_argument("xlink", type=Path)
    args = parser.parse_args()

    class XLink(etree.Resolver):
        def resolve(self, url, public_id, context):
            if url == "http://www.loc.gov/standards/xlink/xlink.xsd":
                return self.resolve_filename(str(args.xlink.resolve()), context)

    xml = etree.XMLParser(no_network=True, resolve_entities=False)
    xml.resolvers.add(XLink())
    schema = etree.XMLSchema(etree.parse(str(args.alto), xml))
    validator = HocrValidator("standard")
    for name, doc, source in samples():
        schema.assertValid(etree.fromstring(doc.to_alto(source).encode(), xml))
        hocr = doc.to_hocr(source).encode()
        etree.fromstring(hocr, xml)  # Enforce well-formed XHTML before the HTML profile check.
        report = validator.validate(BytesIO(hocr), filename=name)
        if not report.is_valid():
            raise SystemExit(report.format("text"))
        print(f"{name} passed ALTO and hOCR validation")


if __name__ == "__main__":
    main()
