"""Arithmetic and data-quality checks; these inputs are invented, not study data."""
import importlib.util
from pathlib import Path
import unittest

spec = importlib.util.spec_from_file_location('auto_study_score', Path(__file__).resolve().parents[1] / 'scripts/auto_study/score.py')
scorer = importlib.util.module_from_spec(spec)
spec.loader.exec_module(scorer)


def row(doc, page, kind, reference, auto, default, named, routes):
    return dict(doc_id=doc, page_id=page, half='A', kind=kind, reference=reference,
                auto=auto, fixed_default=default, fixed_kind=named, auto_routes=routes,
                seconds={'auto': 2, 'default': 1, 'kind': 1})


class ScorerTests(unittest.TestCase):
    def test_page_and_document_accounting(self):
        rows = [row('d', '1', 'modern-documents', 'abcd', 'abxd', 'abcd', 'abcd', ['modern-documents', 'pointed']),
                row('d', '2', 'modern-documents', 'abcd', 'abcd', 'abcd', 'abcd', ['modern-documents']),
                row('b', '3', 'old-print', 'abcd', 'abxd', 'axxx', 'abcd', ['old-print'])]
        result = scorer.score(rows, 'A')
        doc = result['categories']['modern-documents']
        self.assertEqual((doc['documents'], doc['pages'], doc['documents_switched'], doc['documents_worse']), (1, 2, 1, 1))
        self.assertEqual(result['categories']['old-print']['auto_gain_fraction'], 2 / 3)
        self.assertEqual(result['pages'][0]['errors']['auto'], 1)

    def test_rejects_mixed_half_and_duplicate_page(self):
        r = row('d', '1', 'pointed', 'ab', 'ab', 'ab', 'ab', ['pointed'])
        with self.assertRaises(ValueError):
            scorer.score([r, r], 'A')
        with self.assertRaises(ValueError):
            scorer.score([r], 'B')
        self.assertIsNone(scorer.score([r], 'A')['categories']['pointed']['auto_gain_fraction'])


if __name__ == '__main__':
    unittest.main()
