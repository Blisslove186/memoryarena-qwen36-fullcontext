import unittest

from deploy.build_mage_webshop import check_index_counts


class WebShopIndexCounts(unittest.TestCase):
    def test_indexes_every_document_except_the_reported_empty_texts(self):
        counts = {
            "indexed": 1_181_370, "empty": 60, "unindexable": 0, "skipped": 0, "errors": 0
        }
        check_index_counts(counts, 1_181_430)
        with self.assertRaises(RuntimeError):
            check_index_counts(counts, 1_181_431)
        with self.assertRaises(RuntimeError):
            check_index_counts({**counts, "errors": 1}, 1_181_430)
