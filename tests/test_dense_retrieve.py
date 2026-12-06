"""Regression tests for dense retrieval validation (audit items A1, A3, A6)."""
import sys
import unittest
from pathlib import Path

import faiss
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from dense_retrieve import (check_query_lengths, nearest_rank, validate_index,
                            validate_neighbors, validate_queries)


class Tokenizer:
    def __call__(self, text, truncation=False):
        return {"input_ids": text.split()}


class DenseValidationTest(unittest.TestCase):
    def test_depth_larger_than_index_is_rejected_before_search(self):
        # A1: two indexed chunks requested at depth three must fail, not emit fake neighbors.
        with self.assertRaisesRegex(ValueError, "exceeds"):
            validate_index(["a", "b"], 2, 3)

    def test_real_faiss_sentinel_is_rejected(self):
        index = faiss.IndexFlatIP(2)
        index.add(np.array([[1, 0], [0, 1]], dtype=np.float32))
        scores, rows = index.search(np.array([[1, 0]], dtype=np.float32), 3)
        self.assertEqual(rows[0][-1], -1)  # FAISS pads with -1 when k > ntotal
        with self.assertRaisesRegex(ValueError, "invalid neighbor"):
            validate_neighbors(scores[0], rows[0], 3, 2)

    def test_valid_neighbors_keep_order(self):
        self.assertEqual(validate_neighbors([0.9, 0.5], [1, 0], 2, 2), [(0.9, 1), (0.5, 0)])

    def test_duplicate_and_non_finite_neighbors_rejected(self):
        with self.assertRaisesRegex(ValueError, "duplicate"):
            validate_neighbors([0.9, 0.8], [1, 1], 2, 2)
        with self.assertRaisesRegex(ValueError, "non-finite"):
            validate_neighbors([float("nan"), 0.8], [0, 1], 2, 2)

    def test_index_and_id_counts_must_match(self):
        with self.assertRaisesRegex(ValueError, "IDs"):
            validate_index(["a"], 2, 1)
        with self.assertRaisesRegex(ValueError, "unique"):
            validate_index(["a", "a"], 2, 1)
        with self.assertRaisesRegex(ValueError, "positive"):
            validate_index(["a", "b"], 2, 0)

    def test_queries_validated_before_output(self):
        # A3: invalid later queries are found up front, before any row is written.
        with self.assertRaisesRegex(ValueError, "duplicate"):
            validate_queries([{"query_id": "q", "text": "x"}, {"query_id": "q", "text": "y"}])
        with self.assertRaisesRegex(ValueError, "empty text"):
            validate_queries([{"query_id": "q1", "text": "x"}, {"query_id": "q2", "text": "  "}])
        with self.assertRaisesRegex(ValueError, "no queries"):
            validate_queries([])

    def test_query_truncation_is_refused(self):
        # A6: queries longer than the encoder limit fail instead of being silently truncated.
        queries = [{"query_id": "short", "text": "a b"}, {"query_id": "long", "text": "a b c d"}]
        with self.assertRaisesRegex(ValueError, "long"):
            check_query_lengths(queries, Tokenizer(), 3)
        self.assertEqual(check_query_lengths(queries[:1], Tokenizer(), 3), 2)

    def test_nearest_rank_matches_shared_estimator(self):
        values = list(range(1, 21))
        self.assertEqual((nearest_rank(values, 0.5), nearest_rank(values, 0.95)), (10, 19))


if __name__ == "__main__":
    unittest.main()
