"""Member 3: boundary policies, gate masks and the frozen selection rule."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from apply_rerank import order, should_rerank
from rerank_analysis import policy_metrics, query_metrics, rerank_mask
from tune_rerank_policy import feasible

ROW = {'chunk_ids': ['a', 'b', 'c', 'd'], 'cross_scores': [0.1, 0.9, 0.5], 'agreement': 1.0, 'gap': 0.0}
RERANK_ALL = {'agreement_threshold': 2.0, 'gap_threshold': 0.0}
SKIP_ALL = {'agreement_threshold': 0.0, 'gap_threshold': 0.0}


class BoundaryPolicyTest(unittest.TestCase):
    def test_rerank_all_equals_always_and_skip_all_equals_rrf(self):
        for agreement in (0.0, 0.3, 1.0):
            for gap in (0.0, 0.01):
                row = {**ROW, 'agreement': agreement, 'gap': gap}
                self.assertEqual(order(row, should_rerank(row, 'adaptive', RERANK_ALL)), order(row, True))
                self.assertEqual(order(row, should_rerank(row, 'adaptive', SKIP_ALL)), ROW['chunk_ids'])

    def test_rerank_only_reorders_pool(self):
        self.assertEqual(order(ROW, True), ['b', 'c', 'a', 'd'])

    def test_single_signal_masks(self):
        table = [{'agreement': 0.1, 'gap': 0.5}, {'agreement': 0.9, 'gap': 0.0}]
        self.assertEqual(rerank_mask(table, 0.5, 0.1), [True, True])
        self.assertEqual(rerank_mask(table, 0.5, 0.1, ('agreement',)), [True, False])
        self.assertEqual(rerank_mask(table, 0.5, 0.1, ('gap',)), [False, True])


class MetricTest(unittest.TestCase):
    def test_chunks_fold_to_units_by_best_rank(self):
        mapping = {'c1': 'p1', 'c2': 'p1', 'c3': 'p2'}
        result = query_metrics(['c1', 'c2', 'c3'], {'p2'}, mapping)
        self.assertEqual(result['rr'], 0.5)  # p2 is the second distinct paragraph
        self.assertEqual(result['recall'], 1.0)

    def test_policy_metrics_mix_rrf_and_always(self):
        table = [{'rrf': {'recall': 0, 'rr': 0, 'ndcg': 0.0, 'hit': 0}, 'always': {'recall': 1, 'rr': 1, 'ndcg': 1.0, 'hit': 1}}] * 2
        self.assertEqual(policy_metrics(table, [True, False])['ndcg'], 0.5)
        self.assertEqual(policy_metrics(table, [True, False])['rerank_rate'], 0.5)


class SelectionRuleTest(unittest.TestCase):
    def test_retain_fraction_of_gain(self):
        baselines = {'x': (0.50, 0.60)}
        self.assertTrue(feasible({'x': {'ndcg': 0.59}}, baselines, 0.9))
        self.assertFalse(feasible({'x': {'ndcg': 0.58}}, baselines, 0.9))

    def test_no_gain_requires_matching_always(self):
        baselines = {'x': (0.60, 0.55)}
        self.assertTrue(feasible({'x': {'ndcg': 0.55}}, baselines, 0.9))
        self.assertFalse(feasible({'x': {'ndcg': 0.54}}, baselines, 0.9))


if __name__ == '__main__':
    unittest.main()
