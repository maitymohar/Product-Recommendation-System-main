"""Checks for ranking metrics, splits and negative sampling."""

import math
import unittest

import numpy as np
import pandas as pd

from model.data import NegativeSamplingLoader, split_by_time, split_by_user
from model.metrics import evaluate_ranker, ndcg_at_k


class NdcgTest(unittest.TestCase):
    def test_missing_relevant_items_lower_the_score(self):
        relevant = set(range(10))
        ranked = [0] + list(range(100, 109))  # one hit at rank 1, nine missed
        ideal = sum(1 / math.log2(i + 1) for i in range(1, 11))
        self.assertAlmostEqual(ndcg_at_k(relevant, ranked, 10), 1 / ideal)

    def test_perfect_ranking_scores_one(self):
        self.assertAlmostEqual(ndcg_at_k({1, 2}, [2, 1, 3], 10), 1.0)
        self.assertAlmostEqual(ndcg_at_k(set(range(20)), list(range(10)), 10), 1.0)


class EvaluateRankerTest(unittest.TestCase):
    def test_seen_items_are_not_candidates(self):
        result = evaluate_ranker(lambda _u: np.array([9.0, 5.0, 1.0]), {0: {1}}, {0: {0}}, 3, k=1)
        self.assertEqual(result.precision, 1.0)


class SplitTest(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(0)
        self.df = pd.DataFrame({
            "user_idx": np.repeat(np.arange(5), 20),
            "item_idx": np.tile(np.arange(20), 5),
            "interacted_at": rng.permutation(100),
        })

    def test_time_split_never_trains_on_the_future(self):
        train, val, test = split_by_time(self.df, 0.8, 0.1)
        self.assertLess(train.interacted_at.max(), val.interacted_at.min())
        self.assertLess(val.interacted_at.max(), test.interacted_at.min())

    def test_user_split_is_temporal_within_each_user(self):
        train, val, test = split_by_user(self.df, 0.8, 0.1)
        self.assertEqual(len(train) + len(val) + len(test), len(self.df))
        for user in range(5):
            times = [part[part.user_idx == user].interacted_at for part in (train, val, test)]
            self.assertLess(times[0].max(), times[1].min())
            self.assertLess(times[1].max(), times[2].min())


class NegativeSamplingTest(unittest.TestCase):
    def test_labels_and_ratio(self):
        positives = pd.DataFrame({"user_idx": [0, 0, 1], "item_idx": [1, 2, 3]})
        seen = {0: {1, 2}, 1: {3}}
        loader = NegativeSamplingLoader(positives, 2, 50, seen, batch_size=4, num_negatives=4)
        rows = [r for u, i, y in loader for r in zip(u.tolist(), i.tolist(), y.tolist())]
        self.assertEqual(len(rows), 15)
        self.assertEqual(sorted((u, i) for u, i, y in rows if y == 1), [(0, 1), (0, 2), (1, 3)])
        self.assertTrue(all(i not in seen[u] for u, i, y in rows if y == 0))


if __name__ == "__main__":
    unittest.main()
