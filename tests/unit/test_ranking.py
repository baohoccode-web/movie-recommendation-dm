import unittest

from movie_rec.evaluation.ranking import rank_candidates


class RankingTests(unittest.TestCase):
    def test_seen_out_of_catalog_and_duplicate_candidates(self):
        self.assertEqual(
            rank_candidates({1: 10, 2: 2, 3: 3, 99: 20}, [1, 2, 3, 3], [1], 10),
            [3, 2],
        )

    def test_stable_ties_and_k(self):
        self.assertEqual(rank_candidates({3: 5, 2: 5, 1: 5}, [3, 2, 1], [], 2), [1, 2])

    def test_missing_scores_are_not_invented(self):
        self.assertEqual(rank_candidates({1: 5}, [1, 2], [], 2), [1])

    def test_nan_is_rejected(self):
        with self.assertRaises(ValueError):
            rank_candidates({1: float("nan")}, [1], [], 2)

    def test_invalid_k(self):
        with self.assertRaises(ValueError):
            rank_candidates({}, [], [], 0)
