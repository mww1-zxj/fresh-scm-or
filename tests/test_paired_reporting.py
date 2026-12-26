import unittest
from src.backtest import paired_by_seed


class FixedScenarioComparison(unittest.TestCase):
    def setUp(self):
        self.rows = [dict(seed=seed, scenario=sc, strategy=plan,
                          cost=seed + (effect if plan == 'B4' else 0))
                     for seed in (7, 9, 11)
                     for sc, effect in [('normal', 10), ('cutoff', -20)]
                     for plan in ('B4', 'B2')]

    def compare(self, rows):
        return paired_by_seed(rows, 'B4', 'B2', 'cost', ['normal', 'cutoff'])

    def test_fixed_mix_is_not_resampled_as_independent_rows(self):
        stats = self.compare(self.rows[::-1])
        self.assertEqual((stats['n'], stats['n_seeds']), (6, 3))
        self.assertEqual(stats['mean_diff'], -5)
        self.assertEqual(stats['bootstrap_ci95'], [-5, -5])

    def test_missing_and_duplicate_pairs_are_rejected(self):
        for bad in (self.rows[1:], self.rows + self.rows[:1]):
            with self.assertRaises(ValueError):
                self.compare(bad)

    def test_one_seed_does_not_claim_precision(self):
        self.assertIsNone(self.compare(self.rows[:4])['bootstrap_ci95'])
