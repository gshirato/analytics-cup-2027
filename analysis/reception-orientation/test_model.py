import unittest

import numpy as np
import pandas as pd

from model import BASE, compare


def synthetic(signal, seed=0, n=1200):
    rng = np.random.default_rng(seed)
    table = pd.DataFrame({name: rng.normal(size=n) for name in BASE})
    table['match'] = np.repeat(['a', 'b'], n // 2)
    table['period'] = np.tile(np.repeat([1, 2], n // 4), 2)
    table['block'] = np.tile(np.arange(10).repeat(n // 40), 4)
    table['phase'] = rng.choice(['build_up', 'create', 'rare'], size=n, p=[.49, .49, .02])
    table['facing'] = rng.uniform(0, 180, size=n)
    logit = 0.8 * table.x + signal * np.cos(np.radians(table.facing))
    forward = rng.uniform(size=n) < 1 / (1 + np.exp(-logit))
    table['end_type'] = 'pass'
    table['pass_angle'] = np.where(forward, 10.0, 120.0)
    return table


class ModelTests(unittest.TestCase):
    def test_planted_facing_signal_is_supported(self):
        result, _, _ = compare(synthetic(2.0), 'planted')
        self.assertTrue(result.supported)
        self.assertLess(result.difference, 0)
        self.assertEqual(result.halves_improved, 4)

    def test_no_signal_is_not_supported(self):
        result, _, _ = compare(synthetic(0.0), 'null')
        self.assertFalse(result.supported)
        self.assertLessEqual(result.interval[0], result.difference)
        self.assertGreaterEqual(result.interval[1], result.difference)

    def test_possession_loss_counts_as_no_forward_pass(self):
        table = synthetic(0.0)
        table.loc[:99, 'end_type'] = 'possession_loss'
        table.loc[:99, 'pass_angle'] = np.nan
        result, _, outcome = compare(table, 'loss')
        self.assertEqual(int(outcome[:100].sum()), 0)
        self.assertEqual(result.n, len(table))


if __name__ == '__main__':
    unittest.main()
