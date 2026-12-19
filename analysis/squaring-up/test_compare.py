import unittest

import numpy as np
import pandas as pd

import compare
from compare import GOAL_SIDE, cohort, standardized_difference


def synthetic(effect, seed=0, n=900):
    rng = np.random.default_rng(seed)
    table = pd.DataFrame({
        'match': np.repeat(['a', 'b'], n // 2), 'period': np.tile(np.repeat([1, 2], n // 4), 2),
        'block': np.tile(np.arange(9).repeat(n // 36), 4), 'event_id': [str(i) for i in range(n)],
        'start_type': 'pass_reception', 'end_type': 'pass', 'phase': 'create',
        'long_enough': True, 'end_known': True, 'goal_side_detected': True,
        'goal_side_distance': rng.uniform(1, 6, n), 'goal_side_phi': rng.uniform(0, 180, n),
        'goal_side_closing': rng.normal(size=n), 'goal_side_closing_after': rng.normal(size=n),
        'carrier_speed': rng.uniform(0, 5, n), 'opponents_5m': rng.integers(0, 4, n),
        'opponents_10m': rng.integers(1, 7, n), 'teammates_ahead': rng.integers(0, 8, n),
        'x': rng.uniform(-50, 50, n), 'abs_y': rng.uniform(0, 34, n), 'elapsed': rng.uniform(0.3, 4, n),
    })
    logit = 1.0 + 0.3 * (table.goal_side_distance - 3.5) + effect * (table.goal_side_phi < 30)
    table['success'] = (rng.uniform(size=n) < 1 / (1 + np.exp(-logit))).astype(float)
    return table


class CompareTests(unittest.TestCase):
    def setUp(self):
        self.repeats = compare.REPEATS
        compare.REPEATS = 150

    def tearDown(self):
        compare.REPEATS = self.repeats

    def test_cohort_applies_reach_and_bands(self):
        data, dropped = cohort(synthetic(0.0), GOAL_SIDE)
        self.assertEqual(dropped, 0)
        self.assertTrue((data.distance <= 6.0).all())
        self.assertEqual(set(data.stance), set(compare.BANDS))

    def test_planted_benefit_is_recovered(self):
        result = compare.compare(synthetic(3.0), 'planted')
        self.assertGreater(result.adjusted_difference, 0.1)
        self.assertTrue(result.supported)

    def test_no_effect_is_not_supported(self):
        result = compare.compare(synthetic(0.0), 'null')
        self.assertFalse(result.supported)
        self.assertLess(abs(result.adjusted_difference), 0.1)

    def test_difference_is_antisymmetric(self):
        data, _ = cohort(synthetic(1.0), GOAL_SIDE)
        forward = standardized_difference(data, 'success', True)
        backward = standardized_difference(data, 'success', True, treated=compare.HALF, reference=compare.SQUARED)
        self.assertAlmostEqual(forward, -backward)


if __name__ == '__main__':
    unittest.main()
