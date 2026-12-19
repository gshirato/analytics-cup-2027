import unittest

import numpy as np
import pandas as pd

from group_effects import adjusted_shares, raw_shares
from groups import NAMES


class GroupEffectsTest(unittest.TestCase):
    def test_raw_shares_follow_each_group(self):
        groups = np.array([0, 0, 1, 1, 1])
        outcome = np.array([1, 0, 1, 1, 0])
        shares = raw_shares(groups, outcome)
        self.assertEqual(len(shares), len(NAMES))
        self.assertAlmostEqual(shares[0], 0.5)
        self.assertAlmostEqual(shares[1], 2 / 3)
        self.assertTrue(np.isnan(shares[2]))

    def test_adjustment_removes_a_difference_explained_by_the_situation(self):
        rng = np.random.default_rng(0)
        n = 4000
        x = rng.normal(size=n)
        groups = np.where(x > 0, 2, 5)            # the situation decides the group
        outcome = (rng.random(n) < 1 / (1 + np.exp(-2 * x))).astype(int)  # and only the situation decides the outcome
        situation = pd.DataFrame({'x': x})
        raw = raw_shares(groups, outcome)
        adjusted = adjusted_shares(situation, groups, outcome)
        self.assertGreater(raw[2] - raw[5], 0.4)
        self.assertLess(abs(adjusted[2] - adjusted[5]), 0.1)


if __name__ == '__main__':
    unittest.main()
