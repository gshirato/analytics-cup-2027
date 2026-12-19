import unittest

import pandas as pd

from coordinated import receptions
from space_bands import shares


class SpaceBandTests(unittest.TestCase):
    def test_counts_forward_passes_by_distance_and_orientation(self):
        table = pd.DataFrame({'opponent_distance': [1.0, 1.9, 2.0, 7.0], 'facing': [10.0, 170.0, 60.0, 121.0],
                              'forward': [True, False, True, True]})
        result = shares(table)
        self.assertEqual(result['Under 2 m'], [{'k': 1, 'n': 1}, {'k': 0, 'n': 0}, {'k': 0, 'n': 1}])
        self.assertEqual(result['2–5 m'], [{'k': 1, 'n': 1}, {'k': 0, 'n': 0}, {'k': 0, 'n': 0}])
        self.assertEqual(result['5 m or more'][2], {'k': 1, 'n': 1})
        self.assertEqual(sum(cell['n'] for cell in result['All distances']), 4)

    def test_distance_bands_add_up_to_all_receptions(self):
        result = shares(receptions())
        total = sum(cell['n'] for cell in result['All distances'])
        parts = sum(cell['n'] for name in ('Under 2 m', '2–5 m', '5 m or more') for cell in result[name])
        self.assertEqual((total, parts), (1154, 1154))


if __name__ == '__main__':
    unittest.main()
