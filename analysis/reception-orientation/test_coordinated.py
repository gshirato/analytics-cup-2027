import unittest

import numpy as np
import pandas as pd

from coordinated import HOLD, LAST_START, receptions, select, starts


def table():
    return pd.DataFrame({'opponent_distance': [0.5, 1.9, 2.0, 6.0], 'facing': [150.0, 130.0, 40.0, 20.0],
                         'forward': [False, True, True, True]})


class CoordinatedTests(unittest.TestCase):
    def test_selection_is_half_open_and_counts_forward_passes(self):
        chosen = select(table(), 0, 2)
        self.assertEqual((chosen.total, chosen.forward, chosen.median, chosen.share), (2, 1, 140.0, 50.0))
        self.assertEqual(chosen.mask.tolist(), [True, True, False, False])

    def test_selection_slides_out_and_back(self):
        sequence = starts()
        self.assertEqual((sequence[0], sequence.max(), sequence[-1]), (0.0, LAST_START, 0.0))
        self.assertTrue(np.all(sequence[:HOLD + 1] == 0.0))

    def test_reproduces_the_nearest_opponent_figure(self):
        data = receptions()
        self.assertEqual(len(data), 1154)
        self.assertEqual(round(select(data, 0, 2).median), 141)
        self.assertEqual(round(select(data, 5, np.inf).median), 35)


if __name__ == '__main__':
    unittest.main()
