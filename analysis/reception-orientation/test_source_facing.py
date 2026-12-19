import unittest

import pandas as pd

import source_facing


class SourceFacingTest(unittest.TestCase):
    def test_a_forward_pass_received_counts_as_from_behind(self):
        events = pd.DataFrame({'match': ['m', 'm'], 'event_id': ['1', '2'],
                               'pass_direction_received': ['forward', 'backward']})
        table = pd.DataFrame({'match': ['m', 'm', 'm'], 'event_id': ['1', '2', '3'], 'eligible': [True] * 3,
                              'end_type': ['pass'] * 3, 'pass_angle': [10.0, 90.0, 10.0],
                              'facing': [30.0, 150.0, 90.0]})
        original = source_facing.load
        source_facing.load = lambda: table
        try:
            joined = source_facing.receptions(events)
        finally:
            source_facing.load = original
        self.assertEqual(list(joined.event_id), ['1', '2'])
        self.assertEqual(list(joined.source), [source_facing.FROM_BEHIND, source_facing.OTHER])
        self.assertEqual(list(joined.band), [0, 2])
        self.assertEqual(list(joined.forward), [True, False])

    def test_shares_on_the_pose_receptions(self):
        counts = source_facing.shares(source_facing.receptions(source_facing.directions()))
        self.assertEqual(counts[source_facing.FROM_BEHIND], [{'k': 21, 'n': 110}, {'k': 15, 'n': 94},
                                                             {'k': 13, 'n': 119}])
        self.assertEqual(counts[source_facing.OTHER], [{'k': 165, 'n': 530}, {'k': 58, 'n': 218},
                                                       {'k': 11, 'n': 109}])


if __name__ == '__main__':
    unittest.main()
