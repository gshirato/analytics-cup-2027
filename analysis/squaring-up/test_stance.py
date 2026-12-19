import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'reception-orientation'))

from possession_frames import Moment  # noqa: E402
from reception_frames import Other, Sample  # noqa: E402
from stance import body_forward, closing, nearest_opponent, outcome, stance_angle  # noqa: E402

TEAM, RIVAL = 1, 2


def carrier(x=0.0, y=0.0, facing=(1.0, 0.0)):
    """Carrier at (x, y) whose body forward is `facing`."""
    lateral = np.array([-facing[1], facing[0]]) * 0.2
    return Sample((x, y), True, (x + lateral[0], y + lateral[1], x - lateral[0], y - lateral[1]))


def rival(identifier, x, y, goalkeeper=False):
    return Other(identifier, RIVAL, goalkeeper, (x, y), True)


class StanceTests(unittest.TestCase):
    def test_body_forward_is_perpendicular_to_shoulders(self):
        np.testing.assert_allclose(body_forward(carrier(facing=(0.0, 1.0))), [0.0, 1.0], atol=1e-9)

    def test_squared_up_half_turned_and_back(self):
        for facing, expected in (((1.0, 0.0), 0.0), ((0.0, 1.0), 90.0), ((-1.0, 0.0), 180.0)):
            moments = {f: Moment(carrier(facing=facing), [rival(9, 3.0, 0.0)], None) for f in range(8)}
            self.assertAlmostEqual(stance_angle(moments, range(8), 9), expected)

    def test_stance_needs_four_frames(self):
        moments = {f: Moment(carrier(), [rival(9, 3.0, 0.0)], None) for f in range(3)}
        self.assertTrue(np.isnan(stance_angle(moments, range(8), 9)))

    def test_nearest_opponent_ignores_goalkeeper_and_teammates(self):
        moment = Moment(carrier(), [rival(7, 1.0, 0.0, goalkeeper=True), rival(9, 3.0, 0.0),
                                    Other(4, TEAM, False, (0.5, 0.0), True)], None)
        opponent, distance = nearest_opponent(moment, TEAM)
        self.assertEqual(opponent.player, 9)
        self.assertAlmostEqual(distance, 3.0)

    def test_closing_speed_is_positive_when_opponent_approaches(self):
        moments = {0: Moment(carrier(), [rival(9, 4.0, 0.0)], None),
                   7: Moment(carrier(), [rival(9, 3.3, 0.0)], None)}
        self.assertAlmostEqual(closing(moments, 0, 7, 9), 2.5)

    def test_outcome(self):
        def event(end, result=''):
            return {'end_type': end, 'pass_outcome': result}
        self.assertEqual(outcome(event('pass', 'successful')), 1.0)
        self.assertEqual(outcome(event('pass', 'offside')), 0.0)
        self.assertEqual(outcome(event('shot')), 1.0)
        self.assertEqual(outcome(event('possession_loss')), 0.0)
        self.assertTrue(np.isnan(outcome(event('clearance'))))


if __name__ == '__main__':
    unittest.main()
