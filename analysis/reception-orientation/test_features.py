import unittest

import numpy as np

from features import attack_sign, facing_angle, movement, pass_angle, relative_angle
from reception_frames import Sample

LENGTH = 105


def samples(position, left, right, frames=range(-7, 1)):
    return {f: Sample(position, True, (*left, *right)) for f in frames}


class FeatureTests(unittest.TestCase):
    def test_relative_angle(self):
        unit = np.array([1.0, 0.0])
        self.assertAlmostEqual(relative_angle(np.array([2.0, 0.0]), unit), 0)
        self.assertAlmostEqual(relative_angle(np.array([0.0, -3.0]), unit), 90)
        self.assertAlmostEqual(relative_angle(np.array([-1.0, 0.0]), unit), 180)

    def test_pass_angle_uses_target_position(self):
        self.assertAlmostEqual(pass_angle((0, 0), (10, 10)), 45)
        self.assertAlmostEqual(pass_angle((5, 5), (-5, 5)), 180)

    def test_facing_goal_and_own_goal(self):
        toward = samples((0.0, 0.0), (0.0, 0.2), (0.0, -0.2))
        away = samples((0.0, 0.0), (0.0, -0.2), (0.0, 0.2))
        self.assertAlmostEqual(facing_angle(toward, range(-7, 1), 1, LENGTH), 0)
        self.assertAlmostEqual(facing_angle(away, range(-7, 1), 1, LENGTH), 180)

    def test_facing_is_invariant_to_attack_direction(self):
        normal = samples((10.0, 5.0), (10.1, 5.2), (9.9, 4.8))
        rotated = samples((-10.0, -5.0), (-10.1, -5.2), (-9.9, -4.8))
        self.assertAlmostEqual(facing_angle(normal, range(-7, 1), 1, LENGTH),
                               facing_angle(rotated, range(-7, 1), -1, LENGTH))

    def test_facing_needs_four_shoulder_frames(self):
        few = samples((0.0, 0.0), (0.0, 0.2), (0.0, -0.2), frames=range(-2, 1))
        self.assertTrue(np.isnan(facing_angle(few, range(-7, 1), 1, LENGTH)))

    def test_degenerate_shoulders_are_missing(self):
        flat = samples((0.0, 0.0), (0.0, 0.01), (0.0, 0.0))
        self.assertTrue(np.isnan(facing_angle(flat, range(-7, 1), 1, LENGTH)))

    def test_movement_toward_goal(self):
        track = {-7: Sample((0.0, 0.0), True, None), 0: Sample((1.4, 0.0), True, None)}
        speed, cosine, sine = movement(track, 0, 1, LENGTH)
        self.assertAlmostEqual(speed, 5.0)
        self.assertAlmostEqual(cosine, 1.0)
        self.assertAlmostEqual(sine, 0.0)

    def test_movement_missing_start(self):
        self.assertIsNone(movement({0: Sample((0.0, 0.0), True, None)}, 0, 1, LENGTH))

    def test_attack_sign(self):
        sides = ['left_to_right', 'right_to_left']
        self.assertEqual(attack_sign(1, sides, 1, 1), 1)
        self.assertEqual(attack_sign(1, sides, 2, 1), -1)
        self.assertEqual(attack_sign(1, sides, 1, 2), -1)


if __name__ == '__main__':
    unittest.main()
