import unittest

import numpy as np

from table import POSITION_GROUPS, pass_angle


class PassAngle(unittest.TestCase):
    def test_unsigned_angle_from_the_attack_direction(self):
        cases = (((10.0, 0.0), 0.0), ((10.0, 10.0), 45.0), ((10.0, -10.0), 45.0), ((0.0, 5.0), 90.0),
                 ((-10.0, 0.0), 180.0))
        for (target_x, target_y), expected in cases:
            self.assertTrue(np.isclose(pass_angle(0.0, 0.0, target_x, target_y), expected))


class PositionGroups(unittest.TestCase):
    def test_groups_do_not_overlap(self):
        members = [raw for group in POSITION_GROUPS.values() for raw in group]
        self.assertEqual(len(members), len(set(members)))


if __name__ == '__main__':
    unittest.main()
