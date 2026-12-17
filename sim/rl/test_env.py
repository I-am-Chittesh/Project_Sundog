import unittest
import numpy as np
from env import SolarFarmGridEnv


class TestSolarFarmEnv(unittest.TestCase):
    def test_action_masks_walls_panels_and_obstacles(self):
        env = SolarFarmGridEnv(num_obstacles=0)
        env.reset(seed=0)
        # At hub (0,0): South (-1) and West (-1) are walls; North (0,1) and East (1,0) are free
        env.pos = (0, 0)
        env.obstacles = set()
        np.testing.assert_array_equal(env.action_masks(), [True, False, True, False])

        # Place obstacle North at (0,1): only East (1,0) remains valid
        env.obstacles = {(0, 1)}
        np.testing.assert_array_equal(env.action_masks(), [False, False, True, False])

        # Adjacent to panel (1,1) at (1,0): North (1,1) is a panel -> masked False
        env.pos = (1, 0)
        env.obstacles = set()
        np.testing.assert_array_equal(env.action_masks(), [False, False, True, True])

        # Boxed-in fallback: if all 4 neighbors blocked, returns all True to prevent crash
        env.pos = (0, 0)
        env.obstacles = {(0, 1), (1, 0)}
        np.testing.assert_array_equal(env.action_masks(), [True, True, True, True])

    def test_phase_switch_reward_and_state_reset(self):
        env = SolarFarmGridEnv(num_obstacles=0)
        env.reset(seed=0, options={"panel_idx": 0})  # Target panel (1,1), dock_spot (1,0)
        env.obstacles = set()
        env.pos = (0, 0)
        env.yaw_deg = 0  # Facing East
        env.prev_dist = 1
        env.visited = {(0, 0), (0, 2)}

        # Move East (action=2) onto dock_spot (1,0)
        _, reward, done, trunc, _ = env.step(2)
        expected_shaping = (1 - env.gamma * 0) * 2.0
        expected_reward = expected_shaping - 0.1 + 30.0  # No turn cost, no revisit, +30 milestone

        self.assertAlmostEqual(reward, expected_reward, places=5)
        self.assertFalse(done)
        self.assertFalse(trunc)
        self.assertEqual(env.phase, 1)
        self.assertEqual(env.goal, (0, 0))
        self.assertEqual(env.yaw_deg, 90)
        self.assertEqual(env.visited, {(1, 0)})
        self.assertEqual(env.prev_dist, 1)

    def test_ten_by_ten_grid_bounds(self):
        env = SolarFarmGridEnv(num_obstacles=0)
        env.reset(seed=0, options={"panel_idx": 99})  # Last panel (19, 19)
        self.assertEqual(len(env.panels), 100)
        self.assertEqual(env.grid_max, 20)
        self.assertEqual(env.target_panel, (19, 19))
        self.assertEqual(env.dock_spot, (19, 18))

        # Top-right corner (20, 20): North and East are outer walls -> masked False
        env.pos = (20, 20)
        env.obstacles = set()
        np.testing.assert_array_equal(env.action_masks(), [False, True, False, True])


if __name__ == "__main__":
    unittest.main()