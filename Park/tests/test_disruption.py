"""C++ paired forecast regressions, separate from the planner's full-day mode."""
import unittest

import numpy as np

try:
    import _park_sim as sim
except ImportError:
    sim = None


@unittest.skipIf(sim is None, "Build _park_sim before running the native tests")
class DisruptionTests(unittest.TestCase):
    def setUp(self):
        self.state = sim.DisruptionSnapshot()
        self.state.wait_sec = [-1, 600] + [-1] * 32
        self.state.prior_sec = [600] + [-1] * 33
        self.state.elapsed_sec = [0] * 34
        self.state.background = [0, 1] + [0] * 32
        self.state.attraction = [1] * 34
        self.state.walk_sec = [[1] * 34] * 34
        self.state.reopen_hazard = [[0] * 34] * 6

    def run_branch(self, diversion=1):
        return sim.forecast_disruption(self.state, 64, diversion=diversion)

    def test_guest_capacity_single_destination(self):
        # Rise: 1,200 guests/hour, ten-minute backlog = 200 guests.
        # Falcon: 1,800 guests/hour, 200 extra guests = 400 seconds.
        result = self.run_branch()
        self.assertEqual(result.outside, 0)
        self.assertEqual(result.extra_wait_sec[-1][1], 400)
        self.assertEqual(result.arrivals[-1][1], result.displaced)
        self.assertEqual(self.run_branch().extra_wait_sec, result.extra_wait_sec)
        self.assertTrue(np.all(np.diff(result.arrivals, axis=0) >= 0))

    def test_no_double_count_after_resync(self):
        self.state.elapsed_sec = [1200] + [0] * 33
        self.assertFalse(np.any(self.run_branch().extra_wait_sec))
        self.state.prior_sec = [-1] * 34
        self.assertEqual(self.run_branch().displaced, 0)

    def test_outside_option_unavailable_and_slack(self):
        result = self.run_branch(0)
        self.assertEqual(result.outside, result.displaced)
        self.assertFalse(np.any(result.extra_wait_sec))
        self.state.background = [0] * 34
        self.assertEqual(self.run_branch().extra_wait_sec[-1][1], 0)
        self.state.wait_sec = [-1] * 34
        self.assertFalse(np.any(self.run_branch().arrivals))

    def test_timing_and_repair(self):
        self.state.walk_sec = [[5000] * 34] * 34
        self.assertGreater(self.run_branch().walking[-1][1], 0)
        self.state.background = [1] * 34
        slow = self.run_branch()
        self.state.reopen_hazard = [[1] * 34] * 6
        self.assertLess(self.run_branch().displaced, slow.displaced)
        self.state.attraction = [float("nan")] * 34
        with self.assertRaises(ValueError):
            self.run_branch()
