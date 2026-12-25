"""Causal checks and scoring contracts for the offline Disneyland experiment."""
import unittest
from datetime import date, datetime, timedelta

import numpy as np
import torch

from ml.compare_rules import aggregate, grid, score, split_dates
from ml.data import CLOSED, DOWN, PARK_TIMEZONE, REFURBISHMENT, UNKNOWN
from ml.test import HORIZON_MINUTES
from ml.wait_rules import Calendar, SLOTS, WaitRules, age_of_reading, numeric
from ml.wait_rules_v2 import Changes, RefinedRules, movement, recovery_age


def schedule(i):
    return Calendar(date(2026, 2, 1) + timedelta(days=i), 12, 204, (), (), ())


class RefinedRuleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(8)
        names = ["Space Mountain", "Nemo", "Tiana", "small world", "Roger Rabbit", "Big Thunder"]
        days = [schedule(i) for i in range(12)]
        records = rng.integers(1, 15, (len(days), SLOTS, len(names)))
        records[:, 30:40, 0] = DOWN
        cls.old = WaitRules(names, days, records)
        cls.model = RefinedRules(names, days, records, HORIZON_MINUTES)
        cls.tokens = records[0].copy()
        cls.tokens[:30, 1] = UNKNOWN
        cls.tokens[25:40, 2] = REFURBISHMENT

    def test_real_time_prefix_and_unchanged_availability(self):
        for exact in (True, False):
            original = self.old.forecast(schedule(15), self.tokens, HORIZON_MINUTES, exact=exact)
            first, full = self.model.compare_forecasts(schedule(15), self.tokens, HORIZON_MINUTES, exact=exact)
            short = self.model.forecast(schedule(15), self.tokens[:48], HORIZON_MINUTES, exact=exact)
            for h in HORIZON_MINUTES:
                np.testing.assert_array_equal(short[h], full[h][:48])
                np.testing.assert_array_equal(first[h], original[h])
                np.testing.assert_array_equal(numeric(first[h]), numeric(full[h]))
                unavailable = ~numeric(first[h])
                np.testing.assert_array_equal(first[h][unavailable], full[h][unavailable])

    def test_median_and_mode_and_sparse_fallback(self):
        start = np.full(100, 5)
        end = np.repeat([4, 5, 6], [40, 35, 25])
        zeros = np.zeros_like(start)
        table = Changes(2, zeros, start, end, zeros, zeros, True)
        query = np.array([0, 1]), start[:2], zeros[:2], zeros[:2], np.array([9, 9])
        np.testing.assert_array_equal(table.lookup(*query, exact=False), [5, 9])
        np.testing.assert_array_equal(table.lookup(*query, exact=True), [4, 9])

    def test_status_transitions_are_not_numeric_jumps(self):
        posts = np.array([4, DOWN, 6, 6, 9])[:, None]
        np.testing.assert_array_equal(recovery_age(posts).ravel(), [10, 0, 1, 2, 3])
        np.testing.assert_array_equal(movement(posts).ravel()[:4], [3, 3, 3, 3])
        self.assertGreater(movement(posts)[4, 0], 3)

    def test_reject_reference_days_and_unavailable_leads(self):
        with self.assertRaises(ValueError):
            self.model.forecast(schedule(0), self.tokens, [5])
        with self.assertRaises(ValueError):
            self.model.forecast(schedule(15), self.tokens, [10])


class WaitRuleTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(17)
        records = self.rng.integers(1, 12, (8, SLOTS, 9))
        records[:, 30:40, 2] = DOWN
        self.model = WaitRules(["Tiana", "small world"] + ["ride"] * 7,
                               [schedule(i) for i in range(8)], records)

    def test_prefix_matches_full_replay_for_every_lead(self):
        tokens = self.rng.integers(1, 12, (SLOTS, 9))
        tokens[:12] = UNKNOWN
        tokens[40:48, 2] = DOWN
        for exact in (True, False):
            full = self.model.forecast(schedule(9), tokens, HORIZON_MINUTES, exact=exact)
            for end in (13, 44, 82):
                prefix = self.model.forecast(schedule(9), tokens[:end], HORIZON_MINUTES, exact=exact)
                for h in HORIZON_MINUTES:
                    np.testing.assert_array_equal(prefix[h], full[h][:end])

    def test_status_and_horizon_boundaries(self):
        tokens = np.full((SLOTS, 9), 5)
        tokens[:60, 0] = UNKNOWN
        tokens[30:35, 2] = DOWN
        tokens[30, 1] = REFURBISHMENT
        pred = self.model.forecast(schedule(9), tokens, [5, 15, 120])
        self.assertEqual(pred[5][30, 3], 5)
        self.assertEqual(pred[15][30, 0], UNKNOWN)
        self.assertEqual(pred[15][30, 1], REFURBISHMENT)
        self.assertEqual(pred[15][30, 2], DOWN)
        self.assertNotEqual(pred[120][30, 2], DOWN)
        self.assertTrue((pred[120][180:] == UNKNOWN).all())
        with self.assertRaises(ValueError):
            self.model.forecast(schedule(9), tokens, [7])
        with self.assertRaises(ValueError):
            self.model.forecast(schedule(1), tokens, [5])

    def test_clock_alignment_and_interpolation(self):
        first = int(datetime(2026, 2, 1, 8, tzinfo=PARK_TIMEZONE).timestamp())
        times = [first + i * 300 for i in range(5)]
        rides = [{"id": "A"}, {"id": "B"}]
        day = {"expected_timestamps": times, "timestamps": times[:3], "rides": rides,
               "tokens": [[1, 2], [2, 3], [3, 4]], "interpolated_ticks": {str(times[1]): []}}
        cal, tokens, slots, observed = grid(day, rides[::-1], PARK_TIMEZONE)
        self.assertEqual((cal.opening, cal.closing), (12, 17))
        self.assertEqual(slots.tolist(), [12, 13, 14])
        self.assertEqual(observed.tolist(), [True, False, True])
        self.assertEqual(tokens[slots].tolist(), [[2, 1], [UNKNOWN, UNKNOWN], [4, 3]])
        self.assertEqual(age_of_reading(tokens)[14].tolist(), [0, 0])

    def test_disjoint_days_and_forward_cutoff(self):
        cp = {"train_dates": ["01"], "validation_dates": ["03"], "test_dates": ["02"]}
        self.assertEqual(split_dates(cp, ["01", "02", "03", "04"], "future"), (["01"], ["04"]))
        cp["test_dates"] = ["01"]
        with self.assertRaises(ValueError):
            split_dates(cp, ["01", "02", "03"], "test")

    def test_shared_errors_coverage_and_standard_accuracy(self):
        row = score(torch.tensor([[3, 1, DOWN, CLOSED]]), torch.tensor([[2, DOWN, DOWN, DOWN]]),
                    torch.tensor([[4, 1, DOWN, CLOSED]]))
        result = aggregate([row, row])
        self.assertEqual(result["shared_pairs"], 2)
        self.assertEqual(result["candidate"]["shared_mae"], 10)
        self.assertEqual(result["baseline"]["shared_mae"], 5)
        self.assertEqual(result["baseline"]["bias"], -2.5)
        self.assertEqual(result["candidate"]["coverage"], .5)
        self.assertAlmostEqual(result["candidate"]["accuracy"], 1 / 3)
        self.assertAlmostEqual(result["candidate"]["token_accuracy"], .25)
