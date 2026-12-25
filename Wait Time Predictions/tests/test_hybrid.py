"""The hybrid must be causal, preserve v4 coverage and respect the saved folds."""
from datetime import date, datetime, timedelta
import unittest

import numpy as np
import torch
from torch import nn

from ml.compare_hybrid import Replay
from ml.data import CLOSED, DOWN, OVERFLOW, PARK_TIMEZONE, REFURBISHMENT, UNKNOWN, VOCAB_SIZE
from ml.events import V4
from ml.hybrid import HybridDay, Mixer, fit_mixers, predict
from ml.model import build_model
from ml.test import HORIZON_MINUTES
from ml.wait_rules import Calendar, SLOTS
from ml.wait_rules_v2 import RefinedRules


class HybridTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.manual_seed(14)
        cls.gates = nn.ModuleList([Mixer().eval() for _ in range(3)])
        replay = cls.replay = Replay.__new__(Replay)
        replay.timezone = PARK_TIMEZONE
        replay.device = torch.device("cpu")
        names = ["Space Mountain", "Alice", "Tiana"]
        replay.rides = [{"name": n, "id": str(i)} for i, n in enumerate(names)]
        replay.model = build_model(num_rides=len(names), embedding_size=4, hidden_size=8,
                                   architecture=V4, attention_heads=2, predict_closed=True).eval()
        start = date(2026, 5, 1)
        calendars = [Calendar(start + timedelta(days=i), 12, 204, (), (), ()) for i in range(10)]
        archive = np.random.default_rng(17).integers(1, 10, (10, SLOTS, len(names)))
        replay.rules = RefinedRules(names, calendars, archive, HORIZON_MINUTES)

    def test_mixer_preserves_cdf_constraints(self):
        cdf = torch.linspace(0., 1., OVERFLOW).expand(40, -1)
        result = self.gates[0](torch.randn(40, 30) * 10, cdf, cdf.square())
        self.assertTrue(torch.all(result.diff() >= -1e-6))
        torch.testing.assert_close(result[:, 0], torch.zeros(40))
        torch.testing.assert_close(result[:, -1], torch.ones(40))

    def test_locked_and_non_numeric_tokens_and_five_minutes(self):
        original = torch.tensor([[3, 5, DOWN, CLOSED, REFURBISHMENT, UNKNOWN, OVERFLOW]])
        cdf = torch.linspace(0., 1., OVERFLOW).expand(1, 7, -1)
        inputs = (torch.randn(1, 7, 30), cdf, cdf.square())
        for h in HORIZON_MINUTES:
            result = predict(self.gates, h, inputs, original)
            for output in result.values():
                torch.testing.assert_close(output[:, 2:], original[:, 2:])
                self.assertTrue(torch.all(output[:, :2] < OVERFLOW))
            if h == 5:
                torch.testing.assert_close(result["hybrid"], original)

    def test_calibration_is_reproducible(self):
        features = torch.randn(60, 30)
        a = torch.randn(60, OVERFLOW).softmax(-1).cumsum(-1)
        samples = (features, a, a.square(), torch.ones(60), torch.arange(60) // 10)
        first, second = [fit_mixers(samples, torch.device("cpu")) for _ in range(2)]
        for x, y in zip(first.parameters(), second.parameters(), strict=True):
            torch.testing.assert_close(x, y)

    def test_prefix_and_batch_predictions_match(self):
        first = int(datetime(2026, 6, 1, 8, tzinfo=PARK_TIMEZONE).timestamp())
        times = [first + i * 300 for i in range(192)]
        values = np.random.default_rng(159).integers(1, 11, (len(times), 3))
        values[16:22, 0] = DOWN
        values[:27, 1] = UNKNOWN
        values[:, 2] = REFURBISHMENT
        day = {"rides": self.replay.rides, "tokens": values.tolist(), "timestamps": times,
               "expected_timestamps": times, "timezone": "America/Los_Angeles"}
        prefix = {**day, "tokens": day["tokens"][:24], "timestamps": times[:24]}
        live = self.replay.forecast(self.gates, prefix)
        with self.assertRaises(ValueError):
            self.replay.forecast(self.gates, day)
        self.replay.days = {"2026-06-01": day}
        self.replay.calendar = {}
        count = 0
        for _, h, inputs, original, _, _ in self.replay.batches(["2026-06-01"], "test"):
            batch = predict(self.gates, h, inputs, original)
            for key in batch:
                torch.testing.assert_close(live[h][key], batch[key][23])
            count += 1
        self.assertEqual(count, len(HORIZON_MINUTES))

    def test_unsupported_rule_mass_uses_neural_input(self):
        day = Calendar(date(2026, 6, 1), 12, 204, (), (), ())
        tokens = np.full((20, 3), UNKNOWN)
        context = HybridDay(self.replay.rules, day, tokens, [15])
        probs = np.full((1, 3, VOCAB_SIZE), 1 / VOCAB_SIZE, dtype=np.float32)
        features, neural, rules = context.inputs(15, np.array([19]), probs)
        torch.testing.assert_close(neural, rules)
        self.assertTrue(torch.isfinite(features).all())
