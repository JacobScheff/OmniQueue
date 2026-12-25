"""Regression coverage for the v5 inference path used by the forecast API."""
import unittest

import torch

from ml.data import REFURBISHMENT, UNKNOWN
from ml.events import EVENT_WIDTH, SPIKE, V4, event_slots
from ml.model import build_model


class SpikeInferenceTests(unittest.TestCase):
    def test_checkpoint_forecast_uses_schedule_and_preserves_locks(self):
        settings = dict(architecture=SPIKE, graph=False, num_rides=3, embedding_size=4,
                        hidden_size=8, predict_closed=True)
        model = build_model(**settings).eval()
        with torch.no_grad():
            model.spike.correction.bias.fill_(.5)
        restored = build_model(**settings)
        restored.load_state_dict(model.state_dict())
        day = {"timestamps": [1200], "event_schedule": {
            "known_at": 900, "events": [{"category": "parade", "start": 2100}]}}
        self.assertTrue(event_slots(day, SPIKE))
        self.assertEqual(event_slots(day, SPIKE), event_slots(day, V4))
        history = torch.tensor([[3, UNKNOWN, REFURBISHMENT], [4, UNKNOWN, REFURBISHMENT]])
        calendar = torch.randn(13, 6 + EVENT_WIDTH)
        result = restored.forecast_probabilities(history, calendar, steps=12)
        torch.testing.assert_close(result, model.forecast_probabilities(history, calendar, steps=12))
        torch.testing.assert_close(result.sum(-1), torch.ones(12, 3))
        self.assertTrue((result[:, 1, UNKNOWN] == 1).all())
        self.assertTrue((result[:, 2, REFURBISHMENT] == 1).all())
