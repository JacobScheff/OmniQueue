"""Local-only park training and paired scoring."""
import json
import tempfile
import unittest
from pathlib import Path

import torch

from ml.compare_spikes import compare_spikes
from ml.data import TOKEN_LABELS, save_dataset
from ml.events import V4
from ml.fit_spikes import fit
from ml.model import build_model
from ml.park_spikes import load, local_baseline
from ml.parks import settings_for
from ml.test import HORIZON_MINUTES


class ParkSpikeTests(unittest.TestCase):
    def test_unscheduled_park_keeps_source_and_scores_both_splits(self):
        torch.manual_seed(7)
        with tempfile.TemporaryDirectory() as tmp:
            s = settings_for("dollywood", root=Path(tmp), migrate=False, DEVICE="cpu",
                             EPOCHS=1, BATCH_SIZE=2)
            folder = s.DATASET.parent / "trial"
            folder.mkdir(parents=True)
            root = s.CHECKPOINT.parent
            source = root / "runs" / "demo" / "best.pt"
            source.parent.mkdir(parents=True)
            marker = root / "active-model.json"
            marker.write_text(json.dumps({"model_id": "run-demo-best"}))
            rides = [{"id": "123", "name": "Example Coaster"}]
            dates = [f"2026-01-0{i}" for i in range(1, 5)]
            days = {key: dict(tokens=[[2 if i % 6 < 3 else 6] for i in range(16)], rides=rides,
                              timestamps=[1767297600 + 86400*d + 300*i for i in range(16)],
                              timezone="America/New_York") for d, key in enumerate(dates)}
            save_dataset(s.DATASET, dict(version=1, park_id=s.PARK_ID, days=days))
            config = dict(architecture="ride_horizon_v3", num_rides=1, embedding_size=4,
                          hidden_size=8, predict_closed=True)
            torch.save(dict(version=1, park_id=s.PARK_ID, timezone="America/New_York", seed=42,
                            model_state=build_model(**config).state_dict(), model_config=config, rides=rides,
                            token_labels=TOKEN_LABELS, history="full_day", epoch=1, split={"method": "random_days"},
                            train_dates=dates[:1], validation_dates=dates[1:2], test_dates=dates[2:3]), source)
            before = source.read_bytes(), marker.read_bytes()
            baseline = local_baseline(s, folder)
            self.assertEqual(load(baseline)["model_config"]["architecture"], V4)
            head = fit(s, baseline, folder, False)
            fit(s, head, folder, False, joint=True)
            for future in (False, True):
                report = compare_spikes(s, baseline, folder, joint=True, future=future, include_frozen=False)
                self.assertEqual(report["dates"], [dates[3 if future else 2]])
                self.assertEqual(set(report["comparisons"]), {"v4-vs-joint"})
                self.assertEqual(tuple(report["comparisons"]["v4-vs-joint"]["horizons"]), HORIZON_MINUTES)
                self.assertIn("joint", report["spikes"][30])
                self.assertNotIn("head", report["spikes"][30])
            self.assertEqual(before, (source.read_bytes(), marker.read_bytes()))
            with self.assertRaises(FileExistsError):
                local_baseline(s, folder)
