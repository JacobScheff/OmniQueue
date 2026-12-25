"""Checks for archive rendering, location caching, and visualizer inference."""

import io
import json
import tempfile
import threading
import unittest
from contextlib import redirect_stdout
from http.client import HTTPConnection
from http.server import ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from ml.data import CLOSED, DOWN, MISSING, OVERFLOW, TOKEN_LABELS, UNKNOWN, save_dataset
from ml.model import HorizonWaitPredictor, WaitPredictor
from ml.visualize import Handler, PARK_ID, Visualizer, load_locations, observed_ride


class VisualizerTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.root = Path(self.directory.name)
        self.ticks = [1793548800 + index * 300 for index in range(6)]
        self.rides = [{"id": "ride-a", "name": "Ride A"}]
        self.day = {"timestamps": self.ticks, "expected_timestamps": self.ticks,
                    "rides": self.rides, "tokens": [[2]] * 6}
        self.settings = SimpleNamespace(DATASET=self.root / "data.json.gz", CHECKPOINT=self.root / "waits.pt",
                                        DEVICE="cpu", SAMPLES=4, SEED=42, TEMPERATURE=1.0)
        self.save()
        model = WaitPredictor(1, embedding_size=4, hidden_size=8)
        torch.save({"version": 1, "park_id": PARK_ID, "rides": self.rides, "token_labels": TOKEN_LABELS,
                    "model_config": {"num_rides": 1, "embedding_size": 4, "hidden_size": 8},
                    "model_state": model.state_dict()}, self.settings.CHECKPOINT)
        self.app = Visualizer(self.settings)

    def tearDown(self):
        self.app.close()
        self.directory.cleanup()

    def save(self):
        save_dataset(self.settings.DATASET, {"version": 1, "park_id": PARK_ID,
                                            "days": {"2026-11-01": self.day}, "incomplete_days": {}})

    def result(self, job):
        self.app.jobs[job["job"]][1].result(timeout=10)
        return self.app.job_payload(job["job"])

    def test_observed_waits_preserve_zero_overflow_and_statuses(self):
        for token, status, wait in [(0, "OPERATING", 0), (2, "OPERATING", 10),
                                    (OVERFLOW, "OPERATING", "300+"), (DOWN, "DOWN", None),
                                    (CLOSED, "CLOSED", None), (UNKNOWN, "UNKNOWN", None),
                                    (MISSING, "MISSING", None)]:
            with self.subTest(token=token):
                result = observed_ride(self.rides[0], token)
                self.assertEqual((result["status"], result["wait"]), (status, wait))

    def test_coverage_counts_real_cached_days_across_years_without_hiding_gaps(self):
        from datetime import date

        save_dataset(self.settings.DATASET, {"version": 1, "park_id": PARK_ID,
            "days": {"2025-10-18": self.day, "2026-11-01": self.day},
            "incomplete_days": {"2026-11-02": {**self.day, "timestamps": self.ticks[:2],
                                "tokens": [[2], [2]], "reason": "Still collecting"},
                                "2026-11-03": {**self.day, "timestamps": [], "tokens": []}}})
        metadata = self.app.metadata()
        coverage = metadata["coverage"]
        span = (date(2026, 11, 2) - date(2025, 10, 18)).days + 1
        self.assertEqual((coverage["first_date"], coverage["last_date"]), ("2025-10-18", "2026-11-02"))
        self.assertEqual((coverage["cached_days"], coverage["complete_days"], coverage["partial_days"]), (3, 2, 1))
        self.assertEqual(coverage["missing_days"], span - 3)
        self.assertEqual(coverage["observations"], 14)
        self.assertFalse(metadata["days"][-1]["complete"])
        self.assertEqual(metadata["default_day"], "2026-11-02")

    def test_empty_coverage_has_no_invented_dates(self):
        self.settings.DATASET = self.root / "not-yet-downloaded.gz"
        metadata = self.app.metadata()
        self.assertEqual(metadata["days"], [])
        self.assertIsNone(metadata["coverage"]["first_date"])
        self.assertEqual(metadata["coverage"]["missing_days"], 0)

    def test_incompatible_model_is_flagged_before_forecast_and_updates_after_retraining(self):
        checkpoint = torch.load(self.settings.CHECKPOINT, weights_only=True)
        checkpoint["rides"] = [{"id": "old", "name": "Pirate's Lair on Tom Sawyer Island"}]
        checkpoint["train_dates"] = ["2026-10-18", "2026-11-07"]
        torch.save(checkpoint, self.settings.CHECKPOINT)
        original_data = self.settings.DATASET.read_bytes()
        original_model = self.settings.CHECKPOINT.read_bytes()
        metadata = self.app.metadata()
        self.assertFalse(metadata["checkpoint_available"])
        self.assertEqual(metadata["checkpoint_status"]["state"], "needs_training")
        self.assertEqual(metadata["checkpoint_status"]["training_days"], 2)
        self.assertIn("Pirate's Lair", metadata["checkpoint_status"]["message"])
        with self.assertRaisesRegex(ValueError, "Start training a new model"):
            self.app.start_forecast("2026-11-01", "08:15")
        self.assertFalse(self.app.jobs)
        self.assertEqual(self.settings.DATASET.read_bytes(), original_data)
        self.assertEqual(self.settings.CHECKPOINT.read_bytes(), original_model)
        checkpoint["rides"] = self.rides
        torch.save(checkpoint, self.settings.CHECKPOINT)
        self.assertTrue(self.app.metadata()["checkpoint_available"])

    def test_wrong_park_or_unreadable_models_do_not_disable_archive_browsing(self):
        checkpoint = torch.load(self.settings.CHECKPOINT, weights_only=True)
        checkpoint["park_id"] = "another-park"
        torch.save(checkpoint, self.settings.CHECKPOINT)
        self.assertEqual(self.app.metadata()["checkpoint_status"]["state"], "invalid")
        self.assertEqual(len(self.app.day_payload("2026-11-01")["snapshots"]), 6)
        self.settings.CHECKPOINT.write_bytes(b"not a checkpoint")
        self.assertFalse(self.app.metadata()["checkpoint_available"])

    def test_day_payload_distinguishes_interpolation_from_recorded_data(self):
        self.day["timestamps"] = self.ticks[:2] + self.ticks[3:]
        self.day["tokens"] = [[0], [0], [3], [4], [5]]
        self.save()
        result = self.app.day_payload("2026-11-01")
        self.assertEqual(result["timestamps"], self.ticks)
        self.assertEqual(result["snapshots"][1]["source"], "observed")
        self.assertEqual(result["snapshots"][2]["source"], "interpolated")
        self.assertEqual(result["snapshots"][2]["endpoints"], [self.ticks[1], self.ticks[3]])
        self.assertEqual(result["snapshots"][2]["rides"][0]["wait"], 10)

    def test_async_forecast_reuses_jobs_and_does_not_consume_future_actuals(self):
        with redirect_stdout(io.StringIO()) as output:
            first_job = self.app.start_forecast("2026-11-01", "08:15")
            first = self.result(first_job)
        self.assertEqual(output.getvalue(), "")
        self.assertEqual(first["state"], "complete")
        self.assertEqual([row["timestamp"] for row in first["snapshots"]], self.ticks[3:])
        self.assertTrue(all(row["source"] == "predicted" for row in first["snapshots"]))
        self.assertEqual(first_job, self.app.start_forecast("2026-11-01", "08:15"))
        self.day["tokens"][3:] = [[DOWN], [DOWN], [DOWN]]
        self.save()
        second_job = self.app.start_forecast("2026-11-01", "08:15")
        self.assertNotEqual(second_job, first_job)
        second = self.result(second_job)
        self.assertEqual(first, second)

    def test_in_progress_day_can_forecast_after_a_repaired_gap(self):
        expected = self.ticks + [self.ticks[-1] + 300 * i for i in range(1, 8)]
        self.day["expected_timestamps"] = expected
        self.day["timestamps"] = self.ticks[:2] + self.ticks[3:]
        self.day["tokens"] = [[2]] * 5
        save_dataset(self.settings.DATASET, {"version": 1, "park_id": PARK_ID,
                                            "days": {}, "incomplete_days": {"2026-11-01": self.day}})
        payload = self.app.day_payload("2026-11-01")
        self.assertEqual(len(payload["snapshots"]), 6)
        self.assertEqual(payload["snapshots"][2]["source"], "interpolated")
        result = self.result(self.app.start_forecast("2026-11-01", "08:20"))
        self.assertEqual(result["state"], "complete")
        self.assertEqual([row["timestamp"] for row in result["snapshots"]], expected[4:])

    def test_replay_matches_each_independent_forecast_and_loads_once(self):
        for direct in (False, True):
            if direct:
                config = {"num_rides": 1, "embedding_size": 4, "hidden_size": 8,
                          "architecture": "ride_horizon_v3"}
                model = HorizonWaitPredictor(**config)
                torch.save({"version": 1, "park_id": PARK_ID, "rides": self.rides, "token_labels": TOKEN_LABELS,
                            "model_config": config, "model_state": model.state_dict()}, self.settings.CHECKPOINT)
            records = []
            with patch("ml.run.torch.load", wraps=torch.load) as load:
                self.app.replay("2026-11-01", records.append)
                self.assertEqual(load.call_count, 1)
            self.assertEqual(records[0], {"starts": self.ticks[1:], "rides": self.rides})
            self.assertEqual([row["start"] for row in records[1:]], self.ticks[1:])
            for i, record in enumerate(records[1:], 1):
                single = self.result(self.app.start_forecast("2026-11-01", f"08:{i * 5:02}"))
                self.assertEqual(single["forecast_method"], record["method"])
                fields = ("status", "wait", "p10", "p90", "down_probability", "closed_probability")
                self.assertEqual(record["rows"], [[[frame["rides"][0][key] for key in fields]]
                                                   for frame in single["snapshots"]])

    def test_replay_skips_breaks_future_interpolation_and_unobserved_history(self):
        ticks = self.ticks + [self.ticks[-1] + step * 300 for step in (3, 4, 5, 6)]
        self.day["expected_timestamps"] = ticks
        self.day["timestamps"] = ticks[:2] + ticks[3:8]
        self.day["tokens"] = [[2]] * len(self.day["timestamps"])
        self.save()
        records = []
        self.app.replay("2026-11-01", records.append)
        self.assertEqual(records[0]["starts"], [ticks[i] for i in (1, 2, 4, 5, 7, 8)])
        self.assertEqual(len(records[-1]["rows"]), 2)

    def test_disconnected_replay_releases_worker(self):
        send = Mock(side_effect=[None, ConnectionResetError()])
        with self.assertRaises(ConnectionResetError):
            self.app.replay("2026-11-01", send)
        self.assertFalse(self.app.jobs)
        self.assertEqual(self.result(self.app.start_forecast("2026-11-01", "08:15"))["state"], "complete")

    def test_replay_endpoint_streams_header_and_forecasts(self):
        with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
            server.app = self.app
            worker = threading.Thread(target=server.handle_request)
            worker.start()
            client = HTTPConnection("127.0.0.1", server.server_port, timeout=10)
            try:
                client.request("POST", "/api/replay?park=disneyland", json.dumps({"date": "2026-11-01"}))
                response = client.getresponse()
                self.assertEqual(response.getheader("Content-Type"), "application/x-ndjson")
                records = [json.loads(line) for line in response]
                self.assertEqual(records[0]["starts"], self.ticks[1:])
                self.assertEqual([row["start"] for row in records[1:]], self.ticks[1:])
            finally:
                client.close()
                worker.join(timeout=10)

    def test_forecast_fails_if_interpolation_requires_a_future_endpoint(self):
        self.day["timestamps"] = [self.ticks[0], self.ticks[3], self.ticks[4], self.ticks[5]]
        self.day["tokens"] = [[2]] * 4
        self.save()
        job = self.app.start_forecast("2026-11-01", "08:15")
        with self.assertRaisesRegex(ValueError, "Missing 2"):
            self.result(job)

    def test_forecast_cannot_start_during_a_break_or_at_reopening_or_close(self):
        self.day["expected_timestamps"] = self.day["timestamps"] = self.ticks[:2] + self.ticks[4:]
        self.day["tokens"] = [[2]] * 4
        self.save()
        for clock in ("08:10", "08:15", "08:20", "08:30"):
            with self.subTest(clock=clock), self.assertRaises(ValueError):
                self.app.start_forecast("2026-11-01", clock)
        self.assertEqual(self.result(self.app.start_forecast("2026-11-01", "08:25"))["state"], "complete")

    def test_invalid_days_times_and_missing_checkpoints_have_actionable_errors(self):
        with self.assertRaisesRegex(ValueError, "Choose a day"):
            self.app.day_payload("2026-12-01")
        for time in ("08:00", "10:00"):
            with self.subTest(time=time), self.assertRaisesRegex(ValueError, "after opening"):
                self.app.start_forecast("2026-11-01", time)
        self.settings.CHECKPOINT = self.root / "missing.pt"
        with self.assertRaisesRegex(ValueError, "ml/train.py"):
            self.app.start_forecast("2026-11-01", "08:15")

    def test_coordinates_are_cached_and_survive_a_refresh_failure(self):
        import httpx

        path = self.root / "locations.json"
        response = Mock()
        response.json.return_value = {"id": PARK_ID, "children": [
            None, {"entityType": "ATTRACTION", "location": "unknown"},
            {"id": "ride-a", "entityType": "ATTRACTION", "location": {"latitude": 33.81, "longitude": -117.92}},
            {"id": "bad", "entityType": "ATTRACTION", "location": {"latitude": 0, "longitude": 0}},
        ]}
        with patch("httpx.get", return_value=response) as get:
            locations, warning = load_locations(path)
            self.assertEqual(warning, "")
            self.assertEqual(list(locations), ["ride-a"])
            self.assertEqual(json.loads(path.read_text()), locations)
            self.assertEqual(load_locations(path), (locations, ""))
            get.assert_called_once()
        with patch("httpx.get", side_effect=httpx.ConnectError("Offline")):
            saved, warning = load_locations(path, refresh=True)
            self.assertEqual(saved, locations)
            self.assertIn("saved locations", warning)


if __name__ == "__main__":
    unittest.main()
