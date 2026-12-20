"""Regression checks for mobile replay and the read API."""

import gzip
import importlib.util
import json
import unittest
from datetime import date, datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

from google.api_core.exceptions import ServiceUnavailable

from ml.data import DOWN, MISSING, interpolate_day, interpolate_forecast_day, validate_day
from ml.forecast_admin import publish_model
from ml.forecast_service import ForecastBusy, ForecastService, display_day, legal_starts
from ml.forecast_store import CHECKPOINT_CHUNK_SIZE, ForecastStore, digest, published_models
from ml.parks import PARKS, get_park


class ForecastServiceTests(unittest.TestCase):
    def make_service(self):
        service = ForecastService(Mock())
        self.addCleanup(service.workspace.cleanup)
        self.addCleanup(service.client.close)
        return service

    def test_failed_archive_write_retries_the_original_live_forecast(self):
        service = self.make_service()
        key = date(2026, 11, 27)
        save = service.store.save_issued
        save.side_effect = [ServiceUnavailable("offline"), None]
        with self.assertLogs(level="ERROR"):
            first = service.finish_forecast("epcot", key, {"start": 300}, True)
        self.assertEqual(service.finish_forecast("epcot", key, {"start": 600}, True)["start"], 600)
        service.finish_forecast("epcot", key, {"start": 900}, True)
        self.assertEqual(save.call_count, 2)
        save.assert_called_with("epcot", key, first)

    def test_invalid_coordinates_only_affect_that_attraction_and_failures_can_recover(self):
        service = self.make_service()
        park = get_park("epcot")
        valid = {"id": "a", "entityType": "ATTRACTION", "name": "Ride",
                 "location": {"latitude": park.latitude, "longitude": park.longitude}}
        rows = [None, {**valid, "id": "b", "location": ["bad"]}, {"entityType": "ATTRACTION"}, valid]
        responses = [ValueError("offline"), rows, []]
        with patch("ml.forecast_service.fetch_park_data", side_effect=responses) as fetch, \
                patch("ml.forecast_service.epoch", side_effect=[1, 30, 61, 62, 22000]):
            with self.assertLogs(level="WARNING"):
                self.assertEqual(service.locations(park), {})
                self.assertEqual(service.locations(park), {})
            self.assertEqual(service.locations(park), {"a": valid["location"]})
            self.assertEqual(service.locations(park), {"a": valid["location"]})
            with self.assertLogs(level="WARNING"):
                self.assertEqual(service.locations(park), {"a": valid["location"]})
            self.assertEqual(fetch.call_count, 3)

    def test_live_and_saved_forecasts_omit_scheduled_breaks(self):
        service = self.make_service()
        park, key = get_park("epcot"), date(2026, 11, 27)
        day = {"timestamps": [300], "expected_timestamps": [300, 600, 1500],
               "tokens": [[4]], "rides": [{"id": "a"}]}
        service.day = Mock(return_value=(key, key, day))
        service.model = Mock(return_value={"ride_ids": ["a"], "version": "v4", "name": "Test", "samples": 1,
                                           "seed": 42, "temperature": 1, "train_dates": [], "test_dates": [],
                                           "validation_dates": []})
        service.checkpoint = Mock()
        now = datetime.fromtimestamp(350, timezone.utc)
        frames = [{"time": datetime.fromtimestamp(tick, timezone.utc).isoformat(), "rides": []}
                  for tick in range(600, 1800, 300)]
        with patch("ml.run.predict", return_value={"snapshots": frames, "as_of": now.isoformat()}):
            live = service.forecast(park, key, None, now)
        self.assertEqual([frame["timestamp"] for frame in live["snapshots"]], [600, 1500])
        service.day.return_value = (key, date(2026, 11, 28), day)
        service.store.issued.return_value = {**live, "snapshots": [{"timestamp": t} for t in (600, 900, 1500)]}
        saved = service.forecast(park, key, None, now)
        self.assertEqual([frame["timestamp"] for frame in saved["snapshots"]], [600, 1500])

    def test_missed_reopening_uses_only_the_new_sessions_readings(self):
        day = {"rides": [{"id": "a"}, {"id": "b"}], "timestamps": [300, 600, 1500, 1800],
               "expected_timestamps": [300, 600, 1200, 1500, 1800, 2100],
               "tokens": [[1, 2], [1, 2], [9, MISSING], [8, DOWN]]}
        repaired = interpolate_forecast_day(day)
        self.assertEqual(repaired["tokens"][2:4], [[9, DOWN], [9, DOWN]])
        self.assertEqual(repaired["interpolated_ticks"]["1200"], [1500, 1800])
        self.assertEqual(legal_starts(day, ["a", "b"]), [600, 2100])
        self.assertEqual(legal_starts(day, ["a"]), [600, 1800, 2100])
        self.assertIs(interpolate_day(day), day)

    def test_legacy_replay_uses_recorded_timestamps_when_no_separate_schedule_exists(self):
        day = {"rides": [{"id": "a"}], "timestamps": [300, 600, 900], "tokens": [[1], [2], [3]]}
        starts = legal_starts(day, ["a"])
        self.assertEqual(ForecastService.default_start(day, starts, False, None), 900)

    def test_manager_reads_publication_status_in_one_batch(self):
        db = Mock(project="forecast-project")
        timestamp = datetime(2026, 11, 27, 18, tzinfo=timezone.utc)
        published = {"active_model": {"name": "Disneyland baseline", "version": "v2", "sha256": "abc"},
                     "previous_model": {"version": "v1"}, "activated_at": timestamp}
        first = Mock(id="disneyland")
        first.to_dict.return_value = published
        another = Mock(id="epcot")
        another.to_dict.return_value = None
        db.get_all.return_value = [first, another]
        with patch("google.cloud.firestore.Client", return_value=db):
            status = published_models(["disneyland", "epcot"])
        self.assertEqual(status["project"], "forecast-project")
        self.assertIsNone(status["error"])
        self.assertEqual(status["parks"]["disneyland"]["activated_at"], timestamp.isoformat())
        self.assertEqual(status["parks"]["disneyland"]["previous_version"], "v1")
        self.assertIsNone(status["parks"]["epcot"])
        db.get_all.assert_called_once()
        db.close.assert_called_once()

    def test_publish_from_latest_path_uploads_the_best_sibling(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            latest = root / "best.latest.pt"
            best = root / "best.pt"
            latest.write_bytes(b"latest weights")
            best.write_bytes(b"best weights")
            store = Mock()
            with patch("ml.forecast_admin.verify_model", return_value={"name": "Best"}) as verify:
                manifest = publish_model(store, get_park("disneyland"), latest)
            self.assertEqual(verify.call_count, 1)
            store.save_checkpoint.assert_called_once_with("disneyland", manifest, b"best weights")
            store.activate.assert_called_once_with("disneyland", manifest)
            best.unlink()
            with self.assertRaisesRegex(ValueError, "no best checkpoint"):
                publish_model(store, get_park("disneyland"), latest)

    def test_checkpoint_read_reassembles_chunks_and_checks_the_digest(self):
        first = b"a" * CHECKPOINT_CHUNK_SIZE
        last = b"b"
        manifest = {"checkpoint_bytes": len(first + last), "sha256": digest(first + last)}
        store = ForecastStore.__new__(ForecastStore)
        store.db = Mock()
        store.checkpoint_chunks = Mock(return_value=[Mock(id="0"), Mock(id="1")])
        chunk_zero = Mock(id="0", exists=True)
        chunk_zero.to_dict.return_value = {"payload": first}
        chunk_one = Mock(id="1", exists=True)
        chunk_one.to_dict.return_value = {"payload": last}
        store.db.get_all.return_value = [chunk_one, chunk_zero]
        self.assertEqual(store.read_checkpoint("epcot", manifest), first + last)
        chunk_one.to_dict.return_value["payload"] = b"x"
        self.assertIsNone(store.read_checkpoint("epcot", manifest))

    def test_only_one_issued_forecast_is_saved_per_operating_day(self):
        store = Mock()
        service = ForecastService(store)
        try:
            key = date(2026, 11, 27)
            first = service.finish_forecast("epcot", key, {"start": 300}, True)
            second = service.finish_forecast("epcot", key, {"start": 600}, True)
            replay = service.finish_forecast("epcot", key, {"start": 900}, False)
            self.assertEqual((first["kind"], second["kind"], replay["kind"]), ("live", "live", "replay"))
            store.save_issued.assert_called_once_with("epcot", key, first)
        finally:
            service.client.close()
            service.workspace.cleanup()

    def test_activation_replaces_the_parks_active_model_in_one_document(self):
        store = ForecastStore.__new__(ForecastStore)
        store.db = Mock()
        reference = store.park("epcot")
        first = {"version": "first"}
        second = {"version": "second"}
        reference.get.return_value.to_dict.return_value = {"active_model": first}
        with patch("google.cloud.firestore.transactional", side_effect=lambda operation: operation):
            store.activate("epcot", second)
        transaction = store.db.transaction.return_value
        target, fields = transaction.set.call_args.args
        self.assertIs(target, reference)
        self.assertEqual(fields["active_model"], second)
        self.assertEqual(fields["previous_model"], first)
        self.assertEqual(transaction.set.call_args.kwargs["merge"], ["active_model", "previous_model", "activated_at"])
        transaction.set.assert_called_once()

    def test_start_excludes_interpolation_using_an_observation_at_the_cutoff(self):
        day = {"rides": [{"id": "ride", "name": "Ride"}], "timestamps": [300, 900, 1200],
               "expected_timestamps": [300, 600, 900, 1200, 1500],
               "tokens": [[4], [6], [MISSING]]}
        self.assertEqual(legal_starts(day, ["ride"]), [600, 1200])
        self.assertEqual(legal_starts(day, ["ride", "absent"]), [600, 1200])
        self.assertEqual(legal_starts(day, ["absent"]), [])

    def test_missed_opening_and_later_gap_allow_forecasts_after_real_readings(self):
        day = {"rides": [{"id": "a", "name": "A"}, {"id": "b", "name": "B"}], "timestamps": [600, 900, 1500],
               "expected_timestamps": list(range(300, 2100, 300)),
               "tokens": [[4, DOWN], [6, 3], [10, 5]]}
        # The collector may already have filled the interior gap.
        collected = interpolate_day(day)
        self.assertEqual(collected["timestamps"], [600, 900, 1200, 1500])
        repaired = interpolate_forecast_day(collected)
        self.assertEqual(repaired["timestamps"], [300, 600, 900, 1200, 1500])
        self.assertEqual(repaired["tokens"][0], [4, DOWN])
        self.assertEqual(repaired["tokens"][3], [8, 4])
        self.assertEqual(repaired["interpolated_ticks"], {"300": [600, 600], "1200": [900, 1500]})
        self.assertEqual(interpolate_forecast_day(repaired), repaired)
        with self.assertRaisesRegex(ValueError, "Missing 1"):
            validate_day(repaired, before=600)
        validate_day(repaired, before=900)
        starts = legal_starts(collected, ["a", "b"])
        self.assertEqual(starts, [900, 1200, 1800])
        self.assertEqual(ForecastService.default_start(collected, starts, True,
                                                     datetime.fromtimestamp(1550, timezone.utc)), 1800)
        display = display_day(collected, {"a", "b"})
        self.assertEqual(display["snapshots"][0]["source"], "interpolated")
        self.assertEqual(display["latest_observation"], 1500)
        self.assertEqual(collected["timestamps"][0], 600)

    def test_opening_requires_a_real_anchor_in_the_same_session_within_daily_limit(self):
        ticks = list(range(300, 2700, 300))
        for expected, observed, starts in [
            (ticks, [], []), (ticks, [1500], [1800]), (ticks, [1800], []),
            (ticks, [1500, 2100], []), ([300, 900, 1200], [900], []),
        ]:
            with self.subTest(expected=expected, observed=observed):
                day = {"rides": [{"id": "a"}], "timestamps": observed,
                       "expected_timestamps": expected, "tokens": [[3] for _ in observed]}
                self.assertEqual(legal_starts(day, ["a"]), starts)

    def test_partial_opening_waits_for_each_rides_first_reading(self):
        day = {"rides": [{"id": "a"}, {"id": "b"}], "timestamps": [600, 900],
               "expected_timestamps": [300, 600, 900, 1200], "tokens": [[4, MISSING], [6, 7]]}
        repaired = interpolate_forecast_day(day)
        self.assertEqual(repaired["tokens"], [[4, 7], [4, 7], [6, 7]])
        self.assertEqual(repaired["interpolated_ticks"]["300"], [600, 900])
        self.assertEqual(legal_starts(day, ["a", "b"]), [1200])
        self.assertEqual(day["tokens"][0], [4, MISSING])

    def test_retired_seasonal_attractions_do_not_block_current_park_forecasts(self):
        day = {"rides": [{"id": "coaster", "name": "Coaster"}],
               "timestamps": [300, 600, 900], "expected_timestamps": [300, 600, 900, 1200],
               "tokens": [[4], [6], [8]], "closing_at": 1500}
        starts = legal_starts(day, ["coaster", "retired-halloween-maze"])
        self.assertEqual(starts, [600, 900, 1200])
        now = datetime.fromtimestamp(950, timezone.utc)
        self.assertEqual(ForecastService.default_start(day, starts, True, now), 1200)
        # An unbounded gap must still block later starts.
        day["tokens"][-1] = [MISSING]
        self.assertEqual(legal_starts(day, ["coaster", "retired-halloween-maze"]), [600, 900])

    def test_forecast_resumes_after_four_partial_snapshots_and_one_repaired_bucket(self):
        rides = [{"id": "a", "name": "A"}, {"id": "b", "name": "B"}]
        ride_ids = {"a", "b"}
        day = {"rides": rides, "timestamps": [300, 900, 1200, 1500, 1800, 2100, 2400],
               "expected_timestamps": list(range(300, 3000, 300)), "closing_at": 3000,
               "tokens": [[1, 4], [1, 4], [MISSING, 5], [MISSING, 6],
                          [MISSING, 7], [MISSING, 8], [6, 9]]}

        starts = legal_starts(day, ride_ids)
        self.assertEqual(starts, [600, 1200, 2700])
        now = datetime.fromtimestamp(2450, timezone.utc)
        self.assertEqual(ForecastService.default_start(day, starts, True, now), 2700)
        display = display_day(day, ride_ids)
        rows = {frame["timestamp"]: frame for frame in display["snapshots"]}
        for tick, minute_a, minute_b in [(1200, 10, 25), (1500, 15, 30), (1800, 20, 35), (2100, 25, 40)]:
            self.assertEqual(rows[tick]["source"], "interpolated")
            self.assertEqual([ride["wait"] for ride in rows[tick]["rides"]], [minute_a, minute_b])
        self.assertEqual(display["latest_observation"], 2400)
        self.assertEqual(day["tokens"][2], [MISSING, 5])

    def test_partial_interpolation_requires_each_observed_endpoint_before_the_forecast(self):
        day = {"rides": [{"id": "a"}, {"id": "b"}], "timestamps": [300, 600, 900, 1200],
               "expected_timestamps": [300, 600, 900, 1200, 1500],
               "tokens": [[1, 2], [MISSING, MISSING], [3, MISSING], [5, 8]]}
        repaired = interpolate_forecast_day(day)
        self.assertEqual(repaired["tokens"][1:3], [[2, 4], [3, 6]])
        with self.assertRaisesRegex(ValueError, "Missing 2"):
            validate_day(repaired, before=1200)
        validate_day(repaired, before=1500)
        self.assertEqual(legal_starts(day, {"a", "b"}), [600, 1500])

    def test_partial_interpolation_leaves_long_gaps_and_operating_breaks_missing(self):
        for timestamps, tokens in (
            (list(range(300, 2400, 300)), [[1]] + [[MISSING]] * 5 + [[7]]),
            ([300, 600, 1200], [[1], [MISSING], [4]]),
        ):
            with self.subTest(timestamps=timestamps):
                day = {"rides": [{"id": "a"}], "timestamps": timestamps,
                       "expected_timestamps": timestamps + [timestamps[-1] + 300], "tokens": tokens}
                self.assertEqual(legal_starts(day, {"a"}), [600])

    def test_public_day_rejects_mixed_source_even_if_indexed(self):
        store = Mock()
        mixed = gzip.compress(json.dumps({"source": "firestore_with_history_prefix"}).encode())
        store.public_day.return_value = {"source": "firestore", "archive_gzip": mixed}
        service = ForecastService(store)
        service.today = Mock(return_value=date(2026, 11, 27))
        service.recorded_day = Mock(return_value={"source": "firestore", "timestamps": []})
        try:
            with self.assertRaisesRegex(ValueError, "No recorded waits"):
                service.day(get_park("disneyland"), date(2026, 11, 21), None)
        finally:
            service.client.close()
            service.workspace.cleanup()

    def test_past_day_reads_directly_from_firestore_when_seed_is_absent_or_partial(self):
        park = get_park("disneyland")
        store = Mock()
        seed = gzip.compress(json.dumps({"source": "firestore", "timestamps": [300]}).encode())
        store.public_day.side_effect = [
            None, {"source": "firestore", "archive_gzip": seed, "complete": False},
            {"source": "firestore", "archive_gzip": seed, "complete": True},
        ]
        service = ForecastService(store)
        service.today = Mock(return_value=date(2026, 11, 27))
        collected = {"source": "firestore", "timestamps": [300, 600]}
        service.recorded_day = Mock(return_value=collected)
        try:
            for key in (date(2026, 11, 25), date(2026, 11, 26)):
                self.assertEqual(service.day(park, key, None)[2], collected)
            self.assertEqual(service.day(park, date(2026, 11, 24), None)[2]["timestamps"], [300])
            self.assertEqual(service.recorded_day.call_count, 2)
        finally:
            service.client.close()
            service.workspace.cleanup()

    def test_history_calendar_includes_live_collector_dates_and_preserves_overnight_opening_date(self):
        park = get_park("disneyland")
        store = Mock()
        store.public_dates.return_value = [{"date": "2026-11-23", "complete": True}]
        service = ForecastService(store)
        archive = Mock()
        service.archives[park.slug] = archive
        night = date(2026, 11, 26)
        prior = date(2026, 11, 25)
        overnight = [datetime(2026, 11, 27, 9, tzinfo=timezone.utc).timestamp()]
        afternoon = [datetime(2026, 11, 25, 22, tzinfo=timezone.utc).timestamp()]
        sessions = {night: overnight, prior: afternoon}
        service.ticks = Mock(side_effect=lambda park, key: (sessions.get(key, []), 0))
        archive.first_before.return_value = datetime(2026, 11, 25, 22, tzinfo=timezone.utc)
        archive.has_snapshots.return_value = True
        try:
            noon = datetime(2026, 11, 27, 20, tzinfo=timezone.utc)
            self.assertEqual(service.dates(park, None, noon, 3), [
                {"date": "2026-11-26", "complete": None},
                {"date": "2026-11-25", "complete": None},
                {"date": "2026-11-23", "complete": True},
            ])
            self.assertEqual(archive.first_before.call_args.args[0].minute, 5)
            self.assertEqual(archive.has_snapshots.call_args_list[0].args[1].minute, 5)
            self.assertEqual(archive.has_snapshots.call_args_list[1].args[0].day, 25)
        finally:
            service.client.close()
            service.workspace.cleanup()

    def test_recorded_day_reuses_count_and_reads_new_rows_without_a_descending_name_index(self):
        store = Mock()
        park = get_park("disneyland")
        service = ForecastService(store)
        ordered = Mock()
        service.archives[park.slug] = ordered
        query = ordered.interval.return_value
        # The SDK's aggregation result consists of batches of alias/value entries.
        query.count.return_value.get.side_effect = [[[Mock(value=count)]] for count in (1, 1, 2)]
        query.stream.return_value = []
        service.ticks = Mock(return_value=([300], 600))
        try:
            for _ in range(3):
                service.recorded_day(park, date(2026, 11, 27), recheck=True)
            self.assertEqual(query.stream.call_count, 2)
            query.order_by.assert_not_called()
        finally:
            service.client.close()
            service.workspace.cleanup()

    @unittest.skipUnless(importlib.util.find_spec("flask"), "Install requirements-forecast.txt for HTTP API tests")
    def test_api_limits_date_paging_and_honors_conditional_refresh(self):
        from ml.forecast_app import create_app

        backend = Mock()
        backend.day_payload.return_value = {"date": "2026-11-27", "payload": "x" * 9000}
        backend.dates.return_value = [{"date": str(index)} for index in range(32)]
        backend.forecast.side_effect = ForecastBusy("Busy")
        client = create_app(backend).test_client()
        self.assertEqual(client.get("/health").json["default_architecture"], "ride_horizon_v4")
        self.assertEqual(client.get("/v1/parks").json["parks"], [park.metadata() for park in PARKS.values()])
        base = "/v1/parks/disneyland"
        first = client.get(f"{base}/day", headers={"Accept-Encoding": "gzip"})
        self.assertEqual(first.headers["Content-Encoding"], "gzip")
        self.assertEqual(json.loads(gzip.decompress(first.data))["date"], "2026-11-27")
        unchanged = client.get(f"{base}/day", headers={"If-None-Match": first.headers["ETag"]})
        self.assertEqual(unchanged.status_code, 304)
        response = client.get(f"{base}/dates?before=2026-11-30")
        self.assertEqual(len(response.json["dates"]), 31)
        self.assertEqual(response.json["next"], "30")
        park, before, _, limit = backend.dates.call_args.args
        self.assertEqual((park.slug, before, limit), ("disneyland", date(2026, 11, 30), 32))
        self.assertEqual(client.get(f"{base}/forecast?start=123").status_code, 400)
        busy = client.get(f"{base}/forecast")
        self.assertEqual(busy.status_code, 503)
        self.assertIn("Retry-After", busy.headers)
