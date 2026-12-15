"""Frozen show schedules in collection, training, replay and forecasting."""

import gzip
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import Mock

import torch

from api import collect
from ml.backfill import cache_opening_shows, reconstruct
from ml.compare_waits import compare, score_pairs, summarize
from ml.data import DOWN, OVERFLOW, UNKNOWN, collect_day, save_dataset, time_features
from ml.events import V4, archived_shows, event_features, event_slots, load_calendar, opening_shows, show_group, with_schedule
from ml.fit_events import fit_events
from ml.model import build_model
from ml.parks import settings_for
from ml.run import predict
from ml.train import train
from ml.verify_waits import holm_adjust, weekly_check


RIDES = [{"id": str(i), "name": f"Ride {i}"} for i in range(3)]


def day(rows, offset=0):
    first = 1793577600 + offset * 86400
    return {"timestamps": [first + 300 * i for i in range(len(rows))],
            "timezone": "America/Los_Angeles", "tokens": rows, "rides": RIDES}


class EventModelTests(unittest.TestCase):
    def test_live_titles_match_the_historical_show_groups(self):
        for name, group in (
            ("Paint the Night", "parade"),
            ("The Celebrate Happy Cavalcade", "cavalcade"),
            ("Fire of the Rising Moons", "fireworks"),
            ("Fantasmic!", "headline"),
            ("Disney Starlight: Dream the Night Away", "parade"),
            ("Happily Ever After", "fireworks"),
            ("Luminous The Symphony of Us", "fireworks"),
            ("Wonderful World of Animation", "projection"),
            ("Festival of the Lion King", "headline"),
            ("WaterWorld", "headline"),
            ("World of Color - ONE", "headline"),
            ("Holiday Clock Parade and Projection Show", "projection"),
            ("Main Street Straw Hatters", "other"),
        ):
            self.assertEqual(show_group(name), group, name)

    def test_history_only_uses_latest_listing_available_at_opening(self):
        tick = int(datetime.fromisoformat("2026-06-04T08:00:00-04:00").timestamp())
        start = {"startTime": "2026-06-04T21:00:00-04:00"}
        show = {"entityType": "SHOW", "name": "Happily Ever After",
                "opening": {"observedAt": "2026-06-04T03:00Z", "showtimes": [start]},
                "history": [{"time": "2026-06-04T12:00:01Z", "showtimes": []},
                            {"time": "2026-06-04T12:00:00Z", "showtimes": [start]},
                            {"time": "2026-06-04T10:00:00Z", "showtimes": []}]}
        self.assertEqual(archived_shows([show], tick), opening_shows([{**show, "showtimes": [start]}], tick))
        self.assertEqual(archived_shows([show], tick-1)["events"], [])
        show["history"] = []
        show["opening"]["observedAtByKind"] = {"showtimes": "2026-06-04T12:05:00Z"}
        self.assertEqual(archived_shows([show], tick)["events"], [])

    def test_local_cache_matches_new_import_and_preserves_wait_data(self):
        with tempfile.TemporaryDirectory() as folder:
            settings = settings_for("epcot", root=Path(folder), migrate=False)
            key = "2026-06-04"
            tick = int(datetime.fromisoformat(key + "T08:00:00-04:00").timestamp())
            show = {"id": "show", "name": "Luminous The Symphony of Us", "entityType": "SHOW",
                    "history": [{"time": key + "T05:00:00Z", "showtimes": [{"startTime": key + "T21:00-04:00"}]}]}
            ride = {"id": "ride", "name": "A", "entityType": "ATTRACTION", "history": [],
                    "opening": {"time": key + "T04:00Z", "observedAt": key + "T03:59Z", "status": "CLOSED"}}
            doc = {"id": settings.PARK_ID, "entityType": "PARK", "range": {"from": key}, "entities": [ride, show]}
            fresh = reconstruct([tick, tick+300], [doc], {"ride"}, "epcot")
            schedule = fresh.pop("event_schedule")
            self.assertEqual(schedule["events"], [{"category": "fireworks", "start": tick + 13 * 3600}])
            save_dataset(settings.DATASET, {"version": 1, "park_id": settings.PARK_ID, "days": {key: fresh}})
            before = settings.DATASET.read_bytes()
            settings.RAW_DIR.mkdir()
            raw = settings.RAW_DIR / (key + ".json.gz")
            def write(document):
                with gzip.open(raw, "wt", encoding="utf-8") as f:
                    json.dump(document, f)
            write({**doc, "id": "different"})
            with self.assertRaisesRegex(ValueError, "history"):
                cache_opening_shows(settings.DATASET, settings.RAW_DIR, "epcot")
            write(doc)
            with redirect_stdout(io.StringIO()):
                for count in (1, 0):
                    self.assertEqual(cache_opening_shows(settings.DATASET, settings.RAW_DIR, "epcot"), count)
            self.assertEqual(load_calendar(settings.DATASET, settings.PARK_ID, V4), {key: schedule})
            self.assertEqual(settings.DATASET.read_bytes(), before)

    def test_opening_snapshot_round_trip_and_later_updates_ignored(self):
        moment = datetime.fromisoformat("2026-11-01T16:00:32+00:00")
        first = int(moment.timestamp()) - 32
        start = {"startTime": "2026-11-01T21:00:00-08:00"}
        live = [{"entityType": "SHOW", "name": "Fantasmic!",
                 "showtimes": [start, start, {}, {"startTime": "bad"}, {"startTime": "2026-11-02T19:00Z"}]},
                {"entityType": "ATTRACTION", "name": "A", "id": "a", "status": "OPERATING",
                 "queue": {"STANDBY": {"waitTime": 15}}}]
        schedule = opening_shows(live, first)
        self.assertEqual(schedule, {"known_at": first, "events": [
            {"category": "headline", "start": first + 13 * 3600}]})
        version, catalog, rides = collect.pack_snapshot(live)
        db = Mock()
        collect.store_snapshot(db, moment, moment.date(), version, catalog, rides, event_schedule=schedule)
        initial = db.collection.return_value.document.return_value.create.call_args.args[0]
        later = {**initial, "sampled_at": datetime.fromtimestamp(first + 300, timezone.utc),
                 "event_schedule": {"known_at": first + 300, "events": []}}
        sample = collect_day([first, first + 300], [initial, later], lambda _: catalog)
        self.assertEqual(sample["event_schedule"], schedule)
        self.assertEqual(event_slots(sample, V4)[3], [first + 13 * 3600])
        self.assertNotIn("event_schedule", collect_day([first, first + 300], [later], lambda _: catalog))

    def test_freeze_windows_duplicates_and_missing_inputs(self):
        sample = day([[1, 2, 3]])
        first = sample["timestamps"][0]
        self.assertEqual(event_slots(sample, V4), ())
        self.assertEqual(time_features([first], events=())[0], time_features([first])[0] + [0.] * 36)
        parade = {"category": "parade", "start": first + 5400}
        schedule = {"known_at": first, "events": [parade, parade, None,
                    {**parade, "start": first, "known_at": first + 1}]}
        sample = with_schedule(sample, schedule)
        self.assertIsNone(event_slots(sample, "ride_horizon_v3"))
        slots = event_slots(sample, V4)
        self.assertEqual(slots[0], [first + 5400])
        for i, minute in enumerate([-90, -30, 0, 20, 45, 90]):
            values = event_features(first + 5400 + minute * 60, slots)
            self.assertEqual(values[:6], [.5] + [float(j == i) for j in range(5)])
        schedule["known_at"] += 1
        self.assertEqual(event_slots(sample, V4), ())
        self.assertEqual(event_slots(with_schedule(sample, {"known_at": first, "events": [parade]}), V4), ())

    def test_calendar_scoped_to_park_and_architecture(self):
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / "waits.json.gz"
            self.assertEqual(load_calendar(source, "park", V4), {})
            archive = {"version": 1, "park_id": "park", "policy": "frozen_before_first_observation",
                       "days": {"2026-11-01": {"known_at": 1234, "events": []}}}
            source.with_name("event-calendar.json").write_text(json.dumps(archive), encoding="utf-8")
            self.assertEqual(load_calendar(source, "park", V4), archive["days"])
            self.assertEqual(load_calendar(source, "other", "ride_horizon_v3"), {})
            with self.assertRaisesRegex(ValueError, "calendar"):
                load_calendar(source, "other", V4)

    def test_zero_initial_effect_and_trainable_history_and_lead_inputs(self):
        kwargs = dict(num_rides=3, embedding_size=4, hidden_size=8, attention_heads=2, dropout=0,
                      predict_closed=True)
        torch.manual_seed(42)
        original = build_model(**kwargs, architecture="ride_horizon_v3").eval()
        torch.manual_seed(42)
        model = build_model(**kwargs, architecture=V4).eval()
        history = torch.tensor([[1, 2, 3], [3, 2, 1]])
        calendar = torch.randn(4, 42)
        reference = original.forecast_probabilities(history, calendar[:, :6], steps=3)
        torch.testing.assert_close(model.forecast_probabilities(history, calendar, steps=3), reference)
        model.train()
        _, states = model(history[None], calendar[None, :2])
        logits = model.horizon_logits(states, history[-1:], calendar[None, 2:], [[2, 3]])
        logits[..., 1].sum().backward()
        for layer, tail in ((model.input, 5), (model.horizon_query[0], 3)):
            grad = layer.weight.grad[:, -36-tail:-tail]
            self.assertTrue(torch.isfinite(grad).all())
            self.assertGreater(grad.abs().sum().item(), 0.)

    def test_chronological_training_and_paired_replay(self):
        with tempfile.TemporaryDirectory() as folder:
            settings = settings_for("disneyland", root=Path(folder), migrate=False, DEVICE="cpu",
                                    HIDDEN_SIZE=8, EMBEDDING_SIZE=4, ATTENTION_HEADS=2,
                                    EPOCHS=1, CHRONOLOGICAL=True, TRAIN_SPLIT=.5,
                                    VAL_SPLIT=.25, TEST_SPLIT=.25, BATCH_SIZE=2)
            days = {f"2026-11-0{i+1}": day([[1, 2, 3], [2, 4, 2], [3, 6, 1], [4, 8, 2]]
                                           if i < 2 else [[1, 8, 3], [2, 6, 2], [3, 4, 1], [4, 2, 2]], i)
                    for i in range(4)}
            for row in days.values():
                row["event_schedule"] = {"known_at": row["timestamps"][0], "events": [
                    {"category": "fireworks", "start": row["timestamps"][2]}]}
            save_dataset(settings.DATASET, {"version": 1, "park_id": settings.PARK_ID, "days": days})
            baseline = settings.CHECKPOINT
            candidate = baseline.with_name("v4.pt")
            with redirect_stdout(io.StringIO()):
                settings.MODEL_ARCHITECTURE = "ride_horizon_v3"
                train(settings)
                settings.CHECKPOINT = candidate
                settings.MODEL_ARCHITECTURE = V4
                train(settings)
                report = compare(settings, baseline, candidate)
                primary = compare(settings, baseline, candidate, primary_only=True)
            self.assertEqual(list(primary["horizons"]), [15, 30, 60, 120])
            self.assertEqual(primary["primary"], report["primary"])
            self.assertEqual(summarize(list(primary["daily"].values())), report["primary"])
            with self.assertRaisesRegex(ValueError, "must follow"):
                compare(settings, baseline, candidate, future_dataset=settings.DATASET)
            later = settings.DATASET.with_name("later.json.gz")
            save_dataset(later, {"version": 1, "park_id": settings.PARK_ID,
                                 "days": {"2026-11-05": day([[1, 2, 3]] * 4, 4)}})
            with redirect_stdout(io.StringIO()):
                future = compare(settings, baseline, candidate, future_dataset=later, primary_only=True)
            self.assertEqual(list(future["daily"]), ["2026-11-05"])
            checkpoint = torch.load(candidate, weights_only=True)
            altered = candidate.with_name("altered.pt")
            torch.save({**checkpoint, "test_dates": checkpoint["test_dates"] + ["2026-11-05"]}, altered)
            with self.assertRaisesRegex(ValueError, "test_dates"):
                compare(settings, baseline, altered)
            with redirect_stdout(io.StringIO()):
                common = compare(settings, baseline, altered, common_holdout=True, primary_only=True)
            self.assertEqual(common["daily"], primary["daily"])
            self.assertEqual(checkpoint["split"]["method"], "chronological")
            self.assertEqual(checkpoint["train_dates"], list(days)[:2])
            self.assertEqual(checkpoint["validation_dates"], list(days)[2:3])
            self.assertEqual(report["dates"], list(days)[3:])
            self.assertEqual(checkpoint["scheduled_training_days"], 2)
            settings.PREDICT_DAY = list(days)[-1]
            settings.STEPS = 2
            sample = days[settings.PREDICT_DAY]
            for scheduled in (True, False):
                if not scheduled:
                    del sample["event_schedule"]
                result = predict(settings, day_override=sample, start_timestamp=sample["timestamps"][1],
                                 print_output=False)
                self.assertEqual(result["event_schedule_used"], scheduled)
                self.assertEqual(len(result["snapshots"]), 2)
            self.assertEqual(report["horizons"][5]["numeric_targets"], 9)
            self.assertEqual(report["horizons"][15]["numeric_targets"], 3)
            self.assertIsNone(report["horizons"][60]["baseline"]["shared_mae"])

    def test_fitting_schedule_columns_preserves_original_weights_and_splits(self):
        with tempfile.TemporaryDirectory() as folder, redirect_stdout(io.StringIO()):
            settings = settings_for("epcot", root=Path(folder), migrate=False, DEVICE="cpu",
                                    MODEL_ARCHITECTURE="ride_horizon_v3", HIDDEN_SIZE=8,
                                    EMBEDDING_SIZE=4, ATTENTION_HEADS=2, EPOCHS=1, BATCH_SIZE=2)
            days = {}
            for index in range(5):
                sample = day([[1, 2, 3], [2, 4, 2], [3, 6, 1], [4, 8, 2]], index)
                sample["event_schedule"] = {"known_at": sample["timestamps"][0], "events": [
                    {"category": "fireworks", "start": sample["timestamps"][-1]}]}
                days[f"2026-11-0{index + 1}"] = sample
            save_dataset(settings.DATASET, {"version": 1, "park_id": settings.PARK_ID, "days": days})
            train(settings)
            baseline = settings.CHECKPOINT
            with self.assertRaisesRegex(ValueError, "separate"):
                fit_events(settings, baseline)
            settings.CHECKPOINT = baseline.with_name("scheduled.pt")
            self.assertEqual(fit_events(settings, baseline), 1)
            source = torch.load(baseline, map_location="cpu", weights_only=True)
            fitted = torch.load(settings.CHECKPOINT, map_location="cpu", weights_only=True)
            self.assertEqual(fitted["model_config"]["architecture"], V4)
            for field in ("rides", "train_dates", "test_dates", "validation_dates"):
                self.assertEqual(source[field], fitted[field])
            for key, original in source["model_state"].items():
                changed = fitted["model_state"][key]
                if key in ("input.weight", "horizon_query.0.weight"):
                    tail = 5 if key == "input.weight" else 3
                    self.assertTrue(changed[:, -36-tail:-tail].any())
                    changed = torch.cat((changed[:, :-36-tail], changed[:, -tail:]), dim=1)
                self.assertTrue(torch.equal(original, changed), key)

    def test_weekly_check_keeps_related_days_together(self):
        def errors(old, new, n):
            return {"baseline_shared_absolute": old, "candidate_shared_absolute": new, "shared": n}

        scores = {"2025-12-31": errors(10, 15, 2), "2026-01-01": errors(25, 10, 3),
                  "2026-01-05": errors(10, 5, 1), "2026-01-12": errors(15, 15, 4)}
        result = weekly_check(scores, draws=1000)
        self.assertEqual((result["weeks"], result["weeks_won"], result["weeks_lost"]), (3, 2, 0))
        self.assertEqual(result["mae_delta"], -1.5)
        self.assertEqual(result["p_one_sided"], .25)
        self.assertEqual(result["upper_99"], 0)
        with self.assertRaisesRegex(ValueError, "No matched"):
            weekly_check({"2026-01-01": errors(0, 0, 0)})

    def test_holm_adjusts_the_entire_family_and_preserves_order(self):
        checks = {key: {"p_one_sided": p} for key, p in enumerate([.02, .019, .9, .001])}
        holm_adjust(checks)
        for key, expected in enumerate([.057, .057, .9, .004]):
            self.assertAlmostEqual(checks[key]["p_holm"], expected)

    def test_coverage_loss_cannot_hide_shared_error(self):
        y = torch.tensor([1, 2, 3, DOWN, OVERFLOW, UNKNOWN])
        base = torch.tensor([1, 8, 2, DOWN, 1, 1])
        other = torch.tensor([1, DOWN, 1, DOWN, 1, 1])
        report = summarize([score_pairs(base, other, y)])
        self.assertEqual(report["shared_pairs"], 2)
        self.assertEqual(report["baseline"]["shared_mae"], 2.5)
        self.assertEqual(report["candidate"]["shared_mae"], 5.)
        self.assertEqual(report["candidate"]["coverage"], 2 / 3)
        self.assertEqual(report["day_bootstrap_95"], [2.5, 2.5])
