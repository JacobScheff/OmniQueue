"""Serving for the iOS app. Collection and training run independently."""

import gzip
import json
import logging
import os
import tempfile
from collections import OrderedDict
from datetime import date, datetime, time, timedelta, timezone
from functools import lru_cache
from pathlib import Path
from threading import Lock
from time import time as epoch

import httpx
from google.api_core.exceptions import GoogleAPIError

from api.collect import fetch_park_data
from ml.attractions import modeling_day
from ml.data import MISSING, OVERFLOW, TICK_SECONDS, collect_day, expected_ticks, interpolate_forecast_day
from ml.forecast_store import digest, encode
from ml.parks import PARKS, attraction_locations, settings_for
from ml.visualize import observed_ride
from view import Archive


class ForecastUnavailable(ValueError):
    pass


class ForecastBusy(RuntimeError):
    pass


def snapshot_bounds(ticks):
    return (datetime.fromtimestamp(ticks[0], timezone.utc),
            datetime.fromtimestamp(ticks[-1] + TICK_SECONDS, timezone.utc))


def legal_starts(day, ride_ids):
    day = interpolate_forecast_day(modeling_day(day, set(ride_ids)))
    # Seasonal attractions can disappear from the collector's current catalog.
    # align_day already supplies UNKNOWN for those model slots, and inference
    # locks UNKNOWN rides. Require an observed modeled ride, not catalog equality.
    # Gaps that remain after interpolation still block a start.
    if not day["rides"]:
        return []
    ticks = day.get("expected_timestamps", day["timestamps"])
    if not ticks:
        return []
    rows = dict(zip(day["timestamps"], day["tokens"]))
    endpoints = day.get("interpolated_ticks", {})
    starts = []
    latest_required_endpoint = 0
    for tick in ticks:
        if tick - TICK_SECONDS in rows and latest_required_endpoint < tick:
            starts.append(tick)
        tokens = rows.get(tick)
        if tokens is None or MISSING in tokens:
            break
        if str(tick) in endpoints:
            latest_required_endpoint = max(latest_required_endpoint, endpoints[str(tick)][1])
    return starts


def display_day(day, eligible):
    display = interpolate_forecast_day(modeling_day(day, eligible))
    expected = display.get("expected_timestamps", display["timestamps"])
    timeline = list(range(expected[0], expected[-1] + TICK_SECONDS, TICK_SECONDS)) if expected else []
    if len(timeline) > 576:
        raise ValueError("An operating day cannot exceed 48 hours.")
    interpolated = display.get("interpolated_ticks", {})
    snapshots = []
    for tick, row in zip(display["timestamps"], display["tokens"]):
        snapshots.append({"timestamp": tick, "source": "interpolated" if str(tick) in interpolated else "observed",
                          "rides": [observed_ride(ride, token) for ride, token in zip(display["rides"], row)]})
    return {
        "timeline": timeline, "scheduled": expected,
        "snapshots": snapshots, "latest_observation": max(
            (frame["timestamp"] for frame in snapshots if frame["source"] == "observed"), default=None),
    }


class ForecastService:
    def __init__(self, store):
        self.store = store
        self.client = httpx.Client(timeout=6, headers={"User-Agent": "OmniQueue/1.0"})
        self.archives = {park.slug: Archive(store.db, park.id) for park in PARKS.values()}
        self.day_locks = {slug: Lock() for slug in PARKS}
        self.location_locks = {slug: Lock() for slug in PARKS}
        self.day_cache = {}
        self.location_cache = {}
        self.inference = Lock()
        self.forecasts = OrderedDict()
        self.issued_days = {}
        self.pending_issues = {}
        self.workspace = tempfile.TemporaryDirectory(prefix="omniqueue-forecast-")

    @lru_cache(maxsize=40)
    def schedule(self, park, month, window):
        return fetch_park_data(self.client, f"schedule/{month}", "schedule", park)

    def ticks(self, park, key):
        return expected_ticks(key, self.schedule(park, key.strftime("%Y/%m"), int(epoch()) // 3600), park.tz)

    def today(self, park, now):
        today = now.astimezone(park.tz).date()
        if now.astimezone(park.tz).hour < 6:
            previous = today - timedelta(days=1)
            ticks, close = self.ticks(park, previous)
            if ticks and ticks[0] <= now.timestamp() < close:
                return previous
        return today

    def locations(self, park):
        with self.location_locks[park.slug]:
            return self._cached_locations(park)

    def _cached_locations(self, park):
        now = epoch()
        expires, locations = self.location_cache.get(park, (0, {}))
        if now < expires:
            return locations
        try:
            data = fetch_park_data(self.client, "children", "children", park)
            locations = attraction_locations(park, data)
            self.location_cache[park] = (now + 21600, locations)
        except (httpx.HTTPError, KeyError, ValueError):
            logging.warning("Attraction coordinates unavailable for %s", park.slug)
            # Keep the last good coordinates and retry in a minute.
            self.location_cache[park] = (now + 60, locations)
        return locations

    @lru_cache(maxsize=40)
    def model(self, slug, window):
        return self.store.active_model(slug)

    def recorded_day(self, park, key, *, recheck=False):
        ticks, close = self.ticks(park, key)
        if not ticks:
            return {"rides": [], "tokens": [], "timestamps": [], "expected_timestamps": [],
                    "closing_at": 0, "source": "firestore", "timezone": park.timezone}
        opening, stop = snapshot_bounds(ticks)
        with self.day_locks[park.slug]:
            cache = self.day_cache.get(park.slug)
            if not recheck and cache and cache[0] == key and cache[1] == ticks and epoch() - cache[2] < 12:
                return cache[4]
            archive = self.archives[park.slug]
            query = archive.interval(opening, stop)
            # The collector creates immutable bucket documents. A count is stable
            # across refreshes and catches snapshots that arrive out of order.
            count = query.count(alias="snapshots").get(timeout=5)[0][0].value
            if (cache and cache[0] == key and cache[1] == ticks and cache[3] == count
                    and epoch() - cache[5] < 300):
                day, read_at = cache[4], cache[5]
            else:
                snapshots = [doc.to_dict() for doc in query.stream(timeout=10)] if count else []
                day = collect_day(ticks, snapshots, archive.catalog)
                day.update(timezone=park.timezone, source="firestore", closing_at=close)
                read_at = epoch()
            self.day_cache[park.slug] = (key, ticks, epoch(), count, day, read_at)
            return day

    def day(self, park, requested, now, *, recheck=False):
        today = self.today(park, now)
        key = requested or today
        if key > today:
            raise ForecastUnavailable("Choose today or an earlier operating day.")
        if key == today:
            return key, today, self.recorded_day(park, key, recheck=recheck)
        record = self.store.public_day(park.slug, key.isoformat())
        payload = record.get("archive_gzip") if record and record.get("source") == "firestore" else None
        day = json.loads(gzip.decompress(payload)) if payload is not None else None
        if day is not None and day.get("source") != "firestore":
            day = None
        if day is None or not record.get("complete"):
            live = self.recorded_day(park, key, recheck=recheck)
            if day is None or len(live["timestamps"]) >= len(day["timestamps"]):
                day = live
        if not day["timestamps"]:
            raise ForecastUnavailable("No recorded waits are available for that date.")
        return key, today, day

    def dates(self, park, before, now, limit):
        today = self.today(park, now)
        upper = min(before, today) if before is not None else today
        seed = self.store.public_dates(park.slug, upper.isoformat(), limit)
        rows = {item["date"]: item for item in seed}
        for key in self.collector_dates(park, upper, limit, int(epoch()) // 300):
            rows.setdefault(key, {"date": key, "complete": None})
        return [rows[key] for key in sorted(rows, reverse=True)[:limit]]

    @lru_cache(maxsize=40)
    def collector_dates(self, park, before, limit, window):
        if before == date.min:
            return []
        archive = self.archives[park.slug]
        key = before - timedelta(days=1)
        ticks, _ = self.ticks(park, key)
        boundary = datetime.combine(before, time(), park.tz).astimezone(timezone.utc)
        if ticks:
            boundary = max(boundary, snapshot_bounds(ticks)[1])
        oldest = archive.first_before(boundary)
        if oldest is None:
            return []
        earliest = self.today(park, oldest)
        dates = []
        while key >= earliest and len(dates) < limit:
            if ticks and archive.has_snapshots(*snapshot_bounds(ticks)):
                dates.append(key.isoformat())
            if key == earliest:
                break
            key -= timedelta(days=1)
            ticks, _ = self.ticks(park, key)
        return dates

    def day_payload(self, park, requested, now):
        key, today, day = self.day(park, requested, now, recheck=True)
        model = self.model(park.slug, int(epoch()) // 15)
        locations = self.locations(park)
        eligible = self.eligible_rides(day, model)
        display = display_day(day, eligible)
        starts = legal_starts(day, model["ride_ids"]) if model else []
        default_start = self.default_start(day, starts, key == today, now)
        return {**display, "date": key.isoformat(), "is_today": key == today,
                "forecast_starts": starts, "default_start": default_start, "model_available": bool(model),
                "model_version": model["version"] if model else None,
                "rides": [{**ride, "coordinate": locations.get(ride["id"])}
                          for ride in day["rides"] if ride["id"] in eligible],
                "state": ("closed" if not display["scheduled"] else "waiting" if not display["snapshots"]
                          else "recorded")}

    @staticmethod
    def eligible_rides(day, model):
        # Keep modeled rides visible during closures; include additional attractions
        # once the collector has seen a numeric standby wait for them.
        ids = set(model["ride_ids"]) if model else set()
        ids.update(ride["id"] for index, ride in enumerate(day["rides"])
                   if any(0 <= row[index] <= OVERFLOW for row in day["tokens"]))
        return {ride["id"] for ride in modeling_day(day, ids)["rides"]}

    @staticmethod
    def default_start(day, starts, is_today, now):
        if not starts:
            return None
        if is_today:
            if now.timestamp() >= day.get("closing_at", float("inf")):
                return None
            actual = [tick for tick in day["timestamps"] if str(tick) not in day.get("interpolated_ticks", {})]
            candidate = actual[-1] + TICK_SECONDS if actual else None
            return candidate if candidate in starts else None
        # Replay near an hour after opening by default, with earlier choices available.
        opening = day.get("expected_timestamps", day["timestamps"])[0]
        return min(starts, key=lambda tick: abs(tick - opening - 3600))

    def checkpoint(self, park, manifest):
        # The inference lock protects these per-park scratch files while PyTorch reads them.
        folder = Path(self.workspace.name) / park.slug
        local = folder / f"{manifest['sha256']}.pt"
        if local.is_file():
            return local
        data = self.store.read_checkpoint(park.slug, manifest)
        if data is None:
            raise ForecastUnavailable("The published model is temporarily unavailable.")
        folder.mkdir(exist_ok=True)
        pending = local.with_suffix(".tmp")
        pending.write_bytes(data)
        pending.replace(local)
        for old in folder.glob("*.pt"):
            if old != local:
                old.unlink()
        return local

    def forecast(self, park, requested, cutoff, now):
        key, today, day = self.day(park, requested, now)
        model = self.model(park.slug, int(epoch()) // 15)
        starts = legal_starts(day, model["ride_ids"]) if model else []
        default = self.default_start(day, starts, key == today, now)
        scheduled = set(day.get("expected_timestamps", day["timestamps"]))
        is_live = key == today and default is not None and cutoff in (None, default)
        if not is_live:
            issued = self.store.issued(park.slug, key)
            if issued is not None and (cutoff == issued["start"] or (cutoff is None and key != today)):
                # Older archives can include predictions during scheduled breaks.
                return {**issued, "snapshots": [frame for frame in issued["snapshots"]
                                                if frame["timestamp"] in scheduled]}
        cutoff = default if cutoff is None else cutoff
        if cutoff is None:
            raise ForecastUnavailable("There is no forecast start available for this operating day.")
        if cutoff not in scheduled:
            raise ForecastUnavailable("Choose a five-minute forecast start during park hours.")
        if not model or cutoff not in starts:
            raise ForecastUnavailable("This start time needs enough recorded waits and a published park model.")
        revision = digest(encode(day))
        cache_key = (park.slug, key, cutoff, model["version"], revision)
        if not self.inference.acquire(blocking=False):
            raise ForecastBusy("Another forecast is running. Try again shortly.")
        try:
            saved = self.forecasts.get(cache_key)
            if saved is not None:
                self.forecasts.move_to_end(cache_key)
                result = json.loads(gzip.decompress(saved))
            else:
                from ml.run import predict
                settings = settings_for(park, migrate=False, PREDICT_DAY=key.isoformat(),
                                        DEVICE=os.environ.get("OMNIQUEUE_FORECAST_DEVICE", "cpu"),
                                        SAMPLES=model["samples"], SEED=model["seed"], TEMPERATURE=model["temperature"],
                                        CHECKPOINT=self.checkpoint(park, model))
                result = predict(settings, print_output=False, day_override=day, start_timestamp=cutoff)
                snapshots = []
                for frame in result["snapshots"]:
                    timestamp = int(datetime.fromisoformat(frame["time"]).timestamp())
                    if timestamp not in scheduled:
                        continue
                    rides = []
                    for ride in frame["rides"]:
                        wait = ride["wait_minutes"] or {}
                        rides.append({"id": ride["id"], "name": ride["name"],
                                      "status": ride.get("status", "OPERATING" if wait else "DOWN"),
                                      "wait": wait.get("p50"), "p10": wait.get("p10"), "p90": wait.get("p90"),
                                      "operating_probability": ride.get("operating_probability")})
                    snapshots.append({"timestamp": timestamp, "rides": rides})
                split = next((label for label in ("train", "validation", "test")
                              if key.isoformat() in model[f"{label}_dates"]), None)
                result = {"snapshots": snapshots, "start": cutoff, "as_of": result["as_of"],
                          "model_name": model["name"], "model_version": model["version"], "split": split,
                          "date": key.isoformat()}
                self.forecasts[cache_key] = gzip.compress(encode(result), compresslevel=3)
                if len(self.forecasts) > 16:
                    self.forecasts.popitem(last=False)
            return self.finish_forecast(park.slug, key, result, is_live)
        finally:
            self.inference.release()

    def finish_forecast(self, park, key, result, live):
        if not live:
            return {**result, "kind": "replay"}
        issued = {**result, "kind": "live", "issued_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
        if self.issued_days.get(park) != key:
            # Retry the first issuance on the next live request, even if the
            # latest prediction has changed. Keep at most one payload per park.
            pending = self.pending_issues.get(park)
            first = json.loads(gzip.decompress(pending[1])) if pending and pending[0] == key else issued
            try:
                self.store.save_issued(park, key, first)
            except GoogleAPIError:
                logging.exception("Could not save the issued forecast for %s on %s", park, key)
                if first is issued:
                    self.pending_issues[park] = (key, gzip.compress(encode(first), compresslevel=3))
            else:
                self.pending_issues.pop(park, None)
                self.issued_days[park] = key
        return issued
