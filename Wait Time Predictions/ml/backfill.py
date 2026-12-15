"""Backfill the local training cache from ThemeParks.wiki change history."""

import argparse
import gzip
import json
import os
import shutil
import sys
import tempfile
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ml import config
from ml.parks import get_park, settings_for, PARKS, correct_schedule
from ml.attractions import is_excluded
from ml.events import V4, archived_shows, load_calendar
from ml.history_api import request_json
from time import monotonic
from ml.data import (
    MISSING, expected_ticks, load_dataset,
    ride_token, save_dataset, validate_day,
)

PARK_ID = "7340550b-c14d-4def-80bb-acdb51d49a66"


def moment(value):
    result = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if result.tzinfo is None:
        raise ValueError("History timestamps must include a timezone")
    return result.timestamp()


def reconstruct(ticks, documents, attraction_ids, park="disneyland"):
    park = get_park(park)
    PARK_ID, PARK_TIMEZONE = park.id, park.tz
    """Sample the latest state at or BEFORE each tick, including opening state.

    Documents are calendar days in park time; an operating day may use two.
    Carrying a value forward is part of the API's change-history semantics,
    not interpolation. Never use a later change to fill an earlier tick.
    """
    rows, names = {}, {}
    schedule = None
    for document in documents:
        if document.get("id") != PARK_ID or document.get("entityType") != "PARK":
            raise ValueError("History response belongs to a different park")
        local_day = date.fromisoformat(document["range"]["from"])
        day_ticks = [tick for tick in ticks
                     if datetime.fromtimestamp(tick, PARK_TIMEZONE).date() == local_day]
        if not day_ticks:
            continue
        entities = document["entities"]
        if day_ticks[0] == ticks[0]:
            schedule = archived_shows(entities, ticks[0])
        if len({entity["id"] for entity in entities}) != len(entities):
            raise ValueError("Duplicate entities in history response")
        for entity in entities:
            ride_id = entity["id"]
            if ride_id not in attraction_ids or entity.get("entityType") != "ATTRACTION":
                continue
            opening = entity.get("opening", {})
            if opening.get("degraded"):
                raise ValueError(f"Incomplete opening state for {entity['name']}; retry later")
            history = sorted(entity["history"], key=lambda row: moment(row["time"]))
            if not opening.get("observedAt") and not history:
                continue  # No evidence this attraction existed in this range.
            names[ride_id] = entity["name"]
            state = opening if opening.get("observedAt") else None
            index = 0
            for tick in day_ticks:
                while index < len(history) and moment(history[index]["time"]) <= tick:
                    state = history[index]
                    index += 1
                token = MISSING
                if state is not None and moment(state["time"]) <= tick:
                    standby = (state.get("queue") or {}).get("STANDBY") or {}
                    token = ride_token({"status": state.get("status"), "wait": standby.get("waitTime")})
                rows.setdefault(tick, {})[ride_id] = token
    ride_ids = sorted(names)
    result = {
        "timestamps": sorted(rows), "expected_timestamps": ticks,
        "rides": [{"id": ride_id, "name": names[ride_id]} for ride_id in ride_ids],
        "tokens": [[rows[tick].get(ride_id, MISSING) for ride_id in ride_ids] for tick in sorted(rows)],
        "source": "themeparks.wiki/history", "sampling": "last_state_at_or_before_tick",
        "attribution": "Powered by ThemeParks.wiki",
    }
    if schedule and schedule["events"]:
        result["event_schedule"] = schedule
    return result


def cache_opening_shows(dataset_path, raw_dir, park):
    """Fill missing calendar dates from local daily archives without modifying waits."""
    park = get_park(park)
    dataset_path = Path(dataset_path)
    dataset = load_dataset(dataset_path)
    if dataset["park_id"] != park.id:
        raise ValueError("Dataset belongs to a different park")
    path = dataset_path.with_name("event-calendar.json")
    days = load_calendar(dataset_path, park.id, V4)
    added = 0
    for key, day in dataset["days"].items():
        if key in days or day.get("event_schedule") or not day["timestamps"]:
            continue
        tick = day["timestamps"][0]
        if datetime.fromtimestamp(tick, park.tz).date().isoformat() != key:
            raise ValueError(f"Unexpected opening date for {key}")
        raw = Path(raw_dir) / f"{key}.json.gz"
        if not raw.is_file():
            continue
        with gzip.open(raw, "rt", encoding="utf-8") as source:
            document = json.load(source)
        if (document.get("id") != park.id or document.get("entityType") != "PARK"
                or document.get("range", {}).get("from") != key or document.get("next")):
            raise ValueError(f"Expected complete {park.name} history for {key}")
        schedule = archived_shows(document["entities"], tick)
        if schedule["events"]:
            days[key] = schedule
            added += 1
    if added:
        archive = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {
            "version": 1, "park_id": park.id, "timezone": park.timezone,
            "policy": "frozen_before_first_observation", "source": "ThemeParks.wiki timestamped show history",
        }
        archive["days"] = days
        handle, temporary = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
        try:
            with os.fdopen(handle, "w", encoding="utf-8") as target:
                json.dump(archive, target, separators=(",", ":"))
            os.replace(temporary, path)
        finally:
            Path(temporary).unlink(missing_ok=True)
    print(f"{park.name}: added {added} opening show schedules from local history", flush=True)
    return added


def reencode_cached_history(dataset_path, raw_dir, park="disneyland"):
    park = get_park(park)
    PARK_TIMEZONE = park.tz
    """Rebuild imported tokens from raw minutes, without network access."""
    dataset_path, raw_dir = Path(dataset_path), Path(raw_dir)
    dataset = load_dataset(dataset_path)
    changed, skipped = 0, 0
    for group in ("days", "incomplete_days"):
        for day in dataset.get(group, {}).values():
            if day.get("source") != "themeparks.wiki/history":
                continue
            calendar_days = sorted({datetime.fromtimestamp(tick, PARK_TIMEZONE).date()
                                    for tick in day["timestamps"]})
            paths = [raw_dir / f"{value}.json.gz" for value in calendar_days]
            if not all(path.exists() for path in paths):
                skipped += 1
                continue
            documents = []
            for path in paths:
                with gzip.open(path, "rt", encoding="utf-8") as source:
                    documents.append(json.load(source))
            rebuilt = reconstruct(day["timestamps"], documents, {ride["id"] for ride in day["rides"]}, park)
            if (rebuilt["timestamps"] != day["timestamps"]
                    or rebuilt["rides"] != day["rides"]):
                raise ValueError("Raw history does not match the cached attraction catalog/timestamps")
            if rebuilt["tokens"] != day["tokens"]:
                day["tokens"] = rebuilt["tokens"]
                changed += 1
    if changed:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        backup = dataset_path.with_name(f"{dataset_path.name}.before-reencode-{stamp}.bak")
        shutil.copy2(dataset_path, backup)
        save_dataset(dataset_path, dataset)
    print(f"Reencoded {changed} imported days from raw history; {skipped} missing raw files. "
          "Refresh Firestore days with ml/data.py --refresh to reencode collected observations.", flush=True)


def backfill(key, dataset_path, raw_dir, since=None, until=None, *, park="disneyland", refresh=False):
    park = get_park(park)
    PARK_ID, PARK_TIMEZONE = park.id, park.tz
    PARK_PATH = f"/entity/{park.id}"
    dataset_path, raw_dir = Path(dataset_path), Path(raw_dir)
    existed = dataset_path.exists()
    dataset = load_dataset(dataset_path) if existed else {
        "version": 1, "park_id": PARK_ID, "days": {}, "incomplete_days": {},
        "discarded": {}, "catalogs": {}, "schedules": {},
    }
    if dataset["park_id"] != PARK_ID:
        raise ValueError("Dataset belongs to a different park")
    plan = request_json("/me", key)
    coverage = request_json(PARK_PATH + "/history/coverage", key)
    if coverage.get("id") != park.id:
        raise ValueError("Coverage response belongs to a different park")
    summary = coverage["summary"]
    if not summary.get("archiveFrom") or not summary.get("recordedTo"):
        print(f"{park.name}: no archived history yet", flush=True)
        return None
    # Respect the server's dates rather than guessing the plan boundary.
    earliest = max(filter(None, [plan.get("historyEarliestDate"), summary["archiveFrom"]]))
    first = date.fromisoformat(since or earliest)
    if first.isoformat() < earliest:
        raise ValueError(f"Your key can retrieve history starting {earliest}")
    recorded_to = date.fromisoformat(summary["recordedTo"])
    today = datetime.now(PARK_TIMEZONE).date()
    final = min(recorded_to, today - timedelta(days=1))
    if dataset.get("firestore_start_date"):
        # Once collection has taken over, even a forced history refresh must
        # not replace those operating days with later API archive releases.
        # The recent, retrievable tail can fill pre-handoff gaps, but remains
        # provisional (excluded from training) until the archive finalizes it.
        final = min(date.fromisoformat(summary.get("retrievableThrough") or summary["recordedTo"]), today,
                    date.fromisoformat(dataset["firestore_start_date"]) - timedelta(days=1))
    last = min(date.fromisoformat(until), final) if until else final
    if first > last:
        print("No finalized history is available in this date range", flush=True)
        return final
    print(f"Plan: {plan['tier']}. Backfill: {first} through {last}.", flush=True)
    dataset.setdefault("incomplete_days", {})
    raw_dir.mkdir(parents=True, exist_ok=True)
    # Snapshot the original cache before the first write of each run.
    backed_up = False
    attraction_ids = {row["id"] for row in coverage["entities"]
                      if row["entityType"] == "ATTRACTION" and row.get("stillListed")
                      and "queue.STANDBY" in row.get("fields", []) and not is_excluded(row)}
    eligibility_changed = dataset.get("eligible_ride_ids") != sorted(attraction_ids)
    dataset["eligible_ride_ids"] = sorted(attraction_ids)
    refreshed_months = set()
    provisional_days = {key for key, row in dataset["incomplete_days"].items()
                        if row.get("source") == "themeparks.wiki/history" and row.get("history_finalized") is False}

    def backup_once():
        nonlocal backed_up
        if existed and not backed_up:
            stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
            backup = dataset_path.with_name(f"{dataset_path.name}.before-backfill-{stamp}.bak")
            shutil.copy2(dataset_path, backup)
            print(f"Original cache backed up to {backup}", flush=True)
            backed_up = True

    def history(day):
        path = raw_dir / f"{day}.json.gz"
        if path.exists() and (not refresh or day in fetched_history) and (
                str(day) not in provisional_days or day in fetched_history):
            with gzip.open(path, "rt", encoding="utf-8") as source:
                return json.load(source)
        payload = request_json(PARK_PATH + f"/history?date={day}", key)
        if payload.get("id") != park.id or payload.get("range", {}).get("from") != str(day):
            raise ValueError("History response does not match the requested park/date")
        if payload.get("next"):
            raise ValueError("Unexpected paginated park history; incomplete response was not cached")
        fetched_history.add(day)
        # Leave an interrupted download uncached.
        temporary = path.with_suffix(".tmp")
        with gzip.open(temporary, "wt", encoding="utf-8") as target:
            json.dump(payload, target, separators=(",", ":"))
        os.replace(temporary, path)
        return payload

    imported = 0
    fetched_history = set()
    started = monotonic()
    total = (last - first).days + 1
    for offset in range((last - first).days + 1):
        day = first + timedelta(days=offset)
        name = day.isoformat()
        elapsed = monotonic() - started
        eta = elapsed / offset * (total - offset) if offset else 0
        filled = 20 * offset // total
        print(f"[{'#' * filled}{'-' * (20 - filled)}] {offset}/{total} days | {park.name} {name} | ETA {int(eta)}s", flush=True)
        # Completed API imports remain cached; refresh explicitly rebuilds them.
        if not refresh and name in dataset["days"] and dataset["days"][name].get("source") == "themeparks.wiki/history":
            print(f"{name}: kept existing observations", flush=True)
            continue
        month = day.strftime("%Y/%m")
        if month not in refreshed_months:
            schedule = request_json(PARK_PATH + f"/schedule/{month}", key)
            if schedule.get("id") != PARK_ID:
                raise ValueError("Schedule response belongs to a different park")
            dataset["schedules"][month] = correct_schedule(PARK_ID, schedule["schedule"])
            refreshed_months.add(month)
        ticks, closing = expected_ticks(day, dataset["schedules"][month], PARK_TIMEZONE)
        if not ticks:
            print(f"{name}: skipped; no published operating schedule", flush=True)
            continue
        calendar_days = sorted({datetime.fromtimestamp(tick, PARK_TIMEZONE).date() for tick in ticks})
        if calendar_days[-1] > final:
            print(f"{name}: skipped; overnight history is not finalized yet", flush=True)
            continue
        # A closed park's current-day history can be retrieved before archive
        # finalization. Never turn its still-unobserved future into actuals.
        as_of = datetime.now(timezone.utc).timestamp()
        sampled_ticks = [tick for tick in ticks if tick <= as_of]
        result = reconstruct(sampled_ticks, [history(value) for value in calendar_days], attraction_ids, park)
        result["expected_timestamps"] = ticks
        result["timezone"] = park.timezone
        result["history_finalized"] = day <= recorded_to
        result.update(checked_at=datetime.now(timezone.utc).timestamp(), closing_at=closing)
        reason = None
        try:
            if not result["rides"]:
                raise ValueError("No attractions have recorded history")
            validate_day(result)
            if not result["history_finalized"]:
                reason = "History is provisional; waiting for archive finalization"
        except ValueError as error:
            reason = str(error)
        previous = dataset["days"].get(name) or dataset["incomplete_days"].get(name)
        if reason and previous and (name in dataset["days"] or len(previous["timestamps"]) > len(result["timestamps"])):
            print(f"{name}: kept better cached observations; API history incomplete: {reason}", flush=True)
            continue
        dataset["days"].pop(name, None)
        dataset["incomplete_days"].pop(name, None)
        dataset.get("discarded", {}).pop(name, None)
        if reason:
            result["reason"] = reason
            dataset["incomplete_days"][name] = result
        else:
            dataset["days"][name] = result
            imported += 1
        backup_once()
        save_dataset(dataset_path, dataset)
        print(f"{name}: {len(result['timestamps'])} ticks, {len(result['rides'])} attractions; "
              + (reason or "ready for training"), flush=True)
    if eligibility_changed:
        backup_once()
        save_dataset(dataset_path, dataset)
    print(f"[{'#' * 20}] {total}/{total} days complete", flush=True)
    print(f"Added {imported} training days. Cache now has {len(dataset['days'])} complete days "
          f"and {len(dataset['incomplete_days'])} incomplete days.", flush=True)
    return final


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--park", choices=PARKS, default=config.PARK)
    parser.add_argument("--refresh", action="store_true")
    parser.add_argument("--since", help="First local operating date, YYYY-MM-DD")
    parser.add_argument("--until", help="Last local operating date, YYYY-MM-DD")
    parser.add_argument("--key-file", type=Path, default=config.ROOT / "credentials/themeparks-api-key.txt")
    parser.add_argument("--dataset", type=Path)
    parser.add_argument("--raw-dir", type=Path)
    parser.add_argument("--reencode-cache", action="store_true",
                        help="Rebuild imported tokens from local raw history; no API key or network needed")
    parser.add_argument("--cache-shows", action="store_true",
                        help="Add missing opening schedules from cached park history without downloading data")
    args = parser.parse_args()
    settings = settings_for(args.park)
    args.dataset = args.dataset or settings.DATASET
    args.raw_dir = args.raw_dir or settings.RAW_DIR
    try:
        if args.cache_shows:
            cache_opening_shows(args.dataset, args.raw_dir, args.park)
            return
        if args.reencode_cache:
            reencode_cached_history(args.dataset, args.raw_dir, args.park)
            return
        key = os.environ.get("THEMEPARKS_API_KEY") or args.key_file.read_text(encoding="utf-8-sig").strip()
        if not key:
            raise ValueError("The ThemeParks.wiki key file is empty")
        backfill(key, args.dataset, args.raw_dir, args.since, args.until, park=args.park, refresh=args.refresh)
    except (OSError, ValueError, RuntimeError) as error:
        raise SystemExit(str(error)) from None


if __name__ == "__main__":
    main()
