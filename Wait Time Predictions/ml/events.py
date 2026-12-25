"""Opening show schedules for v4. Also imported by the lightweight collector."""

import json
from bisect import bisect_right
from datetime import datetime
from pathlib import Path

V4 = "ride_horizon_v4"
SPIKE = "ride_spike_v5"
# Order and scaling are part of the v4 checkpoint format.
# Slot four was originally dedicated to Fantasmic! at Disneyland. Each
# park trains independently, so other parks can use it for their main shows.
GROUPS = ("parade", "cavalcade", "fireworks", "headline", "projection", "other")
SCALES = (2, 2, 2, 2, 10, 50)
WINDOWS = ((-90, -30), (-30, 0), (0, 20), (20, 45), (45, 90))
EVENT_WIDTH = len(GROUPS) * (1 + len(WINDOWS))


def show_group(name):
    """Classify a show using the name from the park's live feed."""
    title = name.casefold()
    if "cavalcade" in title:
        return "cavalcade"
    if any(term in title for term in ("firework", "fire of the rising moons", "happily ever after",
                                      "luminous the symphony", "jingle bell, jingle bam")):
        return "fireworks"
    if any(term in title for term in ("projection", "tapestry of happiness", "shadows of memory",
                                      "tree of life awakenings", "wonderful world of animation",
                                      "disney movie magic", "celestial goodnight", "light show")):
        return "projection"
    if any(term in title for term in ("parade", "paint the night", "disney starlight")):
        return "parade"
    if any(term in title for term in ("fantasmic", "world of color", "festival of the lion king",
                                      "finding nemo: the big blue", "feathered friends in flight",
                                      "concert series", "waterworld", "the bourne stuntacular",
                                      "cinesational", "the untrainable dragon", "le cirque arcanus",
                                      "orca encounter", "dolphin adventures", "christmas on ice")):
        return "headline"
    return "other"


def opening_shows(live, opening_tick):
    """Keep only scheduled starts observable in the opening wait bucket."""
    slots = set()
    for row in live:
        if row.get("entityType") != "SHOW" or not isinstance(row.get("name"), str):
            continue
        times = row.get("showtimes")
        if not isinstance(times, list):
            continue
        for slot in times:
            if not isinstance(slot, dict):
                continue
            try:
                moment = datetime.fromisoformat(slot["startTime"])
                if moment.tzinfo is None:
                    continue
                start = int(moment.timestamp())
            except (KeyError, TypeError, ValueError, OverflowError, OSError):
                continue
            if opening_tick <= start < opening_tick + 86400:
                slots.add((show_group(row["name"]), start))
    return {"known_at": opening_tick, "events": [
        {"category": group, "start": start} for group, start in sorted(slots)
    ]}


def archived_shows(entities, opening_tick):
    """Replay each show's latest published listing up to the first wait tick."""
    live = []
    for row in entities:
        if row.get("entityType") != "SHOW":
            continue
        initial = row.get("opening") or {}
        seen = (initial.get("observedAtByKind") or {}).get("showtimes") or initial.get("observedAt")
        changes = [(change.get("time"), change) for change in row.get("history", [])
                   if "showtimes" in change or "showtimes" in (change.get("changed") or [])]
        if seen and not initial.get("degraded"):
            changes.append((seen, initial))
        latest, times = None, None
        for stamp, state in changes:
            try:
                posted = datetime.fromisoformat(stamp)
                if posted.tzinfo is None:
                    continue
                at = posted.timestamp()
            except (ValueError, TypeError, OverflowError, OSError):
                continue
            if at <= opening_tick and (latest is None or at > latest):
                latest, times = at, state.get("showtimes")
        if times:
            live.append({"entityType": "SHOW", "name": row.get("name"), "showtimes": times})
    return opening_shows(live, opening_tick)


def load_calendar(dataset_path, park_id, architecture):
    """Local archives are optional. Live snapshots carry their own schedules."""
    if architecture not in (V4, SPIKE) or not dataset_path:
        return {}
    path = Path(dataset_path).with_name("event-calendar.json")
    if not path.is_file():
        return {}
    archive = json.loads(path.read_text(encoding="utf-8"))
    if (not isinstance(archive, dict) or archive.get("version") != 1 or archive.get("park_id") != park_id
            or archive.get("policy") != "frozen_before_first_observation"
            or not isinstance(archive.get("days"), dict)):
        raise ValueError("Expected an opening-time event calendar for the selected park")
    return archive["days"]


def with_schedule(day, archived):
    if not archived or day.get("event_schedule"):
        return day
    return {**day, "event_schedule": archived}


def event_slots(day, architecture):
    """None selects the legacy six features. Missing v4 schedules give zeros."""
    if architecture not in (V4, SPIKE):
        return None
    schedule = day.get("event_schedule")
    if (not isinstance(schedule, dict) or not day["timestamps"] or not schedule.get("archive_available", True)
            or not isinstance(schedule.get("events"), list)):
        return ()
    opening = day["timestamps"][0]
    known = schedule.get("known_at")
    if not isinstance(known, int) or known > opening:
        return ()
    starts = {key: set() for key in GROUPS}
    for event in schedule["events"]:
        if not isinstance(event, dict):
            continue
        start = event.get("start")
        posted = event.get("known_at", known)
        if not isinstance(start, int) or not isinstance(posted, int) or posted > known:
            continue
        group = event.get("category")
        if group in ("parade", "night_show"):
            name = str(event.get("name", "")).casefold()
            if group == "parade":
                group = "cavalcade" if "cavalcade" in name else "parade"
            else:
                group = "headline" if "fantasmic" in name else "projection"
        if group == "fantasmic":
            group = "headline"
        if group == "other_show":
            group = "other"
        if isinstance(group, str) and group in starts:
            starts[group].add(start)
    if not any(starts.values()):
        return ()
    return tuple(sorted(starts[key]) for key in GROUPS)


def event_features(tick, slots):
    """Count starts by the target time minus the scheduled start, in minutes."""
    if not slots:
        return [0.] * EVENT_WIDTH
    values = []
    for group, starts, scale in zip(GROUPS, slots, SCALES):
        values.append(min(len(starts) / scale, 2.))
        for lower, upper in WINDOWS:
            count = bisect_right(starts, tick - lower * 60) - bisect_right(starts, tick - upper * 60)
            values.append(min(count / (4 if group == "other" else 1), 2.))
    return values
