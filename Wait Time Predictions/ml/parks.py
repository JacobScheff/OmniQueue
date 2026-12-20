"""Supported theme parks and their isolated local workspaces."""

from dataclasses import asdict, dataclass
from datetime import datetime, time, timedelta
from pathlib import Path
import shutil
from types import SimpleNamespace
from zoneinfo import ZoneInfo


@dataclass(frozen=True)
class Park:
    slug: str
    id: str
    name: str
    timezone: str
    latitude: float
    longitude: float
    zoom: int = 16

    @property
    def tz(self):
        return ZoneInfo(self.timezone)

    def metadata(self):
        return asdict(self)


PARKS = {
    park.slug: park for park in (
        Park("disneyland", "7340550b-c14d-4def-80bb-acdb51d49a66", "Disneyland Park", "America/Los_Angeles", 33.8130, -117.9191, 17),
        Park("california-adventure", "832fcd51-ea19-4e77-85c7-75d5843b127c", "Disney California Adventure", "America/Los_Angeles", 33.8067, -117.9212, 17),
        Park("magic-kingdom", "75ea578a-adc8-4116-a54d-dccb60765ef9", "Magic Kingdom", "America/New_York", 28.4187, -81.5812),
        Park("animal-kingdom", "1c84a229-8862-4648-9c71-378ddd2c7693", "Disney's Animal Kingdom", "America/New_York", 28.3580, -81.5906),
        Park("hollywood-studios", "288747d1-8b4f-4a64-867e-ea7c9b27bad8", "Disney's Hollywood Studios", "America/New_York", 28.3575, -81.5583),
        Park("epcot", "47f90d2c-e191-4239-a466-5892ef59a88b", "EPCOT", "America/New_York", 28.3730, -81.5494),
        Park("universal-studios-hollywood", "bc4005c5-8c7e-41d7-b349-cdddf1796427", "Universal Studios Hollywood", "America/Los_Angeles", 34.138143, -118.353295),
        Park("universal-studios-florida", "eb3f4560-2383-4a36-9152-6b3e5ed6bc57", "Universal Studios Florida", "America/New_York", 28.477986, -81.468386),
        Park("islands-of-adventure", "267615cc-8943-4c2a-ae2c-5da728ca591f", "Universal Islands of Adventure", "America/New_York", 28.472250, -81.467594),
        Park("epic-universe", "12dbb85b-265f-44e6-bccf-f1faa17211fc", "Universal Epic Universe", "America/New_York", 28.441445, -81.448674),
        Park("knotts-berry-farm", "0a6123bb-1e8c-4b18-a2d3-2696cf2451f5", "Knott's Berry Farm", "America/Los_Angeles", 33.845208, -118.000045, 17),
        Park("seaworld-san-diego", "75122979-ddea-414d-b633-6b09042a227c", "SeaWorld San Diego", "America/Los_Angeles", 32.76438, -117.22631),
        Park("seaworld-orlando", "27d64dee-d85e-48dc-ad6d-8077445cd946", "SeaWorld Orlando", "America/New_York", 28.410980, -81.460984),
        Park("six-flags-magic-mountain", "c6073ab0-83aa-4e25-8d60-12c8f25684bc", "Six Flags Magic Mountain", "America/Los_Angeles", 34.424234, -118.597645),
        Park("six-flags-discovery-kingdom", "3237a0c2-8e35-4a1c-9356-a319d5988e7c", "Six Flags Discovery Kingdom", "America/Los_Angeles", 38.138360, -122.234359),
        Park("busch-gardens-tampa-bay", "fc40c99a-be0a-42f4-a483-1e939db275c2", "Busch Gardens Tampa Bay", "America/New_York", 28.0374, -82.42144),
        Park("cedar-point", "c8299e1a-0098-4677-8ead-dd0da204f8dc", "Cedar Point", "America/New_York", 41.482613, -82.684238),
        Park("dollywood", "7502308a-de08-41a3-b997-961f8275ab3c", "Dollywood", "America/New_York", 35.794496, -83.530368),
        Park("hersheypark", "0f044655-cd94-4bb8-a8e3-c789f4eca787", "Hersheypark", "America/New_York", 40.287791, -76.659119),
    )
}


# Verified against the historical February 2026 calendar for SeaWorld San Diego.
_SEAWORLD_SAN_DIEGO_CLOSING_CORRECTIONS = {
    ("2026-02-13", "2026-02-14T19:00:00-08:00"): "2026-02-13T19:00:00-08:00",
    ("2026-02-14", "2026-02-16T20:00:00-08:00"): "2026-02-14T20:00:00-08:00",
    ("2026-02-15", "2026-02-17T20:00:00-08:00"): "2026-02-15T20:00:00-08:00",
}


def correct_schedule(park_id, schedule):
    if park_id != PARKS["seaworld-san-diego"].id:
        return schedule
    corrected = []
    for session in schedule:
        if session.get("type") == "OPERATING":
            key = (session.get("date"), session.get("closingTime"))
            if closing := _SEAWORLD_SAN_DIEGO_CLOSING_CORRECTIONS.get(key):
                session = {**session, "closingTime": closing}
        corrected.append(session)
    return corrected


OPERATING_HOURS = {"OPERATING", "EXTRA_HOURS", "TICKETED_EVENT", "PRIVATE_EVENT"}


def operating_sessions(schedule, opening_dates, park_timezone):
    """Use the same local opening dates and exclusive closes for collection and export."""
    for session in schedule:
        kind = session["type"]
        if kind not in OPERATING_HOURS:
            continue
        opens = datetime.fromisoformat(session["openingTime"])
        if opens.tzinfo is None:
            raise ValueError("Invalid scheduled operating hours")
        local_open = opens.astimezone(park_timezone)
        day = local_open.date()
        if day not in opening_dates:
            continue
        closes = datetime.fromisoformat(session["closingTime"])
        if closes.tzinfo is None:
            raise ValueError("Invalid scheduled operating hours")
        if closes < opens:
            local_close = closes.astimezone(park_timezone)
            close_time = local_close.time()
            if (kind == "OPERATING" and local_close.date() == day - timedelta(days=1)
                    and close_time > local_open.time()):
                # Some daytime closes are stamped with the previous date.
                closes = datetime.combine(day, close_time, park_timezone)
            elif local_close.date() == day:
                if kind == "TICKETED_EVENT" and close_time in (time(0), time(1)):
                    closes = datetime.combine(day + timedelta(days=1), close_time, park_timezone)
                elif kind == "OPERATING" and close_time in (time(0), time(1), time(2)):
                    # Ambiguous regular hours only establish coverage through midnight.
                    closes = datetime.combine(day + timedelta(days=1), time.min, park_timezone)
        if closes <= opens:
            raise ValueError("Invalid scheduled operating hours")
        yield opens, closes


def attraction_locations(park, children):
    """Ignore malformed or out-of-park entries without losing valid map pins."""
    if not isinstance(children, list):
        raise ValueError("Invalid location catalog")
    locations = {}
    for row in children:
        if not isinstance(row, dict) or row.get("entityType") != "ATTRACTION":
            continue
        ride_id, point = row.get("id"), row.get("location")
        if not isinstance(ride_id, str) or not ride_id or not isinstance(point, dict):
            continue
        lat, lon = point.get("latitude"), point.get("longitude")
        if (type(lat) in (float, int) and type(lon) in (float, int)
                and park.latitude - .06 < lat < park.latitude + .06
                and park.longitude - .06 < lon < park.longitude + .06):
            locations[ride_id] = {"latitude": lat, "longitude": lon}
    if not locations:
        raise ValueError("The attraction catalog contains no park coordinates")
    return locations


def get_park(value="disneyland"):
    if isinstance(value, Park):
        return value
    for park in PARKS.values():
        if value in (park.slug, park.id):
            return park
    raise ValueError(f"Unknown park {value!r}. Choose: {', '.join(PARKS)}")


def settings_for(park="disneyland", *, root=None, migrate=True, **overrides):
    from ml import config

    park = get_park(park)
    root = Path(root or config.ROOT)
    data = root / "data" / park.slug
    models = root / "checkpoints" / park.slug
    settings = {name: getattr(config, name) for name in dir(config) if name.isupper()}
    settings.update(PARK=park.slug, PARK_ID=park.id, PARK_TIMEZONE=park.tz,
                    DATASET=data / "waits.json.gz", RAW_DIR=data / "themeparks-history",
                    LOCATIONS=data / "attraction_locations.json", CHECKPOINT=models / "waits.pt")
    if migrate and park.slug == "disneyland":
        # Copy once, preserving legacy files for existing consumers and recovery.
        for old, new in ((root / "data/waits.json.gz", settings["DATASET"]),
                         (root / "data/attraction_locations.json", settings["LOCATIONS"]),
                         (root / "checkpoints/waits.pt", settings["CHECKPOINT"])):
            if new == settings["CHECKPOINT"] and (models / ".legacy-imported").exists():
                continue
            if old.exists() and not new.exists():
                new.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(old, new)
            if new == settings["CHECKPOINT"] and old.exists():
                models.mkdir(parents=True, exist_ok=True)
                (models / ".legacy-imported").touch()
        old_raw = root / "data/themeparks-history"
        if old_raw.exists():
            shutil.copytree(old_raw, settings["RAW_DIR"], dirs_exist_ok=True,
                            copy_function=lambda src, dst: shutil.copy2(src, dst) if not Path(dst).exists() else dst)
    settings.update(overrides)
    return SimpleNamespace(**settings)
