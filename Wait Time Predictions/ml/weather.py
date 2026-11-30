"""Point-in-time weather features shared by training, evaluation, and serving."""

import gzip
import hashlib
import json
import math
import os
import tempfile
from bisect import bisect_right
from pathlib import Path


WEATHER_MODES = ("off", "observed", "observed-and-forecast")
WEATHER_ARCHITECTURE = "ride_weather_v4"
WEATHER_SCHEMA = 1
PILOT_STATIONS = {
    "disneyland": ("KSNA", "USW00093184"),
    "epcot": ("KMCO", "USW00012815"),
}
VARIABLES = ("temperature_2m", "precipitation", "wind_gusts_10m")
WEATHER_SIZE = 2 * len(VARIABLES)
MISSING_WEATHER = (0.,) * WEATHER_SIZE
HOUR = 3600
OBSERVATION_MAX_AGE = 2 * HOUR


def weather_directory(settings):
    return Path(getattr(settings, "WEATHER_DIR", None) or settings.DATASET.parent / "weather")


def weather_path(settings, date):
    return weather_directory(settings) / f"{date}.json.gz"


def encoder_width(mode):
    return 6 + (WEATHER_SIZE if mode != "off" else 0)


def horizon_width(mode):
    return 6 + (WEATHER_SIZE if mode == "observed-and-forecast" else 0)


def weather_vector(values):
    present = tuple(value is not None and math.isfinite(value) for value in values)
    scaled = tuple((value - offset) / scale if valid else 0.
                   for value, valid, offset, scale in zip(values, present, (20., 0., 0.), (20., 10., 15.)))
    return (*scaled, *(float(valid) for valid in present))


class DayWeather:
    """A park weather snapshot. All record timestamps are Unix seconds in UTC."""

    def __init__(self, payload=None):
        self.payload = payload
        if payload is not None and payload.get("schema") != WEATHER_SCHEMA:
            raise ValueError("Unsupported weather cache schema. Rebuild the weather cache.")
        self.observations = tuple(sorted((payload or {}).get("observations", []),
                                         key=lambda row: (max(row[0], row[1]), row[0])))
        self.runs = tuple(sorted((payload or {}).get("runs", []),
                                 key=lambda run: (run["available_at"], run["initialized_at"])))
        self.run_times = tuple(run["available_at"] for run in self.runs)
        self.hours = tuple(dict(zip(run["times"], run["values"])) for run in self.runs)
        self.revision = (hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":"),
                                                   allow_nan=False).encode()).hexdigest() if payload else "missing")

    def observed(self, ticks):
        latest = [(-1, None)] * len(VARIABLES)
        cursor = 0
        rows = []
        for tick in ticks:
            while cursor < len(self.observations) and max(self.observations[cursor][:2]) <= tick:
                valid, _, values = self.observations[cursor]
                for column, value in enumerate(values):
                    if value is not None and latest[column][0] <= valid:
                        latest[column] = (valid, value)
                cursor += 1
            rows.append(weather_vector(tuple(value if tick - valid <= OBSERVATION_MAX_AGE else None
                                             for valid, value in latest)))
        return rows

    def future(self, origin, ticks):
        index = bisect_right(self.run_times, origin) - 1
        if index < 0:
            return [MISSING_WEATHER] * len(ticks)
        hours = self.hours[index]
        result = []
        for tick in ticks:
            lower = tick // HOUR * HOUR
            # Temperature is instantaneous. Rain sums and peak gusts describe
            # the hour ending at the provider timestamp.
            end = (tick + HOUR - 1) // HOUR * HOUR
            temp = hours.get(lower, (None,) * 3)[0]
            _, rain, gust = hours.get(end, (None,) * 3)
            result.append(weather_vector((temp, rain, gust)))
        return result


def load_weather(settings, date):
    path = weather_path(settings, date)
    if not path.exists():
        return DayWeather()
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        return DayWeather(json.load(handle))


def save_weather(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(gzip.compress(json.dumps(payload, separators=(",", ":"), allow_nan=False).encode(),
                                       mtime=0))
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def observed_features(calendar, weather, ticks):
    return [(*row, *values) for row, values in zip(calendar, weather.observed(ticks), strict=True)]


def future_features(calendar, weather, origin, ticks):
    return [(*row, *values) for row, values in zip(calendar, weather.future(origin, ticks), strict=True)]
