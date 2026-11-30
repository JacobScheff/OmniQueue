"""Download NOAA observations and archived Open-Meteo forecast runs for the pilot."""

import argparse
import csv
import logging
import math
import os
import re
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from functools import lru_cache
from pathlib import Path
from threading import Condition
from time import monotonic, sleep, time

import httpx

from ml.weather import (
    HOUR, OBSERVATION_MAX_AGE, PILOT_STATIONS, VARIABLES, WEATHER_SCHEMA,
    DayWeather, load_weather, save_weather, weather_path,
)


RUN_INTERVAL = 6 * HOUR
RUN_DELAY = 7 * HOUR
OBSERVATION_DELAY = 30 * 60
RUN_HOURS = 36
MODEL = "ecmwf_ifs"
OPEN_METEO_RUN_URL = "https://single-runs-api.open-meteo.com/v1/forecast"
LCD_ROOT = "https://www.ncei.noaa.gov/oa/local-climatological-data/v2/access"
LCD_FIELDS = ("HourlyDryBulbTemperature", "HourlyPrecipitation", "HourlyWindGustSpeed")
TRACE_MM = 0.01
FORECAST_WORKERS = 4
BACKFILL_BATCH_DAYS = 8
# Pace one job to at most 500 forecast requests per minute.
FORECAST_REQUEST_SPACING = .12
FORECAST_ATTEMPTS = 4


def utc_time(timestamp):
    return datetime.fromtimestamp(timestamp, timezone.utc)


def run_at(origin):
    return (origin - RUN_DELAY) // RUN_INTERVAL * RUN_INTERVAL


def numeric(value):
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) else None


def station_quantity(properties, name, units):
    field = properties.get(name) or {}
    value = numeric(field.get("value"))
    scale = units.get(field.get("unitCode", "").split(":")[-1])
    return value * scale if value is not None and scale is not None else None


def timestamp(value, default_zone=timezone.utc):
    parsed = datetime.fromisoformat(value)
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=default_zone)
    return int(parsed.timestamp())


class ForecastRunUnavailable(ValueError):
    """The provider returned a forecast run with no weather values."""


class WeatherProvider:
    def __init__(self, client):
        self.client = client

    @lru_cache(maxsize=64)
    def forecast_run(self, park, initialized):
        params = {
            "latitude": park.latitude, "longitude": park.longitude, "models": MODEL,
            "hourly": ",".join(VARIABLES), "temperature_unit": "celsius",
            "precipitation_unit": "mm", "wind_speed_unit": "ms", "timeformat": "unixtime", "timezone": "GMT",
            "run": utc_time(initialized).strftime("%Y-%m-%dT%H:%M"),
            # Single Runs anchors forecast_hours at initialization and
            # rejects an explicit start_hour or end_hour.
            "forecast_hours": RUN_HOURS + 1,
        }
        url = os.environ.get("OMNIQUEUE_WEATHER_RUN_URL", OPEN_METEO_RUN_URL)
        if key := os.environ.get("OPEN_METEO_API_KEY"):
            params["apikey"] = key
        response = self.client.get(url, params=params)
        response.raise_for_status()
        hourly = response.json()["hourly"]
        times = hourly["time"]
        values = [tuple(numeric(value) for value in row) for row in
                  zip(*(hourly[name] for name in VARIABLES), strict=True)]
        if not times and not values:
            raise ForecastRunUnavailable("Open-Meteo returned an empty hourly forecast")
        if (not times or times[0] != initialized or times[-1] < initialized + (RUN_HOURS - 1) * HOUR
                or len(times) != len(values)
                or any(right - left != HOUR for left, right in zip(times, times[1:]))):
            raise ValueError(f"Open-Meteo returned inconsistent hourly timestamps for {params['run']} UTC")
        if not any(value is not None for row in values for value in row):
            raise ForecastRunUnavailable("Open-Meteo returned no weather values")
        return {"initialized_at": initialized, "available_at": initialized + RUN_DELAY,
                "times": times, "values": values}

    @lru_cache(maxsize=12)
    def archived_observations(self, park, year, refresh_window):
        _, station = PILOT_STATIONS[park.slug]
        response = self.client.get(f"{LCD_ROOT}/{year}/LCD_{station}_{year}.csv")
        if response.status_code == 404:
            logging.warning("NOAA has no LCDv2 file for %s in %s", station, year)
            return []
        response.raise_for_status()
        rows = csv.DictReader(response.text.lstrip("\ufeff").splitlines())
        if not {"DATE", *LCD_FIELDS}.issubset(rows.fieldnames or ()):
            raise ValueError(f"NOAA LCDv2 returned unexpected fields for {station}")
        # NOAA LCD hourly reports use the station's standard time. Respect an
        # explicit offset if supplied, and never apply daylight saving to LST.
        january = datetime(year, 1, 1, tzinfo=park.tz)
        standard = timezone(january.utcoffset())
        reports = []
        for row in rows:
            values = tuple(TRACE_MM if column == LCD_FIELDS[1] and row[column] == "T"
                           else numeric(row[column]) for column in LCD_FIELDS)
            if any(value is not None for value in values):
                valid = timestamp(row["DATE"], standard)
                reports.append((valid, valid + OBSERVATION_DELAY, values))
        return reports

    @lru_cache(maxsize=12)
    def live_observations(self, park, refresh_window):
        station, _ = PILOT_STATIONS[park.slug]
        response = self.client.get(f"https://api.weather.gov/stations/{station}/observations",
                                   params={"limit": 120})
        response.raise_for_status()
        features = response.json()["features"]
        reports = []
        for feature in features:
            row = feature["properties"]
            valid = timestamp(row["timestamp"])
            metar_rain = re.search(r"\bP(\d{4})\b", row.get("rawMessage") or "")
            rain = station_quantity(row, "precipitationLastHour", {"mm": 1., "m": 1000.})
            # Prefer METAR precision when present. NWS may round light rain to
            # zero, so a reported zero without the METAR group is uncertain.
            if metar_rain:
                rain = int(metar_rain[1]) * .254 or TRACE_MM
            values = (station_quantity(row, "temperature", {"degC": 1.}),
                      rain or None,
                      station_quantity(row, "windGust", {"km_h-1": 1 / 3.6, "m_s-1": 1., "kt": .514444}))
            reports.append((valid, valid + OBSERVATION_DELAY, values))
        return reports

    def observations(self, park, first, last, *, live=False):
        window = int(time())
        if live:
            reports = self.live_observations(park, window // (15 * 60))
        else:
            years = (utc_time(tick).astimezone(park.tz).year for tick in (first, last))
            first_year, last_year = years
            reports = [row for year in range(first_year, last_year + 1)
                       for row in self.archived_observations(park, year, window // (6 * HOUR))]
        return sorted((row for row in reports if first <= row[0] <= last), key=lambda row: row[0])

    def prediction(self, park, first_tick, origin, mode, *, live):
        if park.slug not in PILOT_STATIONS:
            return DayWeather()
        label = "NWS" if live else "NOAA LCDv2"
        try:
            observations = self.observations(park, first_tick - OBSERVATION_MAX_AGE, origin, live=live)
        except (httpx.HTTPError, ValueError, KeyError, TypeError) as error:
            logging.warning("%s observations unavailable for %s (%s)", label, park.slug, type(error).__name__)
            observations = []
        runs = []
        if mode == "observed-and-forecast":
            initialized = run_at(origin)
            for cycle in (initialized, initialized - RUN_INTERVAL):
                try:
                    runs.append(self.forecast_run(park, cycle))
                    break
                except (httpx.HTTPError, ValueError, KeyError, TypeError) as error:
                    logging.warning("Weather run unavailable for %s (%s)", park.slug, type(error).__name__)
        return DayWeather(snapshot(park, observations, runs, label))


def snapshot(park, observations, runs, source):
    return {"schema": WEATHER_SCHEMA, "park": park.slug, "station": PILOT_STATIONS[park.slug][0],
            "observation_source": source, "forecast_model": MODEL, "observations": observations, "runs": runs}


@lru_cache(maxsize=1)
def prediction_provider():
    return WeatherProvider(httpx.Client(timeout=4, headers={"User-Agent": "OmniQueue weather"}))


def forecast_retry_delay(response, attempt):
    delay = 2 ** attempt
    header = response.headers.get("Retry-After")
    if header:
        if header.isdecimal():
            return max(delay, int(header))
        try:
            return max(delay, parsedate_to_datetime(header).timestamp() - time())
        except (TypeError, ValueError, OverflowError):
            pass
    return delay


def backfill(settings, park, since, until, *, forecasts=True, refresh=False, workers=FORECAST_WORKERS):
    from ml.data import load_dataset

    dataset = load_dataset(settings.DATASET)
    if dataset["park_id"] != park.id:
        raise ValueError("The wait dataset belongs to a different park")
    days = dataset["days"]
    dates = [key for key in sorted(days) if (since is None or key >= since.isoformat())
             and (until is None or key <= until.isoformat()) and len(days[key]["timestamps"]) >= 2]
    if not dates:
        raise ValueError("No complete operating days match the requested dates")
    with (httpx.Client(timeout=15, headers={"User-Agent": "OmniQueue weather"}) as client,
          ThreadPoolExecutor(max_workers=workers) as pool):
        provider = WeatherProvider(client)
        pacing = Condition()
        next_request = 0.
        in_flight = 0
        parallelism = workers
        downloaded = {}

        def fetch(cycle):
            nonlocal in_flight, next_request, parallelism
            for attempt in range(FORECAST_ATTEMPTS):
                with pacing:
                    while True:
                        delay = next_request - monotonic()
                        if in_flight < parallelism and delay <= 0:
                            break
                        pacing.wait(timeout=delay if in_flight < parallelism else None)
                    in_flight += 1
                    next_request = monotonic() + FORECAST_REQUEST_SPACING
                try:
                    return provider.forecast_run(park, cycle)
                except ForecastRunUnavailable:
                    return None
                except (httpx.TimeoutException, httpx.NetworkError, httpx.RemoteProtocolError):
                    if attempt + 1 == FORECAST_ATTEMPTS:
                        raise
                    sleep(2 ** attempt)
                except httpx.HTTPStatusError as error:
                    if missing_forecast_run(error.response):
                        return None
                    if error.response.status_code != 429 or attempt + 1 == FORECAST_ATTEMPTS:
                        raise
                    with pacing:
                        if parallelism > 1:
                            print("Open-Meteo rate limit reached. Continuing one weather request at a time.", flush=True)
                            parallelism = 1
                        next_request = max(next_request, monotonic() + forecast_retry_delay(error.response, attempt))
                finally:
                    with pacing:
                        in_flight -= 1
                        pacing.notify_all()

        for offset in range(0, len(dates), BACKFILL_BATCH_DAYS):
            batch = dates[offset:offset + BACKFILL_BATCH_DAYS]
            cached_days = {key: load_weather(settings, key) for key in batch}
            bounds = {key: (days[key]["timestamps"][0], days[key]["timestamps"][-1]) for key in batch}
            # Include the preceding cycle as a fallback for missing runs.
            cycles_by_day = {key: range(run_at(first) - RUN_INTERVAL, run_at(last) + 1, RUN_INTERVAL)
                             for key, (first, last) in bounds.items()} if forecasts else {}
            if forecasts and not refresh:
                for cached in cached_days.values():
                    for run in cached.runs:
                        downloaded[run["initialized_at"]] = run
            needed = {cycle for cycles in cycles_by_day.values() for cycle in cycles}
            pending = {cycle: pool.submit(fetch, cycle) for cycle in sorted(needed - downloaded.keys())}
            try:
                for index, key in enumerate(batch, offset + 1):
                    cached = cached_days[key]
                    first, last = bounds[key]
                    cycles = cycles_by_day.get(key, ())
                    known = {run["initialized_at"]: run for run in cached.runs}
                    if (not refresh and cached.observations and cached.observations[-1][0] >= last - HOUR
                            and all(cycle in known for cycle in cycles)):
                        print(f"Weather {index}/{len(dates)} {key}: cached", flush=True)
                        continue
                    observations = provider.observations(park, first - OBSERVATION_MAX_AGE, last)
                    if not observations:
                        print(f"{key}: No archived station observations yet", flush=True)
                    for cycle in cycles:
                        if cycle in known and not refresh:
                            continue
                        if cycle in pending:
                            downloaded[cycle] = pending.pop(cycle).result()
                        if downloaded[cycle] is not None:
                            known[cycle] = downloaded[cycle]
                        elif cycle not in known:
                            print(f"{key}: Weather run {utc_time(cycle):%Y-%m-%d %H:%M} UTC unavailable", flush=True)
                    runs = [known[cycle] for cycle in sorted(known)]
                    save_weather(weather_path(settings, key), snapshot(park, observations or cached.observations,
                                                                      runs, "NOAA LCDv2"))
                    print(f"Weather {index}/{len(dates)} {key}: {len(observations)} reports, {len(runs)} runs", flush=True)
            finally:
                for future in pending.values():
                    future.cancel()
    print(f"Weather cache checked for {len(dates)} operating days.", flush=True)


def missing_forecast_run(response):
    if response.status_code == 404:
        return True
    if response.status_code != 400:
        return False
    reason = provider_reason(response).lower()
    return "run" in reason and any(phrase in reason for phrase in ("unavailable", "not available", "not found"))


def provider_reason(response):
    try:
        payload = response.json()
    except ValueError:
        return ""
    reason = payload.get("reason") if isinstance(payload, dict) else None
    if not isinstance(reason, str):
        return ""
    if key := os.environ.get("OPEN_METEO_API_KEY"):
        reason = reason.replace(key, "[redacted]")
    return " ".join(reason.split())[:300]


def main():
    from ml.parks import get_park, settings_for

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--park", choices=PILOT_STATIONS, required=True)
    parser.add_argument("--since", type=date.fromisoformat)
    parser.add_argument("--until", type=date.fromisoformat)
    parser.add_argument("--dataset", type=Path)
    parser.add_argument("--observed-only", action="store_true")
    parser.add_argument("--refresh", action="store_true", help="Refresh existing weather snapshots")
    args = parser.parse_args()
    park = get_park(args.park)
    try:
        settings = settings_for(park, migrate=False)
        if args.dataset:
            settings.DATASET = args.dataset.resolve()
        backfill(settings, park, args.since, args.until,
                 forecasts=not args.observed_only, refresh=args.refresh)
    except httpx.HTTPStatusError as error:
        url = error.request.url
        run = url.params.get("run")
        provider = f"{url.host} for run {run} UTC" if run else url.host
        reason = provider_reason(error.response)
        detail = f" ({reason})" if reason else ""
        raise SystemExit(f"Weather download stopped. {provider} returned HTTP {error.response.status_code}{detail}. "
                         "Downloaded days are cached.") from None
    except (httpx.HTTPError, OSError, ValueError, KeyError) as error:
        message = type(error).__name__ if isinstance(error, httpx.HTTPError) else str(error)
        raise SystemExit(f"Weather download stopped ({message}). Retry to resume.") from None


if __name__ == "__main__":
    main()
