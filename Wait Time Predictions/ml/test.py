"""Evaluate published park models on their held-out operating days."""

import io
import json
import os
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

import torch

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ml import config
from ml.attractions import modeling_day, validate_checkpoint_rides
from ml.data import (
    CLOSED, DOWN, OVERFLOW, REFURBISHMENT, TICK_SECONDS, TOKEN_LABELS, UNKNOWN,
    WAIT_STEP, align_day, load_dataset, time_features, validate_day,
)
from ml.model import build_model, select_device
from ml.availability import (
    FORECAST_POLICY_VERSION, advance_ages, decode_availability, decode_availability_sequence,
)
from ml.forecast_store import ForecastStore
from ml.parks import PARKS, get_park, settings_for
from ml.weather import PILOT_STATIONS, DayWeather, future_features, load_weather, observed_features

HORIZON_MINUTES = (5, 15, 30, 60, 120, 240, 360, 480, 600)


class ParkProgress:
    def __init__(self, park_name, *, log_updates=False):
        self.park_name = park_name
        self.log_updates = log_updates
        self.stream = sys.stdout
        self.interactive = self.stream.isatty() and not log_updates
        self.completed = self.total = self.line_width = 0

    def __enter__(self):
        if self.interactive:
            self.draw(f"{self.park_name}  Preparing evaluation")
        return self.update

    def __exit__(self, error_type, *_):
        if self.total or self.interactive:
            status = "  Failed" if error_type else ""
            self.draw(f"{self.bar()}{status}", final=True)

    def update(self, completed, total):
        self.completed, self.total = completed, total
        if self.log_updates:
            print(f"Test progress {completed}/{total}", file=self.stream, flush=True)
        elif self.interactive:
            self.draw(self.bar())

    def bar(self):
        if not self.total:
            return self.park_name
        filled = 18 * self.completed // self.total
        return f"{self.park_name}  [{'#' * filled}{'-' * (18 - filled)}]  {self.completed}/{self.total} days"

    def draw(self, line, *, final=False):
        if self.interactive:
            self.line_width = max(self.line_width, len(line))
            line = "\r" + line.ljust(self.line_width)
        print(line, file=self.stream, end="\n" if final else "", flush=True)


def empty_transitions():
    return {name: {"actual_events": 0, "predicted_events": 0, "matched_events": 0,
                   "missed_events": 0, "false_alarms": 0, "errors": []}
            for name in ("closing", "reopening")}


def score_transitions(origins, predictions, targets, observed=None):
    """Compare the next operating <-> DOWN/CLOSED transition in each rollout.

    Paths have shape [origins, steps, rides]. Only a continuous observed prefix
    is scored; missing/unknown/refurbishment states cannot establish event times.
    Repeated forecast origins are separate opportunities, not unique outages.
    """
    initial_valid = (origins >= 0) & (origins <= CLOSED)
    valid = (targets >= 0) & (targets <= CLOSED)
    if observed is not None:
        valid &= observed
    valid = valid.to(torch.int64).cumprod(dim=1).bool() & initial_valid.unsqueeze(1)
    initial_closed = (origins == DOWN) | (origins == CLOSED)
    actual_closed = (targets == DOWN) | (targets == CLOSED)
    predicted_closed = (predictions == DOWN) | (predictions == CLOSED)
    actual_events = valid & (actual_closed != initial_closed.unsqueeze(1))
    predicted_events = (valid & (predictions >= 0) & (predictions <= CLOSED)
                        & (predicted_closed != initial_closed.unsqueeze(1)))
    steps = predictions.shape[1]
    offsets = torch.arange(1, steps + 1, device=predictions.device).view(1, steps, 1)
    actual_first = torch.where(actual_events, offsets, steps + 1).amin(dim=1)
    predicted_first = torch.where(predicted_events, offsets, steps + 1).amin(dim=1)
    results = empty_transitions()
    for name, closed in (("closing", False), ("reopening", True)):
        eligible = initial_valid & valid[:, 0] & (initial_closed == closed)
        actual = eligible & (actual_first <= steps)
        predicted = eligible & (predicted_first <= steps)
        matched = actual & predicted
        results[name] = {
            "actual_events": actual.sum().item(), "predicted_events": predicted.sum().item(),
            "matched_events": matched.sum().item(), "missed_events": (actual & ~predicted).sum().item(),
            "false_alarms": (predicted & ~actual).sum().item(),
            "errors": ((predicted_first[matched] - actual_first[matched]) * TICK_SECONDS / 60).tolist(),
        }
    return results


def numeric_wait_errors(predictions, targets):
    """Signed minute errors for numeric wait pairs, excluding the 300+ bucket."""
    valid = ((predictions >= 0) & (predictions < OVERFLOW)
             & (targets >= 0) & (targets < OVERFLOW))
    return ((predictions[valid] - targets[valid]) * WAIT_STEP).to(device="cpu", dtype=torch.float64)


@torch.inference_mode()
def forecast_day(model, day, rides, device, batch_size, *, transition_totals=None):
    """Branch from each observed prefix and predict for up to ten hours.

    The prefix pass saves a separate GRU state at each origin. Batching those
    independent states avoids re-encoding every prefix for every forecast.
    V3 queries each saved origin directly; older models consume generated tokens.
    Future observations are read only when collecting scoring targets.
    """
    from zoneinfo import ZoneInfo
    from ml.data import PARK_TIMEZONE
    park_timezone = ZoneInfo(day["timezone"]) if day.get("timezone") else PARK_TIMEZONE
    model.eval()
    validate_day(day)
    timestamps = day["timestamps"]
    if any(right <= left for left, right in zip(timestamps, timestamps[1:])):
        raise ValueError("Day timestamps must be strictly increasing")
    tokens = align_day(day, rides).to(device)
    # A forecast must stay inside one continuously observed operating session.
    remaining = [0] * len(timestamps)
    for index in range(len(timestamps) - 2, -1, -1):
        if timestamps[index + 1] - timestamps[index] == TICK_SECONDS:
            remaining[index] = remaining[index + 1] + 1
    observed_features = torch.tensor(time_features(timestamps[1:], park_timezone), dtype=torch.float32, device=device)
    origins, states, first_logits, locks, absences, outage_ages = [], [], [], [], [], []
    hidden = None
    ages = torch.zeros(len(rides), dtype=torch.long, device=device)
    seen = torch.zeros(len(rides), dtype=torch.bool, device=device)
    interpolated = day.get("interpolated_ticks", {})
    observed = torch.tensor([str(tick) not in interpolated for tick in timestamps], device=device)
    for index in range(len(timestamps) - 1):
        if index and timestamps[index] - timestamps[index - 1] != TICK_SECONDS:
            ages.zero_()
        ages = advance_ages(ages, tokens[index])
        logits, hidden = model(tokens[index:index + 1].unsqueeze(0),
                               observed_features[index:index + 1].unsqueeze(0), hidden)
        seen = seen | (tokens[index] != UNKNOWN)
        if not remaining[index]:
            continue
        # Interpolation cannot expose an endpoint later than this origin.
        if any(int(tick) <= timestamps[index] < right for tick, (_, right) in interpolated.items()):
            continue
        origins.append(index)
        states.append(hidden)
        first_logits.append(logits[0, 0])
        locks.append(tokens[index] == REFURBISHMENT)
        absences.append(~seen)
        outage_ages.append(ages)
    results = []
    for start in range(0, len(origins), batch_size):
        selected = origins[start:start + batch_size]
        origin_indices = torch.tensor(selected, device=device)
        lengths = torch.tensor([remaining[index] for index in selected], device=device)
        hidden = torch.cat(states[start:start + batch_size], dim=1)
        origin_states = hidden
        origin_tokens = tokens[origin_indices]
        previous = origin_tokens
        logits = torch.stack(first_logits[start:start + batch_size])
        locked = torch.stack(locks[start:start + batch_size])
        absent = torch.stack(absences[start:start + batch_size])
        ages = torch.stack(outage_ages[start:start + batch_size])
        observed_ages = ages
        survival = torch.ones_like(ages, dtype=torch.float32)
        steps = min(max(HORIZON_MINUTES) // 5, max(remaining[index] for index in selected))
        paths = []
        for step in range(1, steps + 1):
            # Direct forecasts use exactly the same probabilities, conditional
            # median waits and causal availability decoder as the map.
            if hasattr(model, "forecast_probabilities"):
                probabilities = model.direct_probabilities(logits.unsqueeze(1), observed_ages, [[step]])[:, 0]
                prediction = decode_availability(probabilities, previous)
            else:
                prediction, survival = model.greedy_prediction(logits, ages, survival)
            prediction[locked] = REFURBISHMENT
            prediction[absent] = UNKNOWN
            previous = prediction
            ages = advance_ages(ages, prediction)
            survival = torch.where(ages > 0, survival, 1.)
            if transition_totals is not None:
                paths.append(prediction.cpu())
            minutes = step * 5
            if minutes in HORIZON_MINUTES:
                eligible = lengths >= step
                if eligible.any():
                    indices = origin_indices[eligible]
                    results.append((minutes, indices.cpu(), prediction[eligible].cpu(),
                                    tokens[indices + step].cpu()))
            if step < steps:
                future = [timestamps[index] + (step + 1) * TICK_SECONDS for index in selected]
                features = torch.tensor(time_features(future, park_timezone), dtype=torch.float32, device=device).unsqueeze(1)
                if hasattr(model, "horizon_logits"):
                    logits = model.horizon_logits(origin_states, origin_tokens, features, [[step + 1]])
                else:
                    logits, hidden = model(prediction.unsqueeze(1), features, hidden)
                logits = logits[:, 0]
        if transition_totals is not None:
            offsets = torch.arange(1, steps + 1, device=device)
            indices = (origin_indices[:, None] + offsets).clamp_max(len(tokens) - 1)
            known_ticks = ((offsets <= lengths[:, None]) & observed[indices]
                           & observed[origin_indices, None]).unsqueeze(-1)
            events = score_transitions(tokens[origin_indices].cpu(), torch.stack(paths, dim=1),
                                       tokens[indices].cpu(), known_ticks.cpu())
            for name, values in events.items():
                for field, value in values.items():
                    if field == "errors":
                        transition_totals[name][field].extend(value)
                    else:
                        transition_totals[name][field] += value
    return results


def _prepare_test_day(day, rides, weather=None):
    """Prepare independent origin metadata without reading future ride targets."""
    from zoneinfo import ZoneInfo
    from ml.data import PARK_TIMEZONE
    validate_day(day)
    timestamps = day["timestamps"]
    if any(right <= left for left, right in zip(timestamps, timestamps[1:])):
        raise ValueError("Day timestamps must be strictly increasing")
    timezone = ZoneInfo(day["timezone"]) if day.get("timezone") else PARK_TIMEZONE
    tokens = align_day(day, rides)
    remaining = [0] * len(timestamps)
    for index in range(len(timestamps) - 2, -1, -1):
        if timestamps[index + 1] - timestamps[index] == TICK_SECONDS:
            remaining[index] = remaining[index + 1] + 1
    interpolated = day.get("interpolated_ticks", {})
    observed = torch.tensor([str(tick) not in interpolated for tick in timestamps])
    ages = torch.zeros(len(rides), dtype=torch.long)
    origins, outage_ages = [], []
    for index in range(len(timestamps) - 1):
        if index and timestamps[index] - timestamps[index - 1] != TICK_SECONDS:
            ages = torch.zeros_like(ages)
        ages = advance_ages(ages, tokens[index])
        if remaining[index] and not any(int(tick) <= timestamps[index] < right
                                        for tick, (_, right) in interpolated.items()):
            origins.append(index)
            outage_ages.append(ages)
    calendar = time_features(timestamps[1:], timezone)
    features = observed_features(calendar, weather, timestamps[:-1]) if weather is not None else calendar
    return {"tokens": tokens, "timestamps": timestamps, "timezone": timezone, "weather": weather,
            "features": torch.tensor(features, dtype=torch.float32),
            "remaining": remaining, "observed": observed, "origins": origins, "ages": outage_ages}


@torch.inference_mode()
def forecast_days(model, days, rides, device, batch_size, *, horizon_batch_size=8, weather_days=None):
    """Evaluate a bounded group of independent days together.

    V3 encodes all days in one causal, padded forward pass. Origin states are
    then batched across days, and independent future leads share model queries.
    Availability decoding stays causal across leads. Only scoring reads future
    targets, and each origin retains its own session and interpolation limits.
    Older architectures retain their existing autoregressive evaluator.
    """
    if batch_size < 1 or horizon_batch_size < 1:
        raise ValueError("Evaluation origin and horizon batch sizes must be positive")
    if not hasattr(model, "forecast_probabilities"):
        results = []
        for day in days:
            transitions = empty_transitions()
            forecasts = forecast_day(model, day, rides, device, batch_size, transition_totals=transitions)
            results.append((forecasts, transitions))
        return results
    from torch.nn.utils.rnn import pad_sequence
    model.eval()
    weather_mode = getattr(model, "weather_mode", "off")
    if weather_mode != "off" and weather_days is None:
        weather_days = [DayWeather()] * len(days)
    prepared = [_prepare_test_day(day, rides, weather_days[row] if weather_days is not None else None)
                for row, day in enumerate(days)]
    results = [([], empty_transitions()) for _ in days]
    # Round-robin origins keep multiple days represented in each GPU query,
    # rather than draining one day's forecast origins before the next day.
    records = [(row, day["origins"][index], day["ages"][index])
               for index in range(max((len(day["origins"]) for day in prepared), default=0))
               for row, day in enumerate(prepared) if index < len(day["origins"])]
    if not records:
        return results
    rows, origins, outage_ages = zip(*records)
    outage_ages = torch.stack(outage_ages).to(device)
    inputs = pad_sequence([day["tokens"][:-1] for day in prepared], batch_first=True, padding_value=UNKNOWN).to(device)
    features = pad_sequence([day["features"] for day in prepared], batch_first=True).to(device)
    immediate, states = model(inputs, features, return_state_sequence=True)
    rows_device = torch.tensor(rows, device=device)
    origins_device = torch.tensor(origins, device=device)
    origin_states = states[:, rows_device, origins_device].contiguous()
    first_logits = immediate[rows_device, origins_device]
    origin_tokens = inputs[rows_device, origins_device]
    del immediate, states, inputs, features
    lengths = torch.tensor([prepared[row]["remaining"][origin] for row, origin in zip(rows, origins)])
    steps = min(max(HORIZON_MINUTES) // 5, int(lengths.max()))
    for start in range(0, len(origins), batch_size):
        end = min(start + batch_size, len(origins))
        selected_rows, selected_origins = rows[start:end], origins[start:end]
        count = end - start
        batch_steps = min(steps, int(lengths[start:end].max()))
        # Calendar features are known at the origin, including leads after a
        # day's final observation. Such leads are generated but never scored.
        query_rows = []
        for row, origin in zip(selected_rows, selected_origins):
            day = prepared[row]
            origin_tick = day["timestamps"][origin]
            ticks = [origin_tick + step * TICK_SECONDS for step in range(1, batch_steps + 1)]
            calendar = time_features(ticks, day["timezone"])
            if weather_mode == "observed-and-forecast":
                calendar = future_features(calendar, day["weather"], origin_tick, ticks)
            query_rows.append(calendar)
        query_features = torch.tensor(query_rows, dtype=torch.float32, device=device)
        tokens = origin_tokens[start:end]
        previous = tokens.cpu()
        locked = previous == REFURBISHMENT
        absent = torch.stack([(prepared[row]["tokens"][:origin + 1] == UNKNOWN).all(0)
                              for row, origin in zip(selected_rows, selected_origins)])
        paths = []
        for lead_start in range(0, batch_steps, horizon_batch_size):
            lead_end = min(lead_start + horizon_batch_size, batch_steps)
            leads = torch.arange(lead_start + 1, lead_end + 1, device=device)
            logits = model.horizon_logits(origin_states[:, start:end], tokens,
                                           query_features[:, lead_start:lead_end], leads)
            if lead_start == 0 and weather_mode == "off":
                logits[:, 0] = first_logits[start:end]
            probabilities = model.direct_probabilities(logits, outage_ages[start:end], leads).cpu()
            prediction = decode_availability_sequence(probabilities, previous)
            prediction.masked_fill_(locked.unsqueeze(1), REFURBISHMENT)
            prediction.masked_fill_(absent.unsqueeze(1), UNKNOWN)
            previous = prediction[:, -1]
            paths.append(prediction)
        paths = torch.cat(paths, dim=1)
        for row in sorted(set(selected_rows)):
            selected = torch.tensor([index for index in range(count) if selected_rows[index] == row])
            indices = torch.tensor([selected_origins[index] for index in selected.tolist()])
            day = prepared[row]
            forecasts, transitions = results[row]
            day_lengths = lengths[start:end][selected]
            for minutes in HORIZON_MINUTES:
                step = minutes // 5
                eligible = day_lengths >= step
                if step <= batch_steps and eligible.any():
                    eligible_origins = indices[eligible]
                    forecasts.append((minutes, eligible_origins, paths[selected[eligible], step - 1],
                                      day["tokens"][eligible_origins + step]))
            offsets = torch.arange(1, batch_steps + 1)
            targets = (indices[:, None] + offsets).clamp_max(len(day["tokens"]) - 1)
            observed = ((offsets <= day_lengths[:, None]) & day["observed"][targets]
                        & day["observed"][indices, None]).unsqueeze(-1)
            events = score_transitions(day["tokens"][indices], paths[selected], day["tokens"][targets], observed)
            for name, values in events.items():
                for field, value in values.items():
                    if field == "errors":
                        transitions[name][field].extend(value)
                    else:
                        transitions[name][field] += value
    return results


def summarize_wait_errors(errors):
    """Pool individual ride/tick errors, including exact matches in all averages."""
    errors = torch.as_tensor(errors, dtype=torch.float64, device="cpu").flatten()
    count = errors.numel()
    if not count:
        return {"count": 0, "absolute_minutes": None, "signed_minutes": None,
                "mse_minutes_squared": None, "rmse_minutes": None, "overpredictions": None,
                "underpredictions": None, "exact_matches": None}

    def distribution(values):
        q1, median, q3 = values.quantile(torch.tensor([.25, .5, .75], dtype=torch.float64)).tolist()
        return {"mean": values.mean().item(), "min": values.min().item(),
                "q1": q1, "median": median, "q3": q3, "max": values.max().item(),
                "std": values.std(correction=0).item()}

    def direction(values):
        return {"count": values.numel(), "fraction": values.numel() / count,
                "mean_magnitude_minutes": values.abs().mean().item() if values.numel() else None}

    exact = (errors == 0).sum().item()
    mse = errors.square().mean().item()
    return {"count": count, "absolute_minutes": distribution(errors.abs()),
            "signed_minutes": distribution(errors), "mse_minutes_squared": mse, "rmse_minutes": mse ** .5,
            "overpredictions": direction(errors[errors > 0]),
            "underpredictions": direction(errors[errors < 0]),
            "exact_matches": {"count": exact, "fraction": exact / count}}


def horizon_label(minutes):
    amount, unit = (minutes / 60, "hour") if minutes >= 60 else (minutes, "minute")
    return f"{amount:g} {unit}{'' if amount == 1 else 's'}"


def print_horizon(minutes, result):
    accuracy = f"{result['accuracy']:.1%}" if result["accuracy"] is not None else "N/A"
    stats = result["wait_errors"]
    if stats["count"]:
        error = (f"MAE {stats['absolute_minutes']['mean']:.2f} min | "
                 f"MSE {stats['mse_minutes_squared']:.2f} min^2 | "
                 f"RMSE {stats['rmse_minutes']:.2f} min | bias {stats['signed_minutes']['mean']:+.2f} min")
    else:
        error = "MAE N/A | MSE N/A | RMSE N/A | bias N/A"
    print(f"{horizon_label(minutes):>10}: accuracy {accuracy} | {error} | {result['forecast_count']:,} forecasts | "
          f"numeric pairs {stats['count']:,}/{stats['actual_numeric_wait_count']:,}", flush=True)


def summarize_transitions(totals):
    results = {}
    for name, counts in totals.items():
        exact = sum(error == 0 for error in counts["errors"])
        results[name] = {key: value for key, value in counts.items() if key != "errors"}
        results[name].update(exact_events=exact,
                             accuracy=exact / counts["actual_events"] if counts["actual_events"] else None,
                             timing_errors=summarize_wait_errors(counts["errors"]))
    return results


def print_transitions(results):
    print(f"\nClosure/reopening timing (next transition per ride/forecast origin, up to {horizon_label(max(HORIZON_MINUTES))}; "
          "DOWN or CLOSED = unavailable):", flush=True)
    for name, counts in results.items():
        accuracy, stats = counts["accuracy"], counts["timing_errors"]
        accuracy_text = f"{accuracy:.1%}" if accuracy is not None else "N/A"
        timing = (f"timing MAE {stats['absolute_minutes']['mean']:.2f} min | "
                  f"bias {stats['signed_minutes']['mean']:+.2f} min" if stats["count"] else
                  "timing MAE N/A | bias N/A")
        print(f"  {name.capitalize()}: exact {accuracy_text} ({counts['exact_events']:,}/{counts['actual_events']:,}) | "
              f"{timing} | matched {counts['matched_events']:,}/{counts['actual_events']:,} | "
              f"missed {counts['missed_events']:,} | false alarms {counts['false_alarms']:,}", flush=True)
    print("Timing errors use matched next transitions; positive bias = late, negative = early. "
          "Unknown/refurbishment/interpolated observations and session breaks end timing coverage.", flush=True)


def print_test_results(result):
    dates = result["dates"]
    print(f"Test: {len(dates)} held-out days ({', '.join(dates)})", flush=True)
    print(f"{result['forecast_strategy']} forecasts from every eligible five-minute origin; "
          "only observations at or before each origin enter its forecast.", flush=True)
    if batches := result["parallel_evaluation"]:
        print(f"Parallel evaluation: up to {batches['days']} days, {batches['origins']} forecast origins "
              f"and {batches['leads']} future leads per model query.", flush=True)
    for minutes, horizon in result["horizons"].items():
        print_horizon(minutes, horizon)
    print("Accuracy scores wait/overflow and DOWN tokens. Minute errors require two numeric wait tokens "
          "(0-300 min); numeric pairs shows coverage of actual numeric waits. "
          "Forecasts stop at session breaks and the end of each day.", flush=True)
    print_transitions(result["transitions"])
    if weather := result.get("weather"):
        print(f"Weather inputs: {weather['mode']}. Cached weather on {weather['cached_days']}/{len(dates)} test days.",
              flush=True)
        for name, horizons in weather["subsets"].items():
            print(name.replace("_", " ").capitalize(), flush=True)
            for minutes, row in horizons.items():
                metrics = [f"{label} {value:.2f}" if value is not None else f"{label} N/A"
                           for label, value in (("MAE", row["mae"]), ("DOWN recall", row["down_recall"]),
                                                ("CLOSED recall", row["closed_recall"]))]
                print(f"{horizon_label(minutes):>10}: {row['origins']:,} origins | {' | '.join(metrics)}", flush=True)
    print(f"Test completed in {result['elapsed_seconds']:.1f}s", flush=True)


def accumulate_weather_subsets(subsets, forecasts, ticks, weather):
    observed = torch.tensor(weather.observed(ticks))
    for minutes, origins, predictions, targets in forecasts:
        target_ticks = origins + minutes // (TICK_SECONDS // 60)
        verifying = observed[target_ticks]
        wet_or_windy = ((verifying[:, 4].bool() & (verifying[:, 1] >= .01))
                        | (verifying[:, 5].bool() & (verifying[:, 2] >= 10 / 15)))
        missing_observations = ~observed[origins, 3:].bool().any(-1)
        missing_forecast = torch.tensor([not any(weather.future(ticks[origin], [ticks[target]])[0][3:])
                                         for origin, target in zip(origins.tolist(), target_ticks.tolist())])
        for name, selected in (("wet_or_windy", wet_or_windy),
                               ("missing_observations", missing_observations),
                               ("missing_forecast", missing_forecast)):
            if not selected.any():
                continue
            row = subsets[name].setdefault(minutes, [0] * 7)
            actual, predicted = targets[selected], predictions[selected]
            errors = numeric_wait_errors(predicted, actual)
            down, closed = actual == DOWN, actual == CLOSED
            counts = (int(selected.sum()), int(errors.abs().sum()), len(errors),
                      int(down.sum()), int((down & (predicted == DOWN)).sum()),
                      int(closed.sum()), int((closed & (predicted == CLOSED)).sum()))
            for index, value in enumerate(counts):
                row[index] += value


def evaluate(settings=config, *, checkpoint_source=None, progress=None, show_results=True):
    if settings.BATCH_SIZE < 1:
        raise ValueError("BATCH_SIZE must be positive")
    day_batch_size = getattr(settings, "TEST_DAY_BATCH_SIZE", config.TEST_DAY_BATCH_SIZE)
    horizon_batch_size = getattr(settings, "TEST_HORIZON_BATCH_SIZE", config.TEST_HORIZON_BATCH_SIZE)
    if day_batch_size < 1 or horizon_batch_size < 1:
        raise ValueError("Evaluation day and horizon batch sizes must be positive")
    started = time.perf_counter()
    device = select_device(settings.DEVICE)
    source = settings.CHECKPOINT if checkpoint_source is None else checkpoint_source
    checkpoint = torch.load(source, map_location=device, weights_only=True)
    if hasattr(settings, "PARK") and checkpoint.get("park_id") != get_park(settings.PARK).id:
        raise ValueError("Checkpoint belongs to a different park")
    if checkpoint.get("version") != 1 or checkpoint.get("token_labels") != TOKEN_LABELS:
        raise ValueError("Unsupported checkpoint or token vocabulary")
    validate_checkpoint_rides(checkpoint["rides"])
    fields = ("train_dates", "validation_dates", "test_dates")
    if any(field not in checkpoint for field in fields):
        raise ValueError("This checkpoint has no saved day splits. Retrain with ml/train.py before testing")
    partitions = [checkpoint[field] for field in fields]
    seen = set()
    for selected in partitions:
        if len(set(selected)) != len(selected) or seen.intersection(selected):
            raise ValueError("Checkpoint train/validation/test dates overlap; retrain before testing")
        seen.update(selected)
    dates = checkpoint["test_dates"]
    if not dates:
        raise ValueError("This checkpoint has no held-out test days. Set TEST_SPLIT > 0 and retrain")
    dataset = load_dataset(settings.DATASET)
    if dataset["park_id"] != checkpoint["park_id"]:
        raise ValueError("Dataset and checkpoint belong to different parks")
    missing = [day for day in dates if day not in dataset["days"]]
    if missing:
        raise ValueError(f"Saved test days are missing from the complete-day cache: {', '.join(missing)}")
    if any(len(dataset["days"][day]["timestamps"]) < 2 for day in dates):
        raise ValueError("Every saved test day needs at least two snapshots")
    model = build_model(**checkpoint["model_config"]).to(device)
    model.load_state_dict(checkpoint["model_state"])
    weather_mode = getattr(model, "weather_mode", "off")
    pilot = any(PARKS[slug].id == checkpoint["park_id"] for slug in PILOT_STATIONS)
    weather_by_date = {day: load_weather(settings, day) for day in dates} if pilot or weather_mode != "off" else {}
    weather_subsets = {"wet_or_windy": {}, "missing_observations": {}, "missing_forecast": {}}
    cached_weather = sum(row.payload is not None for row in weather_by_date.values())
    strategy = "Direct multi-horizon" if hasattr(model, "horizon_logits") else "Autoregressive greedy"
    parallel = None
    if hasattr(model, "forecast_probabilities"):
        parallel = {"days": day_batch_size, "origins": settings.BATCH_SIZE, "leads": horizon_batch_size}
    else:
        day_batch_size = 1
    transitions = empty_transitions()
    totals = {minutes: {"correct": 0, "scored": 0, "forecasts": 0, "numeric_actual": 0, "errors": []}
              for minutes in HORIZON_MINUTES}
    if progress is not None:
        progress(0, len(dates))
    for start in range(0, len(dates), day_batch_size):
        selected_dates = dates[start:start + day_batch_size]
        days = [modeling_day(dataset["days"][key]) for key in selected_dates]
        weather_options = ({"weather_days": [weather_by_date[key] for key in selected_dates]}
                           if weather_mode != "off" else {})
        batches = forecast_days(model, days, checkpoint["rides"], device, settings.BATCH_SIZE,
                                horizon_batch_size=horizon_batch_size, **weather_options)
        for key, day, (forecasts, events) in zip(selected_dates, days, batches):
            if cached_weather or weather_mode != "off":
                accumulate_weather_subsets(weather_subsets, forecasts, day["timestamps"], weather_by_date[key])
            for name, values in events.items():
                for field, value in values.items():
                    if field == "errors":
                        transitions[name][field].extend(value)
                    else:
                        transitions[name][field] += value
            for minutes, origins, predictions, targets in forecasts:
                total = totals[minutes]
                valid = (targets >= 0) & (targets <= DOWN)
                total["correct"] += ((predictions == targets) & valid).sum().item()
                total["scored"] += valid.sum().item()
                total["forecasts"] += len(origins)
                total["numeric_actual"] += ((targets >= 0) & (targets < OVERFLOW)).sum().item()
                total["errors"].append(numeric_wait_errors(predictions, targets))
        if progress is not None:
            progress(start + len(selected_dates), len(dates))
    results = {}
    for minutes, total in totals.items():
        wait_errors = summarize_wait_errors(torch.cat(total["errors"]) if total["errors"] else [])
        wait_errors["actual_numeric_wait_count"] = total["numeric_actual"]
        results[minutes] = {
            "accuracy": total["correct"] / total["scored"] if total["scored"] else None,
            "correct_targets": total["correct"], "scored_targets": total["scored"],
            "forecast_count": total["forecasts"], "wait_errors": wait_errors,
        }
    result = {"forecast_policy_version": FORECAST_POLICY_VERSION, "dates": dates,
              "horizons": results, "transitions": summarize_transitions(transitions),
              "forecast_strategy": strategy, "parallel_evaluation": parallel,
              "elapsed_seconds": time.perf_counter() - started}
    if cached_weather or weather_mode != "off":
        result["weather"] = {
            "mode": weather_mode, "cached_days": cached_weather,
            "revisions": {day: row.revision for day, row in weather_by_date.items()},
            "subsets": {
                name: {minutes: {"origins": origins, "mae": error / pairs if pairs else None,
                                 "down_recall": hits_down / down if down else None,
                                 "closed_recall": hits_closed / closed if closed else None}
                       for minutes, (origins, error, pairs, down, hits_down, closed, hits_closed)
                       in sorted(horizons.items())}
                for name, horizons in weather_subsets.items()
            },
        }
    if show_results:
        print_test_results(result)
    return result


def write_report(path, report):
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as target:
            json.dump(report, target, allow_nan=False)
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)
    print(f"Test report saved to {path}", flush=True)


def evaluate_local(settings, output, *, log_progress=False):
    evaluated_stat = settings.CHECKPOINT.stat()
    with ParkProgress(PARKS[settings.PARK].name, log_updates=log_progress) as progress:
        results = evaluate(settings, progress=progress, show_results=False)
    print_test_results(results)
    if output:
        stat = settings.CHECKPOINT.stat()
        if (stat.st_mtime_ns, stat.st_size) != (evaluated_stat.st_mtime_ns, evaluated_stat.st_size):
            raise ValueError("The model changed during testing. Run the test again for the saved model.")
        write_report(output, {"version": 1, "park_id": settings.PARK_ID,
                              "evaluated_at": datetime.now(timezone.utc).isoformat(),
                              "checkpoint_mtime_ns": stat.st_mtime_ns, "checkpoint_size": stat.st_size,
                              **results})


def evaluate_published(parks, **overrides):
    from google.api_core.exceptions import GoogleAPIError
    from google.auth.exceptions import GoogleAuthError

    try:
        store = ForecastStore()
        try:
            manifests = store.active_models(parks)
            reports = {}
            for slug in parks:
                park = PARKS[slug]
                report = reports[slug] = {"park_id": park.id}
                try:
                    manifest = manifests[slug]
                    if manifest is None:
                        reason = "No published model"
                        print(f"{slug}: Skipped because no published model exists.", flush=True)
                        report.update(status="skipped", reason=reason)
                        continue
                    report.update(model_name=manifest["name"], model_version=manifest["version"],
                                  checkpoint_sha256=manifest["sha256"])
                    with ParkProgress(park.name) as progress:
                        data = store.read_checkpoint(slug, manifest)
                        if data is None:
                            raise ValueError("Published checkpoint is missing or failed checksum verification")
                        settings = settings_for(park, migrate=False, **overrides)
                        with io.BytesIO(data) as checkpoint:
                            result = evaluate(settings, checkpoint_source=checkpoint, progress=progress, show_results=False)
                        report.update(result, status="evaluated")
                except Exception as error:
                    # A download, dataset, or inference failure for one park must not stop the batch.
                    message = f"{type(error).__name__}: {error}"
                    print(f"{slug}: Evaluation failed. {message}", file=sys.stderr, flush=True)
                    report.update(status="failed", error=message)
            return reports
        finally:
            store.db.close()
    except (GoogleAPIError, GoogleAuthError) as error:
        raise ValueError(f"Could not read published models from Firestore: {error}") from error


def overall_accuracy(reports):
    evaluated = [report for report in reports.values() if report["status"] == "evaluated"]
    horizons = {}
    if evaluated:
        for minutes in HORIZON_MINUTES:
            results = [report["horizons"][minutes] for report in evaluated]
            correct = sum(result["correct_targets"] for result in results)
            scored = sum(result["scored_targets"] for result in results)
            horizons[minutes] = {"accuracy": correct / scored if scored else None,
                                 "correct_targets": correct, "scored_targets": scored}
    return {"evaluated_parks": len(evaluated), "horizons": horizons}


def print_published_results(reports, overall):
    for slug, report in reports.items():
        if report["status"] == "evaluated":
            print(f"\n{PARKS[slug].name} | {report['model_name']} ({report['model_version']})", flush=True)
            print_test_results(report)
    if overall["evaluated_parks"] > 1:
        print(f"\nOverall accuracy across {overall['evaluated_parks']} parks", flush=True)
        for minutes, result in overall["horizons"].items():
            accuracy = f"{result['accuracy']:.1%}" if result["accuracy"] is not None else "N/A"
            print(f"{horizon_label(minutes):>10}: accuracy {accuracy} | "
                  f"{result['correct_targets']:,}/{result['scored_targets']:,} scored targets", flush=True)


def main():
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--park", choices=PARKS, help="Limit published evaluation to one park")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default=config.DEVICE)
    parser.add_argument("--checkpoint", type=Path, help="Evaluate a local checkpoint (defaults to the configured park)")
    parser.add_argument("--dataset", type=Path, help="Override the dataset for a single park")
    parser.add_argument("--output", type=Path, help="Save test metrics as JSON")
    parser.add_argument("--log-progress", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--day-batch-size", type=int, default=config.TEST_DAY_BATCH_SIZE,
                        help="Maximum independent days encoded together")
    parser.add_argument("--horizon-batch-size", type=int, default=config.TEST_HORIZON_BATCH_SIZE,
                        help="Maximum direct future leads per model query")
    args = parser.parse_args()
    if args.dataset and not (args.park or args.checkpoint):
        parser.error("--dataset requires --park or --checkpoint")
    overrides = {"DEVICE": args.device, "TEST_DAY_BATCH_SIZE": args.day_batch_size,
                 "TEST_HORIZON_BATCH_SIZE": args.horizon_batch_size}
    if args.dataset:
        overrides["DATASET"] = args.dataset.resolve()
    try:
        if args.checkpoint:
            settings = settings_for(args.park or config.PARK, CHECKPOINT=args.checkpoint.resolve(), **overrides)
            evaluate_local(settings, args.output, log_progress=args.log_progress)
            return 0

        parks = (args.park,) if args.park else tuple(PARKS)
        reports = evaluate_published(parks, **overrides)
        overall = overall_accuracy(reports)
        print_published_results(reports, overall)
        if args.output:
            write_report(args.output, {"version": 1, "evaluated_at": datetime.now(timezone.utc).isoformat(),
                                       "parks": reports, "overall": overall})
        evaluated = overall["evaluated_parks"]
        skipped = sum(report["status"] == "skipped" for report in reports.values())
        failed = len(reports) - evaluated - skipped
        print(f"Published model evaluation: {evaluated} evaluated, {skipped} skipped, {failed} failed.", flush=True)
        return 1 if failed else 0
    except (ValueError, KeyError, OSError) as error:
        raise SystemExit(str(error)) from error


if __name__ == "__main__":
    sys.exit(main())
