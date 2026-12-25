"""Local-only Disneyland replay against an existing v4 checkpoint."""
import argparse
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from ml.attractions import modeling_day, validate_checkpoint_rides
from ml.compare_waits import PRIMARY_MINUTES, score_pairs, summarize
from ml.data import DOWN, OVERFLOW, TICK_SECONDS, TOKEN_LABELS, UNKNOWN, WAIT_STEP, align_day, load_dataset
from ml.events import V4, load_calendar, with_schedule
from ml.model import build_model, select_device
from ml.parks import settings_for
from ml.test import HORIZON_MINUTES, forecast_days, write_report
from ml.wait_rules import Calendar, SLOTS, WaitRules
from ml.wait_rules_v2 import RefinedRules


DEFAULT_RUN = "01a278a91c877b0398a485d2ef036b74"


def split_dates(checkpoint, days, split):
    train, validation, test = (checkpoint[k + "_dates"] for k in ("train", "validation", "test"))
    saved = train + validation + test
    if not train or not test or len(set(saved)) != len(saved) or set(saved).difference(days):
        raise ValueError("Need complete, disjoint saved splits")
    dates = {"test": test, "validation": validation, "future": [d for d in days if d > max(saved)]}[split]
    if not dates:
        raise ValueError(f"No complete days for {split}")
    return sorted(train), sorted(dates)


def grid(day, rides, timezone):
    calendar, start = Calendar.from_schedule(day, timezone)
    slots, remainder = np.divmod(np.asarray(day["timestamps"]) - start, TICK_SECONDS)
    if remainder.any() or slots.min() < 0 or slots.max() >= SLOTS or np.any(np.diff(slots) <= 0):
        raise ValueError("Invalid Disneyland observation clock")
    tokens = np.full((SLOTS, len(rides)), UNKNOWN, dtype=np.int64)
    tokens[slots] = align_day(day, rides).numpy()
    observed = np.array([str(t) not in day.get("interpolated_ticks", {}) for t in day["timestamps"]])
    # Do not let a future interpolation endpoint influence the rules.
    tokens[slots[~observed]] = UNKNOWN
    return calendar, tokens, slots, torch.from_numpy(observed)


def score(baseline, candidate, targets):
    counts = score_pairs(baseline, candidate, targets)
    counts["forecasts"] = len(targets)
    # ml.test's exact accuracy excludes CLOSED. ml.compare_waits includes it.
    valid = (targets >= 0) & (targets <= DOWN)
    counts["valid"] = int(valid.sum())
    for name, pred in (("baseline", baseline), ("candidate", candidate)):
        counts[name + "_exact"] = int(((pred == targets) & valid).sum())
        pair = (targets >= 0) & (targets < OVERFLOW) & (pred >= 0) & (pred < OVERFLOW)
        error = (pred[pair] - targets[pair]) * WAIT_STEP
        counts[name + "_squared"] = int(error.square().sum())
        counts[name + "_signed"] = int(error.sum())
    return counts


def aggregate(rows):
    result = summarize(rows)
    total = Counter()
    for row in rows:
        total.update(row)  # Keep negative signed errors.
    result.update(origins=total["forecasts"], scored_targets=total["valid"])
    for name in ("baseline", "candidate"):
        count = total[name + "_covered"]
        mse = total[name + "_squared"] / count if count else None
        signed = total[name + "_signed"]
        result[name].update(accuracy=total[name + "_exact"] / total["valid"] if total["valid"] else None,
                            mse=mse, rmse=mse**.5 if count else None, bias=signed / count if count else None)
    return result


def pool_days(daily, leads):
    pooled = []
    for day in daily.values():
        row = Counter()
        for h in leads:
            row.update(day[h])
        pooled.append(row)
    return pooled


def report(daily):
    pooled = pool_days(daily, PRIMARY_MINUTES)
    long_leads = [h for h in HORIZON_MINUTES if h >= 240]
    return {"primary_minutes": PRIMARY_MINUTES, "primary": aggregate(pooled),
            "all_leads": aggregate(pool_days(daily, HORIZON_MINUTES)),
            "four_hours_and_up": aggregate(pool_days(daily, long_leads)),
            "horizons": {h: aggregate([day[h] for day in daily.values()]) for h in HORIZON_MINUTES},
            "daily_primary": dict(zip(daily, pooled, strict=True))}


def compare(checkpoint, split, device, *, refined=False):
    settings = settings_for("disneyland", migrate=False)
    data = load_dataset(settings.DATASET)
    cp = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if (cp["park_id"] != settings.PARK_ID or data["park_id"] != settings.PARK_ID
            or cp["token_labels"] != TOKEN_LABELS or cp["model_config"]["architecture"] != V4):
        raise ValueError("Expected matching Disneyland v4 checkpoint and archive")
    rides = cp["rides"]
    validate_checkpoint_rides(rides)
    train, dates = split_dates(cp, data["days"], split)
    calendar = load_calendar(settings.DATASET, settings.PARK_ID, V4)

    def get_day(key):
        return with_schedule(modeling_day(data["days"][key]), calendar.get(key))

    def prepare(day):
        return grid(day, rides, settings.PARK_TIMEZONE)

    archive = [prepare(get_day(key)) for key in train]
    inputs = [r["name"] for r in rides], [row[0] for row in archive], np.stack([row[1] for row in archive])
    rules = RefinedRules(*inputs, HORIZON_MINUTES) if refined else WaitRules(*inputs)
    model = build_model(**cp["model_config"])
    model.load_state_dict(cp["model_state"])
    model.to(device).eval()
    results = {"minutes": {}, "exact": {}}
    if refined:
        results.update(previous_minutes={}, previous_exact={}, change_minutes={}, change_exact={})
    for start in range(0, len(dates), 4):
        keys = dates[start:start + 4]
        batch = [get_day(k) for k in keys]
        # Same query sizes as the saved Disneyland v4 comparison.
        baseline = forecast_days(model, batch, rides, device, 96, horizon_batch_size=24)
        for key, day, (forecasts, _) in zip(keys, batch, baseline, strict=True):
            schedule, tokens, slots, observed = prepare(day)
            for daily in results.values():
                daily[key] = {h: Counter() for h in HORIZON_MINUTES}
            for mode in ("minutes", "exact"):
                if refined:
                    old, pred = rules.compare_forecasts(schedule, tokens, HORIZON_MINUTES, exact=mode == "exact")
                else:
                    pred = rules.forecast(schedule, tokens, HORIZON_MINUTES, exact=mode == "exact")
                for h, origins, original, targets in forecasts:
                    keep = observed[origins] & observed[origins + h * 60 // TICK_SECONDS]
                    selected = slots[origins[keep].numpy()]
                    candidate = torch.from_numpy(pred[h][selected])
                    results[mode][key][h].update(score(original[keep], candidate, targets[keep]))
                    if refined:
                        previous = torch.from_numpy(old[h][selected])
                        results["previous_" + mode][key][h].update(score(original[keep], previous, targets[keep]))
                        results["change_" + mode][key][h].update(score(previous, candidate, targets[keep]))
        print(f"{split}: {min(start + 4, len(dates))}/{len(dates)}", flush=True)
    return {"park": settings.PARK, "original": cp["run_name"], "epoch": cp["epoch"],
            "reference_days": len(train), "rides": len(rides), "split": split, "dates": dates,
            "device": str(device), **{name: report(days) for name, days in results.items()}}


def main():
    settings = settings_for("disneyland", migrate=False)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path,
                        default=settings.CHECKPOINT.parent / "runs" / DEFAULT_RUN / "best.pt")
    parser.add_argument("--split", choices=("validation", "test", "future"), default="test")
    parser.add_argument("--device", choices=("cpu", "cuda", "auto"), default="auto")
    parser.add_argument("--refined", action="store_true", help="Compare both rule versions with v4 and each other")
    args = parser.parse_args()
    torch.set_num_threads(2)
    result = compare(args.checkpoint, args.split, select_device(args.device), refined=args.refined)
    folder = "wait-rules-v2" if args.refined else "wait-rules"
    path = settings.DATASET.parent / "experiments" / folder / f"{args.split}.json"
    write_report(path, result)
    for mode in ("minutes", "exact"):
        print(mode, result[mode]["primary"])


if __name__ == "__main__":
    main()
