"""Paired evaluation of two checkpoints on their shared, held-out park days."""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from ml.attractions import modeling_day, validate_checkpoint_rides
from ml.data import CLOSED, OVERFLOW, TICK_SECONDS, TOKEN_LABELS, WAIT_STEP, load_dataset
from ml.model import build_model, select_device
from ml.events import SPIKE, V4, load_calendar, with_schedule
from ml.parks import PARKS, settings_for
from ml.test import HORIZON_MINUTES, forecast_days, write_report


PRIMARY_MINUTES = (15, 30, 60, 120)


def score_pairs(baseline, candidate, targets):
    """Keep forecast coverage separate from errors on identical numeric pairs."""
    numeric = (targets >= 0) & (targets < OVERFLOW)
    scored = (targets >= 0) & (targets <= CLOSED)
    shared = numeric & (baseline >= 0) & (baseline < OVERFLOW) & (candidate >= 0) & (candidate < OVERFLOW)
    counts = Counter(numeric=int(numeric.sum()), shared=int(shared.sum()), scored=int(scored.sum()))
    for name, predictions in (("baseline", baseline), ("candidate", candidate)):
        covered = numeric & (predictions >= 0) & (predictions < OVERFLOW)
        errors = (predictions - targets) * WAIT_STEP
        counts[name + "_covered"] = int(covered.sum())
        counts[name + "_absolute"] = int(errors[covered].abs().sum())
        counts[name + "_shared_absolute"] = int(errors[shared].abs().sum())
        counts[name + "_shared_squared"] = int(errors[shared].square().sum())
        counts[name + "_correct"] = int(((predictions == targets) & scored).sum())
    return counts


def summarize(days):
    """Pool errors by pair, resampling whole operating days for the MAE difference."""
    total = Counter()
    for day in days:
        total.update(day)
    n = total["shared"]
    result = {"shared_pairs": n, "numeric_targets": total["numeric"]}
    for name in ("baseline", "candidate"):
        result[name] = {
            "shared_mae": total[name + "_shared_absolute"] / n if n else None,
            "shared_rmse": (total[name + "_shared_squared"] / n) ** .5 if n else None,
            "mae": total[name + "_absolute"] / total[name + "_covered"] if total[name + "_covered"] else None,
            "coverage": total[name + "_covered"] / total["numeric"] if total["numeric"] else None,
            "token_accuracy": total[name + "_correct"] / total["scored"] if total["scored"] else None,
        }
    if n:
        pairs = np.array([day["shared"] for day in days])
        difference = np.array([day["candidate_shared_absolute"] - day["baseline_shared_absolute"]
                               for day in days])
        draws = np.random.default_rng(42).integers(len(days), size=(10000, len(days)))
        denominator = pairs[draws].sum(1)
        usable = denominator > 0
        samples = difference[draws].sum(1)[usable] / denominator[usable]
        result.update(mae_delta=float(difference.sum() / n),
                      day_bootstrap_95=np.quantile(samples, [.025, .975]).tolist(),
                      candidate_wins=int((difference < 0).sum()), baseline_wins=int((difference > 0).sum()),
                      days_with_pairs=int((pairs > 0).sum()))
    return result


def compare(settings, baseline, candidate, *, primary_only=False, common_holdout=False, future_dataset=None):
    horizons = PRIMARY_MINUTES if primary_only else HORIZON_MINUTES
    checkpoints = [torch.load(path, map_location="cpu", weights_only=True) for path in (baseline, candidate)]
    first, second = checkpoints
    for key in ("park_id", "rides"):
        if first[key] != second[key]:
            raise ValueError(f"Checkpoints differ on {key}")
    if any(cp["version"] != 1 or cp["token_labels"] != TOKEN_LABELS for cp in checkpoints):
        raise ValueError("Incompatible checkpoint version or tokens")
    last = []
    for cp in checkpoints:
        all_dates = cp["train_dates"] + cp["validation_dates"] + cp["test_dates"]
        if not cp["test_dates"] or len(set(all_dates)) != len(all_dates):
            raise ValueError("Need nonempty test dates and disjoint day splits")
        last.append(max(all_dates))
    if future_dataset:
        data = load_dataset(future_dataset)
        dates = sorted(data["days"])
        if not dates or dates[0] <= max(last):
            raise ValueError("Future days must follow both checkpoints' entire date ranges")
    else:
        if not common_holdout:
            for key in ("train_dates", "validation_dates", "test_dates"):
                if first[key] != second[key]:
                    raise ValueError(f"Checkpoints differ on {key}")
        dates = sorted(set(first["test_dates"]) & set(second["test_dates"]))
        if not dates:
            raise ValueError("No common held-out days")
        data = load_dataset(settings.DATASET)
    if data["park_id"] != first["park_id"] or first["park_id"] != settings.PARK_ID:
        raise ValueError("Dataset and both checkpoints must belong to the selected park")
    rides = first["rides"]
    validate_checkpoint_rides(rides)
    device = select_device(settings.DEVICE)
    models = []
    for cp in checkpoints:
        model = build_model(**cp["model_config"])
        model.load_state_dict(cp["model_state"])
        models.append(model.to(device).eval())
    calendar = load_calendar(future_dataset or settings.DATASET, first["park_id"], V4) if any(
        model.architecture in (V4, SPIKE) for model in models) else {}
    daily = {}
    for start in range(0, len(dates), settings.TEST_DAY_BATCH_SIZE):
        keys = dates[start:start + settings.TEST_DAY_BATCH_SIZE]
        days = [with_schedule(modeling_day(data["days"][key]), calendar.get(key)) for key in keys]
        outputs = [forecast_days(model, days, rides, device, settings.BATCH_SIZE, horizons=horizons,
                                 horizon_batch_size=settings.TEST_HORIZON_BATCH_SIZE) for model in models]
        for key, day, (left, _), (right, _) in zip(keys, days, *outputs, strict=True):
            scores = daily[key] = {m: Counter() for m in horizons}
            observed = torch.tensor([str(t) not in day.get("interpolated_ticks", {}) for t in day["timestamps"]])
            for (m, i, a, y), (other_m, j, b, other_y) in zip(left, right, strict=True):
                if m != other_m or not torch.equal(i, j) or not torch.equal(y, other_y):
                    raise ValueError("Unmatched forecast origins or targets")
                keep = observed[i] & observed[i + m * 60 // TICK_SECONDS]
                scores[m].update(score_pairs(a[keep], b[keep], y[keep]))
        print(f"Compared {len(daily)}/{len(dates)} days", flush=True)
    pooled = []
    for scores in daily.values():
        combined = Counter()
        for m in PRIMARY_MINUTES:
            combined.update(scores[m])
        pooled.append(combined)
    return {"park": settings.PARK, "rides": len(rides), "dates": dates,
            "models": [{"run": cp.get("run_name"), "epoch": cp["epoch"], "seed": cp["seed"],
                        "architecture": cp["model_config"].get("architecture", "park_gru_v1")} for cp in checkpoints],
            "primary_minutes": PRIMARY_MINUTES, "primary": summarize(pooled),
            "daily": dict(zip(dates, pooled, strict=True)),
            "horizons": {m: summarize([day[m] for day in daily.values()]) for m in horizons}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--park", choices=PARKS, default="disneyland")
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--primary-only", action="store_true", help="Evaluate only 15, 30, 60 and 120 minutes")
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--common-holdout", action="store_true", help="Use dates in both test sets")
    selection.add_argument("--future-dataset", type=Path, help="Score a separate dataset after both runs")
    args = parser.parse_args()
    settings = settings_for(args.park, migrate=False, DEVICE=args.device)
    report = compare(settings, args.baseline, args.candidate, primary_only=args.primary_only,
                     common_holdout=args.common_holdout, future_dataset=args.future_dataset)
    write_report(args.output, report)
    for name, group in [("Primary", report["primary"]), *report["horizons"].items()]:
        print(f"{name}: {group['shared_pairs']} pairs, MAE {group['baseline']['shared_mae']} -> "
              f"{group['candidate']['shared_mae']} min")


if __name__ == "__main__":
    main()
