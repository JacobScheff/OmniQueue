"""Fit, select, and compare Disneyland correction arms on disjoint forward blocks."""
import argparse
from collections import Counter, defaultdict
import json

import numpy as np
import torch

from ml.availability import FORECAST_POLICY_VERSION, wait_quantiles
from ml.compare_waits import PRIMARY_MINUTES, summarize
from ml.data import OVERFLOW, WAIT_STEP
from ml.hybrid import ARMS, fit_shift, predict_shift, shift_distribution
from ml.hybrid_folds import digest, folds, run_folder
from ml.hybrid_routes import PARK
from ml.parks import settings_for


def read_folds(folder, draws):
    manifest = json.loads((folder / "folds.json").read_text())
    if manifest["park"] != PARK.id:
        raise ValueError("Expected Disneyland")
    records = []
    for i, (_, _, dates) in enumerate(folds(manifest["dates"])):
        directory = folder / str(i)
        item = torch.load(directory / f"replay-{draws}.pt", weights_only=True, map_location="cpu")
        meta = item["metadata"]
        if (meta["dates"] != dates or meta["archive"] != manifest["dataset"] or meta["draws"] != draws
                or meta["policy"] != FORECAST_POLICY_VERSION or meta["seed"] != manifest["seed"]
                or meta["checkpoint"] != digest(directory / "joint.pt")
                or (records and any(meta[k] != records[0]["metadata"][k] for k in
                                    ("graph", "old", "native", "code", "locations", "calendar")))):
            raise ValueError("Mismatched replay inputs")
        records.append(item)
    return records


def inputs(rows, arm):
    return torch.cat([rows[k] for k in ARMS[arm]], 1)


def fit_median_shift(x, p, target):
    """Emphasize CDF thresholds near 50%, where the app's displayed wait can change."""
    x = x.double()
    mass = p[:, :OVERFLOW].double()
    cdf = mass.cumsum(1)[:, :-1]
    # Overflow is held fixed, but still counts toward the conditional median.
    total = p[:, :OVERFLOW+1].double().sum(1, keepdim=True).clamp_min(1e-9)
    near = torch.exp(-.5 * ((cdf / total - .5) / .10).square())
    slope = .5 * (mass[:, 1:] + mass[:, :-1]) / total
    residual = cdf / total - (target[:, None] <= torch.arange(OVERFLOW-1)).double()
    w = (near * slope.square()).sum(1)
    rhs = (near * slope * residual).sum(1)
    scale = x.square().mean(0).sqrt().clamp_min(.05)
    z = x / scale
    gram = z.T @ (w[:, None] * z)
    gram.diagonal().add_(.003 * len(x))
    return (torch.linalg.solve(gram, z.T @ rhs) / scale).float()


def fit_arms(records):
    # The fourth block chooses shrinkage. Never look at the fifth during fitting.
    if len(records) != 4:
        raise ValueError("Need four forward training folds")
    train = {k: torch.cat([d["rows"][k] for d in records[:3]]) for k in records[0]["rows"]}
    val = records[3]["rows"]
    y = val["y"]
    all_p = torch.cat([train["p"], val["p"]])
    all_y = torch.cat([train["y"], y])
    result = {}
    for arm in ARMS:
        x, v = inputs(train, arm), inputs(val, arm)
        losses = []
        estimators = {"ordered": fit_shift, "median": fit_median_shift}
        for name, estimator in estimators.items():
            initial = estimator(x, train["p"], train["y"])
            for scale in (0., .25, .5, .75, 1.):
                prob = shift_distribution(val["p"], predict_shift(v, initial * scale))
                median = wait_quantiles(prob, (.5,)).flatten()
                losses.append((float((median-y).abs().double().mean() * WAIT_STEP), scale, name))
        loss, scale, name = min(losses)
        raw = estimators[name](torch.cat([x, v]), all_p, all_y)
        result[arm] = dict(weights=raw * scale, raw=raw, validation_mae=loss, scale=scale, estimator=name)
        print(f"{arm}: validation MAE {loss:.4f}, scale {scale}", flush=True)
    return result


def predict(rows, arm, weights):
    if arm == "baseline":
        return wait_quantiles(rows["p"])
    prob = shift_distribution(rows["p"], predict_shift(inputs(rows, arm), weights))
    if not torch.equal(prob[:, OVERFLOW:], rows["p"][:, OVERFLOW:]):
        raise ValueError("Status or overflow mass changed")
    if not torch.allclose(prob[:, :OVERFLOW].sum(1), rows["p"][:, :OVERFLOW].sum(1), atol=1e-6):
        raise ValueError("Numeric mass changed")
    return wait_quantiles(prob)


def paired_counts(baseline, candidate, target):
    """Only called on numeric examples retained by both arms."""
    before, after = (baseline - target) * WAIT_STEP, (candidate - target) * WAIT_STEP
    if (candidate >= OVERFLOW).any() or (baseline >= OVERFLOW).any():
        raise ValueError("Coverage changed")
    return Counter(absolute=int((after.abs()-before.abs()).sum()),
                   squared=int((after.square()-before.square()).sum()),
                   correct=int((after == 0).sum() - (before == 0).sum()),
                   signed=int((after-before).sum()), improved=int((after.abs() < before.abs()).sum()),
                   worsened=int((after.abs() > before.abs()).sum()), changed=int((after != before).sum()))


def adjust(original, left, right):
    counts = Counter(original)
    for side, delta in (("baseline", left), ("candidate", right)):
        for key in ("absolute", "shared_absolute", "shared_squared", "correct"):
            counts[side+"_"+key] += delta[key.removeprefix("shared_")]
    return counts


def interval_metrics(quantiles, y):
    errors = (y[:, None] - quantiles) * WAIT_STEP
    losses = torch.maximum(errors * torch.tensor([.1, .5, .9]), errors * torch.tensor([-.9, -.5, -.1]))
    return dict(pinball=losses.double().mean(0).tolist(),
                coverage=float(((errors[:, 0] >= 0) & (errors[:, 2] <= 0)).double().mean()),
                missed_high=int(((y >= 12) & (errors[:, 2] > 0)).sum()),
                signed_error=float((-errors[:, 1]).double().mean()),
                mae=float(errors[:, 1].abs().double().mean()))


def screen(results, arm, comparator=None):
    """Retrospective screening is necessary but never authorizes model activation."""
    report = results["arms"][arm]
    primary = report["primary"]
    baseline = primary["baseline"]
    failures = []
    if primary["mae_delta"] > -.005 * baseline["mae"] or primary["day_bootstrap_95"][1] >= 0:
        failures.append("overall MAE or confidence interval")
    if comparator:
        delta = results["incremental"][arm + "_vs_" + comparator]["primary"]
        if delta["mae_delta"] > -.0025 * delta["baseline"]["mae"] or delta["day_bootstrap_95"][1] >= 0:
            failures.append("incremental simulator benefit")
    if any(report["by_lead"][m]["mae_delta"] > .05 for m in PRIMARY_MINUTES):
        failures.append("individual lead regression")
    before, after = results["affected_baseline"], report["affected"]
    if after["pinball"][2] > before["pinball"][2] * 1.01 or after["coverage"] < before["coverage"] - .01:
        failures.append("p90 or interval coverage on affected rows")
    return dict(failed=failures, comparator=comparator, needs_forward_test=not failures)


def compare(record, fitted):
    rows = record["rows"]
    y = rows["y"]
    base = predict(rows, "baseline", None)
    groups = {(i, m): ((rows["day"] == i) & (rows["lead"] == m//5)).nonzero().flatten()
              for i in range(len(record["totals"])) for m in (15, 30)}
    deltas = {"baseline": defaultdict(Counter)}
    results = dict(dates=record["metadata"]["dates"], affected_numeric_pairs=len(y),
                   affected_baseline=interval_metrics(base, y), arms={}, incremental={})
    for arm, model in fitted.items():
        pred = predict(rows, arm, model["weights"])
        delta = defaultdict(Counter)
        for key, mask in groups.items():
            delta[key] = paired_counts(base[mask, 1], pred[mask, 1], y[mask])
        deltas[arm] = delta
        # Preserve the measured effect of forcing a correction even when validation
        # chooses zero. This diagnostic never participates in selection.
        raw = predict(rows, arm, model["raw"])
        results["arms"][arm] = dict(scale=model["scale"], validation_mae=model["validation_mae"],
                                    estimator=model["estimator"],
                                    full_strength=dict(paired_counts(base[:, 1], raw[:, 1], y)),
                                    changes=dict(paired_counts(base[:, 1], pred[:, 1], y)),
                                    affected=interval_metrics(pred, y))
        for name, index in (("ride", rows["ride"]), ("multiple", rows["multiple"])):
            results["arms"][arm][name] = {}
            for value in torch.unique(index).tolist():
                mask = index == value
                changes = paired_counts(base[mask, 1], pred[mask, 1], y[mask])
                results["arms"][arm][name][value] = dict(changes, pairs=int(mask.sum()))

    def paired(left, right):
        daily, leads = [], defaultdict(list)
        for i, day in enumerate(record["totals"]):
            total = Counter()
            for m, original in day.items():
                counts = adjust(original, deltas[left][i, m], deltas[right][i, m])
                leads[m].append(counts)
                if m in PRIMARY_MINUTES:
                    total.update(counts)
            daily.append(total)
        weekly = [sum(daily[i:i+7], Counter()) for i in range(0, len(daily), 7)]
        return dict(primary=summarize(daily), by_lead={m: summarize(v) for m, v in leads.items()},
                    week_interval=summarize(weekly).get("day_bootstrap_95"))

    for arm in fitted:
        results["arms"][arm].update(paired("baseline", arm))
    for left, right in (("legacy", "app"), ("legacy", "legacy_sim"), ("app", "app_sim"),
                        ("app", "app_mix"), ("app_sim", "app_sim_mix"),
                        ("app_sim", "app_sim_placebo"), ("legacy_sim", "app_sim")):
        results["incremental"][right + "_vs_" + left] = paired(left, right)
    simple = ("recalibration", "no_distance", "legacy", "app", "app_mix")
    comparator = min(simple, key=lambda name: fitted[name]["validation_mae"])
    for arm in (*simple, "legacy_sim", "app_sim", "app_sim_mix"):
        control = None
        if arm not in simple:
            control = comparator
            results["incremental"][arm + "_vs_" + comparator] = paired(comparator, arm)
        results["arms"][arm]["screen"] = screen(results, arm, control)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run")
    parser.add_argument("--draws", type=int, default=4, choices=(4, 8))
    args = parser.parse_args()
    torch.set_num_threads(4)
    folder = run_folder(settings_for("disneyland", migrate=False), args.run)
    records = read_folds(folder, args.draws)
    fitted = fit_arms(records[:4])
    last = records[-1]
    result = compare(last, fitted)
    result["inputs"] = [r["metadata"] for r in records]
    result["calibration"] = [r["calibration"] for r in records]
    result["status"] = "retrospective only"
    (folder / f"comparison-{args.draws}.json").write_text(json.dumps(result, indent=2, allow_nan=False))
    torch.save(dict(park=PARK.id, config=last["config"], rides=last["rides"], arms=fitted,
                    metadata=last["metadata"]), folder / f"corrections-{args.draws}.pt")
    for arm, scores in result["arms"].items():
        p = scores["primary"]
        print(f"{arm}: {p['baseline']['mae']:.6f} -> {p['candidate']['mae']:.6f}, "
              f"delta {60*p['mae_delta']:+.3f}s, 95% CI {np.round(np.array(p['day_bootstrap_95'])*60, 3)}")


if __name__ == "__main__":
    main()
