"""Check paired forecast gains across parks, with calendar weeks as independent units."""

import argparse
import json
from collections import Counter, defaultdict
from datetime import date
from pathlib import Path

import numpy as np


def weekly_check(daily, *, draws=200_000, seed=42):
    """Lower is better. Pool matched errors within ISO weeks before resampling."""
    weeks = defaultdict(Counter)
    for key, scores in daily.items():
        if scores["shared"]:
            weeks[date.fromisoformat(key).isocalendar()[:2]].update(scores)
    if not weeks:
        raise ValueError("No matched forecasts")
    pairs = np.array([week["shared"] for week in weeks.values()], dtype=np.int64)
    delta = np.array([week["candidate_shared_absolute"] - week["baseline_shared_absolute"]
                      for week in weeks.values()], dtype=np.int64)
    # A paired randomization swaps the two models' labels for whole weeks.
    # Tied weeks have no effect on this distribution.
    changed = delta[delta != 0]
    observed = delta.sum()
    rng = np.random.default_rng(seed)
    if len(changed) <= 16:
        sums = np.array([0], dtype=np.int64)
        for value in changed:
            sums = np.concatenate((sums + value, sums - value))
        p = float(np.mean(sums <= observed))
    else:
        extreme = 0
        for start in range(0, draws, 4096):
            signs = 2 * rng.integers(2, size=(min(draws - start, 4096), len(changed))) - 1
            extreme += int(np.count_nonzero(signs @ changed <= observed))
        p = (extreme + 1) / (draws + 1)

    # Resample the numerator and denominator together to preserve pair weighting.
    samples = np.empty(draws)
    for start in range(0, draws, 4096):
        chunk = samples[start:start + 4096]
        rows = rng.integers(len(pairs), size=(len(chunk), len(pairs)))
        chunk[:] = delta[rows].sum(1) / pairs[rows].sum(1)
    return {"weeks": len(weeks), "weeks_won": int((delta < 0).sum()),
            "weeks_lost": int((delta > 0).sum()), "mae_delta": float(observed / pairs.sum()),
            "upper_99": float(np.quantile(samples, .99)), "p_one_sided": p}


def holm_adjust(checks):
    """Control family-wise error across all compared parks, including losses."""
    largest = 0.
    for rank, result in enumerate(sorted(checks.values(), key=lambda row: row["p_one_sided"])):
        largest = max(largest, (len(checks) - rank) * result["p_one_sided"])
        result["p_holm"] = min(1., largest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reports", nargs="+", type=Path, help="One ml.compare_waits report per park")
    args = parser.parse_args()
    checks = {}
    for path in args.reports:
        report = json.loads(path.read_text(encoding="utf-8"))
        park = report["park"]
        if park in checks or sorted(report["daily"]) != sorted(report["dates"]):
            raise ValueError(f"Duplicate park or inconsistent daily scores for {park}")
        checks[park] = weekly_check(report["daily"])
    holm_adjust(checks)
    print(json.dumps(checks, indent=2))


if __name__ == "__main__":
    main()
