"""Generate private, out-of-sample observations for the Disneyland hybrid comparison."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

import numpy as np
import torch

from ml.attractions import modeling_day
from ml.availability import FORECAST_POLICY_VERSION, wait_quantiles
from ml.compare_waits import PRIMARY_MINUTES, score_pairs
from ml.data import OVERFLOW, TOKEN_LABELS, load_dataset
from ml.events import SPIKE, load_calendar, with_schedule
from ml.hybrid import design, features
from ml.hybrid_features import calibrate, fit_profile, snapshots
from ml.hybrid_folds import digest, folds, run_folder
from ml.hybrid_routes import ASSET, OLD_MATRIX, PARK, catalog, export
from ml.model import build_model, select_device
from ml.parks import settings_for
from ml.test import HORIZON_MINUTES, forecast_days


def replay(model, days, dates, rides, device, config, horizons):
    """Collect only the rows that could change. Preserve full denominators by lead and day."""
    ids = config["ids"]
    positions = {r["id"]: i for i, r in enumerate(rides)}
    mapped = {i: positions[r] for i, r in enumerate(ids) if r in positions}
    sim_index = np.array(list(mapped))
    forecast_index = np.array(list(mapped.values()))
    blocks = defaultdict(list)
    totals = []
    for start in range(0, len(days), 4):
        batch = days[start:start+4]
        probabilities = {}

        def collect(rows, origins, first, p):
            for lead in (3, 6):
                if first <= lead < first + p.size(1):
                    for b, key in enumerate(zip(rows, origins)):
                        probabilities[key + (lead,)] = p[b, lead-first].clone()

        outputs = forecast_days(model, batch, rides, device, 96, horizon_batch_size=24,
                                horizons=horizons, probability_observer=collect)
        for j, (day, (predictions, _)) in enumerate(zip(batch, outputs)):
            key = dates[start+j]
            observed = torch.tensor([str(t) not in day.get("interpolated_ticks", {}) for t in day["timestamps"]])
            scores = {m: Counter() for m in horizons}
            relevant = defaultdict(dict)
            for m, origins, pred, target in predictions:
                lead = m // 5
                keep = observed[origins] & observed[origins + lead]
                scores[m].update(score_pairs(pred[keep], pred[keep], target[keep]))
                if m in (15, 30):
                    for t, a, y in zip(origins[keep].tolist(), pred[keep], target[keep]):
                        relevant[t][lead] = (a, y)
            totals.append(scores)
            for t, state in snapshots(key, day, rides, config["profile"], config["hazards"], ids):
                if t not in relevant:
                    continue
                parts = features(state, config["matrices"], config["parameters"], config["draws"])
                for lead, (a, y) in relevant[t].items():
                    mask = (state["wait"][sim_index] >= 0)
                    mask &= ((a >= 0) & (a < OVERFLOW) & (y >= 0) & (y < OVERFLOW)).numpy()[forecast_index]
                    if not mask.any():
                        continue
                    src, dst = sim_index[mask], forecast_index[mask]
                    p = probabilities[j, t, lead][dst]
                    if not torch.equal(wait_quantiles(p, (.5,)).flatten(), a[dst]):
                        raise ValueError("Median differs from production decoding")
                    for name, x in design(parts, lead, src, p.numpy()).items():
                        blocks[name].append(torch.from_numpy(x))
                    blocks["p"].append(p)
                    blocks["y"].append(y[dst])
                    blocks["ride"].append(torch.from_numpy(src))
                    blocks["day"].append(torch.full_like(y[dst], start+j))
                    blocks["lead"].append(torch.full_like(y[dst], lead))
                    blocks["multiple"].append(torch.full_like(y[dst], int(sum(state["prior"] >= 0) > 1)))
        print(f"Replayed {min(start+4, len(days))}/{len(days)} days", flush=True)
    if not blocks:
        raise ValueError("No observed numeric disruption examples")
    return {k: torch.cat(v) for k, v in blocks.items()}, totals


def validate(cp, training, validation, evaluation):
    if (cp["park_id"] != PARK.id or cp["token_labels"] != TOKEN_LABELS
            or cp["model_config"]["architecture"] != SPIKE or not cp.get("joint")
            or cp["split"]["method"] != "chronological" or cp["train_dates"] != training
            or cp["validation_dates"] != validation or cp["test_dates"][:len(evaluation)] != evaluation
            or not max(training) < min(validation) <= max(validation) < min(evaluation)):
        raise ValueError("Expected a matching chronological Disneyland joint checkpoint")


def main():
    import _park_sim
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--fold", type=int, choices=range(5), action="append")
    parser.add_argument("--draws", type=int, default=4, choices=(4, 8))
    args = parser.parse_args()
    torch.set_num_threads(4)
    settings = settings_for("disneyland", migrate=False)
    folder = run_folder(settings, args.run)
    plan = json.loads((folder / "folds.json").read_text())
    calendar_path = settings.DATASET.with_name("event-calendar.json")
    if (plan["park"] != PARK.id or plan["dataset"] != digest(settings.DATASET)
            or plan["calendar"] != (digest(calendar_path) if calendar_path.exists() else None)):
        raise ValueError("Training archive or calendar changed")
    device = select_device(args.device)
    data = load_dataset(settings.DATASET)
    if data["park_id"] != PARK.id:
        raise ValueError("Disneyland only")
    matrices = export(settings, data["eligible_ride_ids"])
    calendar = load_calendar(settings.DATASET, PARK.id, SPIKE)
    for i, (training, validation, evaluation) in enumerate(folds(plan["dates"])):
        if args.fold and i not in args.fold:
            continue
        directory = folder / str(i)
        checkpoint = directory / "joint.pt"
        complete = json.loads((directory / "complete.json").read_text())
        if complete["checkpoint"] != digest(checkpoint) or complete["dates"] != evaluation:
            raise ValueError("Checkpoint or assigned dates changed")
        metadata = dict(**complete, policy=FORECAST_POLICY_VERSION, draws=args.draws, seed=plan["seed"],
                        graph=digest(ASSET), old=digest(OLD_MATRIX), locations=digest(settings.LOCATIONS),
                        native=digest(_park_sim.__file__), archive=plan["dataset"], calendar=plan["calendar"],
                        code={name: digest(Path(__file__).with_name(name + ".py")) for name in
                              ("hybrid", "hybrid_features", "hybrid_routes", "hybrid_replay")})
        path = directory / f"replay-{args.draws}.pt"
        if path.exists():
            if torch.load(path, weights_only=True)["metadata"] != metadata:
                raise ValueError(f"Stale cache at {path}. Move aside before replay.")
            continue
        cp = torch.load(checkpoint, map_location="cpu", weights_only=True)
        validate(cp, training, validation, evaluation)
        rides = cp["rides"]
        model = build_model(**cp["model_config"])
        model.load_state_dict(cp["model_state"])
        model.eval().to(device)
        history = {k: data["days"][k] for k in training}
        profile = fit_profile(history, rides)
        hazards = cp["model_config"]["breakdown_hazards"]
        params, calibration = {}, {}
        for name, matrix in matrices.items():
            params[name], calibration[name] = calibrate(history, rides, profile, hazards, matrix)
            print(f"Fold {i} {name} calibration {params[name]}", flush=True)
        config = dict(profile=profile, matrices=matrices, parameters=params, hazards=hazards,
                      ids=catalog(), draws=args.draws)
        days = [with_schedule(modeling_day(data["days"][k]), calendar.get(k)) for k in evaluation]
        rows, totals = replay(model, days, evaluation, rides, device, config,
                              HORIZON_MINUTES if i == 4 else PRIMARY_MINUTES)
        serial = {**config, "profile": {k: v.tolist() for k, v in profile.items()},
                  "matrices": {k: v.tolist() for k, v in matrices.items()}}
        temp = path.with_suffix(".tmp")
        torch.save(dict(rows=rows, totals=[{m: dict(c) for m, c in d.items()} for d in totals],
                        config=serial, metadata=metadata, calibration=calibration,
                        rides=[r["id"] for r in rides]), temp)
        temp.replace(path)


if __name__ == "__main__":
    main()
