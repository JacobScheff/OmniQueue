"""Explicit local-only replay and forward monitoring of a frozen Disneyland experiment."""
import argparse
import json
from pathlib import Path
import pickle
import time
import warnings

import numpy as np
import torch

from ml.attractions import modeling_day
from ml.availability import FORECAST_POLICY_VERSION
from ml.compare_hybrid import compare
from ml.data import TOKEN_LABELS, load_dataset
from ml.events import SPIKE, load_calendar, with_schedule
from ml.hybrid import ARMS, corrected_marginals
from ml.hybrid_features import snapshots
from ml.hybrid_folds import digest, run_folder
from ml.hybrid_replay import replay
from ml.hybrid_routes import PARK
from ml.model import build_model, select_device
from ml.parks import settings_for
from ml.run import prepare_prediction, predict_from
from ml.test import HORIZON_MINUTES


def load_bundle(path, checkpoint):
    bundle = torch.load(path, weights_only=True, map_location="cpu")
    if not isinstance(bundle, dict) or not isinstance(bundle.get("metadata"), dict):
        raise ValueError("Invalid correction bundle")
    meta = bundle["metadata"]
    if (bundle["park"] != PARK.id or meta["checkpoint"] != digest(checkpoint)
            or meta["policy"] != FORECAST_POLICY_VERSION):
        raise ValueError("Mismatched Disneyland checkpoint or forecast policy")
    if set(meta["code"]) != {"hybrid", "hybrid_features", "hybrid_routes", "hybrid_replay"}:
        raise ValueError("Incomplete feature manifest")
    for name, checksum in meta["code"].items():
        if digest(Path(__file__).with_name(name + ".py")) != checksum:
            raise ValueError("Hybrid feature code changed, regenerate the experiment")
    config = bundle["config"]
    if (len(config["ids"]) != 34 or len(set(config["ids"])) != 34 or
            config["draws"] not in (4, 8) or config["draws"] != meta["draws"]):
        raise ValueError("Invalid simulator mapping or draw count")
    for key in ("matrices", "profile"):
        config[key] = {name: np.asarray(value) for name, value in config[key].items()}
        if any(not np.isfinite(value).all() for value in config[key].values()):
            raise ValueError("Nonfinite hybrid configuration")
    return bundle


class ShadowCorrection:
    """Fail closed to neural-only forecasts if any optional input is unusable."""

    def __init__(self, bundle, arm, budget_ms=100.):
        self.bundle = bundle
        self.arm = arm
        self.budget_ms = budget_ms
        self.status = "unused"
        self.elapsed_ms = 0.

    def __call__(self, park, rides, key, history, probabilities):
        start = time.perf_counter()
        try:
            if park.id != PARK.id or self.bundle["park"] != park.id:
                raise ValueError("Wrong park")
            if [r["id"] for r in rides] != self.bundle["rides"]:
                raise ValueError("Different ride order")
            cfg = self.bundle["config"]
            if any(group.endswith("_sim") for group in ARMS[self.arm]):
                import _park_sim
                if digest(_park_sim.__file__) != self.bundle["metadata"]["native"]:
                    raise ValueError("Native simulator build changed")
            positions = {r["id"]: i for i, r in enumerate(rides)}
            mapped = {i: positions[r] for i, r in enumerate(cfg["ids"]) if r in positions}
            state = next((s for t, s in snapshots(key, history, rides, cfg["profile"], cfg["hazards"], cfg["ids"])
                          if t == len(history["timestamps"])-1), None)
            if state is None:
                self.status = "no recent observed disruption"
                return probabilities
            candidate = corrected_marginals(probabilities, state, mapped, cfg["matrices"], cfg["parameters"],
                                            cfg["draws"], self.arm, self.bundle["arms"][self.arm]["weights"])
            if not torch.isfinite(candidate).all() or (candidate < 0).any():
                raise ValueError("Invalid corrected probabilities")
            if (time.perf_counter()-start)*1000 > self.budget_ms:
                raise TimeoutError("Exceeded correction budget")
            self.status = "applied"
            return candidate
        except (ImportError, AttributeError, ValueError, KeyError, IndexError, TypeError, RuntimeError, OSError) as exc:
            self.status = f"neural fallback ({exc})"
            warnings.warn(self.status)
            return probabilities
        finally:
            self.elapsed_ms = (time.perf_counter()-start)*1000


def future(settings, bundle, folder):
    """Keep the original model, simulator and correction frozen. No reads outside the cache."""
    import _park_sim
    meta = bundle["metadata"]
    cp = torch.load(settings.CHECKPOINT, map_location="cpu", weights_only=True)
    data = load_dataset(settings.DATASET)
    if (data["park_id"] != PARK.id or cp["park_id"] != PARK.id or cp["token_labels"] != TOKEN_LABELS
            or [r["id"] for r in cp["rides"]] != bundle["rides"] or digest(_park_sim.__file__) != meta["native"]):
        raise ValueError("Incompatible forward replay inputs")
    cutoff = max(meta["dates"] + cp["train_dates"] + cp["validation_dates"] + cp["test_dates"])
    dates = sorted(k for k, d in data["days"].items() if k > cutoff and d.get("source") == "firestore")
    if len(dates) < 60:
        raise ValueError(f"Only {len(dates)}/60 new complete Firestore days after {cutoff}")
    dates = dates[:60]
    calendar = load_calendar(settings.DATASET, PARK.id, SPIKE)
    days = [with_schedule(modeling_day(data["days"][k]), calendar.get(k)) for k in dates]
    device = select_device(settings.DEVICE)
    model = build_model(**cp["model_config"])
    model.load_state_dict(cp["model_state"])
    rows, totals = replay(model.eval().to(device), days, dates, cp["rides"], device,
                          bundle["config"], HORIZON_MINUTES)
    result = compare(dict(metadata=dict(dates=dates), rows=rows, totals=totals), bundle["arms"])
    result["frozen_inputs"] = meta
    result["archive"] = digest(settings.DATASET)
    out = folder / f"forward-{meta['draws']}.json"
    with out.open("x", encoding="utf-8") as f:
        json.dump(result, f, indent=2, allow_nan=False)
    print(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run")
    parser.add_argument("--arm", choices=ARMS, default="app_sim")
    parser.add_argument("--draws", type=int, choices=(4, 8), default=4)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--future", action="store_true")
    parser.add_argument("--day")
    parser.add_argument("--start", help="Local time of first predicted tick")
    args = parser.parse_args()
    if not args.future and not (args.day and args.start):
        parser.error("Specify --day and --start or --future")
    torch.set_num_threads(4)
    settings = settings_for("disneyland", migrate=False, DEVICE=args.device, PREDICT_DAY=args.day,
                            PREDICT_START_TIME=args.start, STEPS=6)
    folder = run_folder(settings, args.run)
    settings.CHECKPOINT = folder / "4/joint.pt"
    path = folder / f"corrections-{args.draws}.pt"
    if args.future:
        future(settings, load_bundle(path, settings.CHECKPOINT), folder)
        return
    context = prepare_prediction(settings)
    try:
        correction = ShadowCorrection(load_bundle(path, settings.CHECKPOINT), args.arm)
    except (ValueError, TypeError, KeyError, RuntimeError, OSError, EOFError, pickle.UnpicklingError) as exc:
        print(f"Neural fallback: {exc}")
        predict_from(context, settings, print_output=True)
        return
    baseline = predict_from(context, settings)
    result = predict_from(context, settings, offline_correction=correction)
    print(f"{args.arm} {correction.status}, {correction.elapsed_ms:.1f} ms")
    for a, b in zip(baseline["snapshots"], result["snapshots"], strict=True):
        for original, changed in zip(a["rides"], b["rides"], strict=True):
            if original["wait_minutes"] != changed["wait_minutes"]:
                print(a["time"], original["name"], original["wait_minutes"], "->", changed["wait_minutes"])


if __name__ == "__main__":
    main()
