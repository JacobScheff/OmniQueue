"""Expanding-window Disneyland baselines. Never activate, publish, or overwrite a run."""
import argparse
import hashlib
import json
import re
from pathlib import Path

import torch

from ml.data import load_dataset
from ml.events import V4
from ml.fit_spikes import fit
from ml.parks import settings_for
from ml.train import train


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def run_folder(settings, name):
    if not re.fullmatch(r"[A-Za-z0-9_-]+", name):
        raise ValueError("Use a simple local experiment name")
    return settings.DATASET.parent / "hybrid" / name


def folds(dates):
    """Last block selects the challenger. All these days are retrospective."""
    dates = sorted(dates)
    if len(dates) < 349 or len(set(dates)) != len(dates):
        raise ValueError("Need at least 349 unique complete operating days")
    for cut in range(180, 349, 42):
        yield dates[:cut-28], dates[cut-28:cut], dates[cut:cut+42 if cut < 348 else None]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=120)
    args = parser.parse_args()
    torch.set_num_threads(4)
    settings = settings_for("disneyland", migrate=False, DEVICE=args.device, SEED=args.seed,
                            CHRONOLOGICAL=True, MODEL_ARCHITECTURE=V4)
    data = load_dataset(settings.DATASET)
    if data["park_id"] != settings.PARK_ID:
        raise ValueError("Expected Disneyland")
    dates = sorted(k for k, day in data["days"].items() if len(day["timestamps"]) >= 2)
    folder = run_folder(settings, args.run)
    calendar = settings.DATASET.with_name("event-calendar.json")
    plan = dict(park=settings.PARK_ID, seed=args.seed, epochs=args.epochs, dates=dates,
                dataset=digest(settings.DATASET), calendar=digest(calendar) if calendar.exists() else None)
    manifest = folder / "folds.json"
    if manifest.exists():
        if json.loads(manifest.read_text()) != plan:
            raise ValueError("Archive or settings changed. Use a fresh run name.")
    else:
        folder.mkdir(parents=True, exist_ok=False)
        manifest.write_text(json.dumps(plan, indent=2))
    for i, (training, validation, evaluation) in enumerate(folds(dates)):
        target = folder / str(i)
        if (target / "complete.json").exists():
            continue
        target.mkdir()
        settings.TRAIN_SPLIT = len(training) / len(dates)
        settings.VAL_SPLIT = len(validation) / len(dates)
        settings.TEST_SPLIT = 1 - (len(training)+len(validation)) / len(dates)
        settings.CHECKPOINT = target / "v4.pt"
        settings.BATCH_SIZE, settings.EPOCHS = 16, args.epochs
        print(f"Fold {i}: predicting {evaluation[0]} to {evaluation[-1]}", flush=True)
        train(settings)
        settings.BATCH_SIZE, settings.EPOCHS = 8, 30
        head = fit(settings, settings.CHECKPOINT, target, False)
        settings.EPOCHS = 20
        joint = fit(settings, head, target, False, joint=True)
        (target / "complete.json").write_text(json.dumps(dict(checkpoint=digest(joint), dates=evaluation)))


if __name__ == "__main__":
    main()
