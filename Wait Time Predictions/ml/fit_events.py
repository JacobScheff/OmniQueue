"""Add v4 schedule weights to a saved v3 model on its original day splits."""

import argparse
import math
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from ml.attractions import validate_checkpoint_rides
from ml.data import TOKEN_LABELS, load_dataset
from ml.events import EVENT_WIDTH, V4, load_calendar, with_schedule
from ml.model import build_model, select_device
from ml.parks import PARKS, settings_for
from ml.train import Days, collate_days, epoch, save_checkpoint


def schedule_model(source, device):
    """Insert zero columns in both projections. Only those columns receive gradients."""
    if source["model_config"].get("architecture") != "ride_horizon_v3":
        raise ValueError("Expected a ride_horizon_v3 source checkpoint")
    config = {**source["model_config"], "architecture": V4}
    model = build_model(**config)
    weights = source["model_state"].copy()
    projections = {"input.weight": 5, "horizon_query.0.weight": 3}
    for key, tail in projections.items():
        original = weights[key]
        zeros = original.new_zeros(original.size(0), EVENT_WIDTH)
        weights[key] = torch.cat((original[:, :-tail], zeros, original[:, -tail:]), dim=1)
    model.load_state_dict(weights)
    model.to(device).requires_grad_(False)
    for key, tail in projections.items():
        param = model.get_parameter(key).requires_grad_(True)
        mask = torch.zeros_like(param)
        mask[:, -tail-EVENT_WIDTH:-tail] = 1
        param.register_hook(lambda grad, mask=mask: grad * mask)
    return model, config


def fit_events(settings, baseline, *, patience=3):
    """Keep the park, ride order and every date assignment from the source."""
    if settings.CHECKPOINT.resolve() == Path(baseline).resolve():
        raise ValueError("Choose a separate v4 checkpoint path")
    if min(settings.BATCH_SIZE, settings.EPOCHS, patience) < 1:
        raise ValueError("Batch size, epochs and patience must be positive")
    source = torch.load(baseline, map_location="cpu", weights_only=True)
    data = load_dataset(settings.DATASET)
    if (source["version"] != 1 or source["token_labels"] != TOKEN_LABELS
            or source["park_id"] != settings.PARK_ID or data["park_id"] != settings.PARK_ID):
        raise ValueError("Checkpoint and dataset must match the selected park and token format")
    rides = source["rides"]
    validate_checkpoint_rides(rides)
    dates = source["train_dates"] + source["validation_dates"] + source["test_dates"]
    if not source["train_dates"] or not source["validation_dates"] or len(set(dates)) != len(dates):
        raise ValueError("Need disjoint day splits with training and validation days")
    if not set(dates) <= data["days"].keys():
        raise ValueError("Missing original dates in this park's dataset")
    calendar = load_calendar(settings.DATASET, settings.PARK_ID, V4)

    def loader(split):
        rows = [with_schedule(data["days"][key], calendar.get(key)) for key in source[split + "_dates"]]
        days = Days(rows, rides, settings.PARK_TIMEZONE, architecture=V4)
        if not days.scheduled_days:
            raise ValueError(f"No opening schedules in the {split} split")
        return DataLoader(days, batch_size=settings.BATCH_SIZE, collate_fn=collate_days, shuffle=split == "train")

    torch.manual_seed(source["seed"])
    training, validation = loader("train"), loader("validation")
    device = select_device(settings.DEVICE)
    model, config = schedule_model(source, device)
    # No weight decay. The frozen parts of the two projection matrices must stay identical.
    optimizer = torch.optim.Adam((p for p in model.parameters() if p.requires_grad), lr=settings.LEARNING_RATE)
    objective = source["objective"].copy()
    objective.pop("rollout_warmup_epochs", None)
    best, selected = math.inf, 0
    print(f"{training.dataset.scheduled_days}/{len(training.dataset)} training days with schedules", flush=True)
    for step in range(1, settings.EPOCHS + 1):
        train_metrics, val_metrics = {}, {}
        loss, accuracy = epoch(model, training, device, optimizer, metrics=train_metrics, **objective)
        score, val_accuracy = epoch(model, validation, device, metrics=val_metrics, **objective)
        if not math.isfinite(score) or not math.isfinite(loss):
            raise ValueError("Nonfinite training or validation objective")
        if score < best:
            best, selected = score, step
            checkpoint = {
                **source, "model_config": config, "model_state": model.state_dict(),
                "run_name": PARKS[settings.PARK].name + " v4 - Event schedules",
                "source_epoch": source["epoch"], "source_architecture": "ride_horizon_v3",
                "epoch": step, "best_epoch": step, "best_score": score,
                "selection": "validation_forecast_objective", "schedule_only_training": True,
                "scheduled_training_days": training.dataset.scheduled_days,
                "training_loss": loss, "training_accuracy": accuracy, "training_nll": train_metrics["nll"],
                "validation_loss": score, "validation_accuracy": val_accuracy,
                "validation_nll": val_metrics["nll"], "validation_horizon_loss": val_metrics["horizon_loss"],
            }
            checkpoint.pop("copied_from", None)
            settings.CHECKPOINT.parent.mkdir(parents=True, exist_ok=True)
            save_checkpoint(checkpoint, settings.CHECKPOINT)
        print(f"Epoch {step}: validation objective {score:.6f}, best {selected}", flush=True)
        if step - selected >= patience:
            break
    return selected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--park", required=True, choices=PARKS)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=6)
    args = parser.parse_args()
    settings = settings_for(args.park, migrate=False, CHECKPOINT=args.checkpoint, DEVICE=args.device,
                            EPOCHS=args.epochs, BATCH_SIZE=args.batch_size)
    fit_events(settings, args.baseline)


if __name__ == "__main__":
    main()
