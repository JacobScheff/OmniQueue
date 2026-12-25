"""Fit local spike heads on the original v4 day assignments. No registry writes."""
import argparse
import math
from pathlib import Path

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from ml.attractions import validate_checkpoint_rides
from ml.data import TOKEN_LABELS, UNKNOWN, load_dataset
from ml.events import SPIKE, V4, load_calendar, with_schedule
from ml.model import build_model, select_device, token_loss
from ml.parks import PARKS, settings_for
from ml.spikes import WINDOWS, spike_targets
from ml.test import HORIZON_MINUTES
from ml.train import Days, collate_days, save_checkpoint

LEADS = tuple(m // 5 for m in HORIZON_MINUTES)


def masked_mean(loss, mask):
    return (loss * mask).sum() / mask.sum().clamp_min(1)


def batch_loss(model, batch, device, training, origins=24, *, joint=False):
    tokens, features, targets = (x.to(device) for x in batch)
    immediate, states = model(tokens, features, return_state_sequence=True)
    valid = (targets != UNKNOWN).any(-1)
    length = tokens.size(1)
    count = min(origins, length)
    if training:
        positions = torch.rand(valid.shape, device=device).masked_fill(~valid, -1).topk(count).indices
    else:
        # Fixed, evenly spaced validation origins for each operating day.
        ticks = torch.arange(length, device=device).expand_as(valid)
        last = ticks.masked_fill(~valid, 0).amax(-1)
        positions = (last[:, None] * torch.linspace(0, 1, count, device=device)).long()
    rows = torch.arange(len(tokens), device=device).repeat_interleave(count)
    starts = positions.flatten()
    leads = torch.tensor(LEADS, device=device)
    end = starts[:, None] + leads - 1
    indices = end.clamp_max(length - 1)
    gaps = F.pad((~valid).long().cumsum(1), (1, 0))
    continuous = (end < length) & (gaps[rows[:, None], indices + 1] == gaps[rows, starts, None])
    x = tokens[rows, starts]
    y = targets[rows[:, None], indices].masked_fill(~continuous.unsqueeze(-1), UNKNOWN)
    predictions, summaries = model.query(states[:, rows, starts], x, features[rows[:, None], indices], leads)
    predictions = torch.cat((immediate[rows, starts, None], predictions[:, 1:]), 1)
    wait_loss, _ = token_loss(predictions, y, predict_closed=True, ordinal_weight=2.)
    if joint:
        # Keep dense one-step supervision as the shared state starts to change.
        immediate_loss, _ = token_loss(immediate, targets, predict_closed=True, ordinal_weight=2.)
        wait_loss = wait_loss + .5 * immediate_loss
    aux = []
    for window in WINDOWS:
        j = LEADS.index(window)
        offsets = starts[:, None] + torch.arange(window, device=device)
        future = targets[rows[:, None], offsets.clamp_max(length - 1)].transpose(1, 2)
        observed, spike, peak, minutes = spike_targets(x, future)
        observed &= continuous[:, j, None]
        risk, magnitude, duration = (v[:, j] for v in summaries)
        bce = F.binary_cross_entropy_with_logits(risk, spike.float(), reduction="none")
        size = F.smooth_l1_loss(magnitude / 15, peak.float() / 15, reduction="none")
        time = F.smooth_l1_loss(duration / 15, minutes.float() / 15, reduction="none")
        aux.append(masked_mean(bce, observed) + .05 * masked_mean(size + time, observed & spike))
    return wait_loss, torch.stack(aux).mean()


def run_epoch(model, loader, device, optimizer=None, *, joint=False):
    total = torch.zeros(2, device=device)
    model.train(joint and optimizer is not None)
    with torch.set_grad_enabled(optimizer is not None):
        for batch in loader:
            wait, spike = batch_loss(model, batch, device, optimizer is not None, joint=joint)
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
                (wait + .5 * spike).backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
                optimizer.step()
            total += torch.stack((wait, spike)).detach() * len(batch[0])
    return (total / len(loader.dataset)).tolist()


def joint_optimizer(model):
    """Preserve the pretrained starting point with a smaller shared learning rate."""
    model.requires_grad_(True)
    trunk = [p for name, p in model.named_parameters() if not name.startswith("spike.")]
    return torch.optim.AdamW([{"params": trunk, "lr": 4e-5},
                              {"params": model.spike.parameters(), "lr": 5e-4}])


def fit(settings, baseline, folder, graph, patience=5, *, joint=False):
    source = torch.load(baseline, map_location="cpu", weights_only=True)
    data = load_dataset(settings.DATASET)
    if (source["model_config"]["architecture"] != (SPIKE if joint else V4) or source["version"] != 1
            or source["token_labels"] != TOKEN_LABELS or source["park_id"] != settings.PARK_ID
            or data["park_id"] != settings.PARK_ID):
        raise ValueError("Need a matching source checkpoint and archive")
    if joint and (graph or source["model_config"].get("graph") or source.get("joint")):
        raise ValueError("Joint fine-tuning starts from a standalone frozen-trunk head")
    if settings.EPOCHS < 1 or patience < 1:
        raise ValueError("Epochs and patience must be positive")
    validate_checkpoint_rides(source["rides"])
    dates = source["train_dates"] + source["validation_dates"] + source["test_dates"]
    if (not source["train_dates"] or not source["validation_dates"] or len(set(dates)) != len(dates)
            or not set(dates) <= data["days"].keys()):
        raise ValueError("Need original, disjoint day assignments")
    calendar = load_calendar(settings.DATASET, settings.PARK_ID, V4)

    def loader(split):
        days = [with_schedule(data["days"][k], calendar.get(k)) for k in source[split + "_dates"]]
        dataset = Days(days, source["rides"], settings.PARK_TIMEZONE, architecture=V4)
        return DataLoader(dataset, batch_size=settings.BATCH_SIZE, shuffle=split == "train",
                          collate_fn=collate_days)

    torch.manual_seed(source["seed"])
    train, val = loader("train"), loader("validation")
    device = select_device(settings.DEVICE)
    config = dict(source["model_config"], architecture=SPIKE, graph=graph)
    model = build_model(**config)
    missing, extra = model.load_state_dict(source["model_state"], strict=joint)
    if extra or any(not name.startswith("spike.") for name in missing):
        raise ValueError("Incompatible v4 weights")
    model.to(device)
    optimizer = joint_optimizer(model) if joint else torch.optim.AdamW(model.spike.parameters(), lr=.002)
    name = "joint" if joint else ("graph" if graph else "head")
    path = folder / f"{name}.pt"
    if path.resolve() == Path(baseline).resolve() or path.exists():
        raise ValueError(f"Choose a new output folder. Existing checkpoint at {path}")
    folder.mkdir(parents=True, exist_ok=True)
    best, selected = math.inf, 0
    for epoch in range(1, settings.EPOCHS + 1):
        train_wait, train_aux = run_epoch(model, train, device, optimizer, joint=joint)
        wait, aux = run_epoch(model, val, device, joint=joint)
        score = wait + .5 * aux
        if not math.isfinite(score + train_wait + train_aux):
            raise ValueError("Nonfinite objective")
        if score < best:
            best, selected = score, epoch
            cp = {key: source[key] for key in ("version", "park_id", "timezone", "token_labels", "rides",
                  "split", "seed", "train_dates", "validation_dates", "test_dates", "history")}
            cp.update(model_config=config, model_state=model.state_dict(), epoch=epoch, best_epoch=epoch,
                      run_name=f"{settings.PARK} local spike {name}", source_epoch=source["epoch"],
                      source_run=source.get("run_name"), training_loss=train_wait + .5 * train_aux,
                      validation_loss=score, validation_wait=wait, validation_aux=aux,
                      selection="validation_wait_plus_half_spike", best_score=score,
                      joint=joint, immediate_weight=.5 if joint else 0.,
                      learning_rates=[g["lr"] for g in optimizer.param_groups])
            save_checkpoint(cp, path)
        print(f"{name} {epoch:2} train {train_wait:.6f}/{train_aux:.6f} "
              f"val {wait:.6f}/{aux:.6f} best {selected}", flush=True)
        if epoch - selected >= patience:
            break
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("--park", default="disneyland", choices=PARKS)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--run", default="spikes-v5")
    parser.add_argument("--variant", choices=("head", "graph", "both", "joint"), default="both",
                        help="For joint, pass a trained head.pt as the source checkpoint")
    args = parser.parse_args()
    if not args.run.isidentifier() and not args.run.replace("-", "_").isidentifier():
        parser.error("Use a local run name with letters, digits, underscores or hyphens")
    settings = settings_for(args.park, migrate=False, DEVICE=args.device, EPOCHS=args.epochs, BATCH_SIZE=8)
    torch.set_num_threads(4)
    for variant in (("head", "graph") if args.variant == "both" else (args.variant,)):
        fit(settings, args.baseline, settings.DATASET.parent / args.run, variant == "graph",
            joint=variant == "joint")


if __name__ == "__main__":
    main()
