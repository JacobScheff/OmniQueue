"""Run the two-stage spike experiment against local park checkpoints only."""
import argparse
import json
from pathlib import Path

import torch

from ml.compare_spikes import compare_spikes
from ml.data import load_dataset
from ml.events import V4, event_slots, load_calendar
from ml.fit_events import schedule_model
from ml.fit_spikes import fit
from ml.model import build_model
from ml.parks import PARKS, settings_for
from ml.test import write_report
from ml.train import save_checkpoint


def load(path):
    return torch.load(path, weights_only=True, map_location="cpu")


def zero_schedule(settings, source, destination):
    """Represent an unscheduled v3 in v4 format. There are no schedule weights to learn."""
    original = load(source)
    archive = load_dataset(settings.DATASET)
    if (archive["park_id"] != settings.PARK_ID or original["park_id"] != settings.PARK_ID
            or load_calendar(settings.DATASET, settings.PARK_ID, V4)
            or any(event_slots(day, V4) for day in archive["days"].values())):
        raise ValueError("Only convert a matching park with no opening schedules")
    old = build_model(**original["model_config"]).eval()
    old.load_state_dict(original["model_state"])
    new, config = schedule_model(original, "cpu")
    new.eval()
    generator = torch.Generator().manual_seed(original["seed"])
    tokens = torch.randint(0, 60, (2, 16, len(original["rides"])), generator=generator)
    times = torch.randn(2, 16, 6, generator=generator)
    with torch.no_grad():
        def predictions(model):
            calendar = torch.nn.functional.pad(times, (0, model.calendar_width - 6))
            immediate, state = model(tokens, calendar)
            return (immediate.softmax(-1), model.horizon_logits(
                state, tokens[:, -1], calendar[:, :4], [3, 6, 12, 24]).softmax(-1))
        torch.testing.assert_close(predictions(old), predictions(new), atol=1e-5, rtol=1e-4)
    if destination.exists():
        raise FileExistsError(destination)
    save_checkpoint(dict(original, model_state=new.state_dict(), model_config=config,
                         run_name=f"{settings.PARK} v3 with zero schedule weights",
                         zero_schedule_source=source.as_posix()), destination)
    return destination


def local_baseline(settings, folder):
    root = settings.CHECKPOINT.parent
    paths = [p for p in (root / "runs").glob("*/best.pt")
             if load(p)["model_config"].get("architecture") == V4]
    sparse = folder.parents[1] / "schedule-v4-20261215" / settings.PARK / "sparse-v4.pt"
    if len(paths) == 1:
        return paths[0]
    if not paths and sparse.is_file():
        return sparse
    if not paths and settings.PARK in ("dollywood", "hersheypark"):
        active = json.loads((root / "active-model.json").read_text())["model_id"]
        source = root / "runs" / active.removeprefix("run-").removesuffix("-best") / "best.pt"
        return zero_schedule(settings, source, folder / "zero-schedule.pt")
    raise ValueError(f"Need one unambiguous v4 source for {settings.PARK}")


def train_park(park, run):
    settings = settings_for(park, migrate=False, DEVICE="cuda", BATCH_SIZE=8, EPOCHS=30)
    folder = settings.DATASET.parent / run
    folder.mkdir(exist_ok=False)
    baseline = local_baseline(settings, folder)
    head = fit(settings, baseline, folder, False)
    settings.EPOCHS = 20
    fit(settings, head, folder, False, joint=True)
    relative = baseline.resolve().relative_to(settings.ROOT.resolve())
    write_report(folder / "complete.json", {"park": park, "baseline": relative.as_posix()})


def evaluate_park(park, run, future=False):
    settings = settings_for(park, migrate=False, DEVICE="cuda", BATCH_SIZE=96, TEST_HORIZON_BATCH_SIZE=24)
    folder = settings.DATASET.parent / run
    info = json.loads((folder / "complete.json").read_text())
    if info["park"] != park:
        raise ValueError("Mismatched training record")
    source = settings.ROOT / info["baseline"]
    report = compare_spikes(settings, source, folder, joint=True, future=future, include_frozen=False)
    output = "joint-comparison-future.json" if future else "joint-comparison.json"
    write_report(folder / output, report)
    print(park, output, report["comparisons"]["v4-vs-joint"]["primary"], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("train", "test", "future"))
    parser.add_argument("parks", choices=PARKS, nargs="+")
    parser.add_argument("--run", default="spikes-v5")
    args = parser.parse_args()
    if not args.run.replace("-", "_").isidentifier():
        parser.error("Expected a local run name")
    torch.set_num_threads(4)
    for park in args.parks:
        print(args.action, park, flush=True)
        if args.action == "train":
            train_park(park, args.run)
        else:
            evaluate_park(park, args.run, args.action == "future")
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
