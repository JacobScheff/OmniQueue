"""Compatibility check on later days of a second Disneyland joint model, with frozen corrections."""
import argparse
import json
from pathlib import Path

import torch

from ml.attractions import modeling_day
from ml.compare_hybrid import compare
from ml.data import TOKEN_LABELS, load_dataset
from ml.events import SPIKE, load_calendar, with_schedule
from ml.hybrid_folds import digest, run_folder
from ml.hybrid_replay import replay
from ml.hybrid_routes import PARK
from ml.hybrid_shadow import load_bundle
from ml.model import build_model, select_device
from ml.parks import settings_for
from ml.test import HORIZON_MINUTES


def main():
    import _park_sim
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run")
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    torch.set_num_threads(4)
    settings = settings_for("disneyland", migrate=False)
    folder = run_folder(settings, args.run)
    bundle = load_bundle(folder / "corrections-4.pt", folder / "4/joint.pt")
    metadata = bundle["metadata"]
    cp = torch.load(args.checkpoint, weights_only=True, map_location="cpu")
    if (cp["park_id"] != PARK.id or cp["token_labels"] != TOKEN_LABELS or not cp.get("joint")
            or cp["model_config"]["architecture"] != SPIKE or metadata["native"] != digest(_park_sim.__file__)):
        raise ValueError("Need a compatible Disneyland joint model and simulator")
    archive = load_dataset(settings.DATASET)
    if archive["park_id"] != PARK.id or digest(settings.DATASET) != metadata["archive"]:
        raise ValueError("Use the original experiment archive")
    cutoff = max(cp["train_dates"] + cp["validation_dates"] + cp["test_dates"])
    dates = [k for k in metadata["dates"] if k > cutoff]
    if not dates:
        raise ValueError("No post-checkpoint days inside the retrospective evaluation period")
    config = bundle["config"]
    ids = [r["id"] for r in cp["rides"]]
    if not set(bundle["rides"]).issubset(ids) or (set(ids) - set(bundle["rides"])) & set(config["ids"]):
        raise ValueError("Only unsupported extra rides may be passed through unchanged")
    config["hazards"] = cp["model_config"]["breakdown_hazards"]
    calendar = load_calendar(settings.DATASET, PARK.id, SPIKE)
    days = [with_schedule(modeling_day(archive["days"][k]), calendar.get(k)) for k in dates]
    device = select_device(args.device)
    model = build_model(**cp["model_config"])
    model.load_state_dict(cp["model_state"])
    rows, totals = replay(model.eval().to(device), days, dates, cp["rides"], device, config, HORIZON_MINUTES)
    result = compare(dict(metadata=dict(dates=dates), rows=rows, totals=totals), bundle["arms"])
    result.update(status="retrospective transfer only", rides=ids, checkpoint=digest(args.checkpoint))
    path = folder / f"transfer-{result['checkpoint'][:12]}.json"
    path.write_text(json.dumps(result, indent=2, allow_nan=False))
    print(path)


if __name__ == "__main__":
    main()
