"""Fit a local mixer on the validation split, then replay the fixed hybrid."""
import argparse
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from ml.attractions import modeling_day, validate_checkpoint_rides
from ml.availability import decode_availability_sequence
from ml.compare_rules import DEFAULT_RUN, grid, report, score, split_dates
from ml.data import OVERFLOW, TICK_SECONDS, TOKEN_LABELS, align_day, load_dataset, time_features
from ml.events import V4, event_slots, load_calendar, with_schedule
from ml.hybrid import HybridDay, Mixer, fit_mixers, predict
from ml.model import build_model, select_device
from ml.parks import settings_for
from ml.test import HORIZON_MINUTES, forecast_days, write_report
from ml.wait_rules_v2 import RefinedRules


class Replay:
    def __init__(self, device):
        self.device = device
        settings = settings_for("disneyland", migrate=False)
        self.folder = settings.DATASET.parent / "experiments" / "hybrid"
        self.folder.mkdir(parents=True, exist_ok=True)
        self.timezone = settings.PARK_TIMEZONE
        data = load_dataset(settings.DATASET)
        self.days = data["days"]
        self.calendar = load_calendar(settings.DATASET, settings.PARK_ID, V4)
        path = settings.CHECKPOINT.parent / "runs" / DEFAULT_RUN / "best.pt"
        cp = torch.load(path, map_location="cpu", weights_only=True)
        if (cp["park_id"] != settings.PARK_ID or data["park_id"] != settings.PARK_ID
                or cp["token_labels"] != TOKEN_LABELS or cp["model_config"]["architecture"] != V4):
            raise ValueError("Expected matching Disneyland v4 checkpoint and archive")
        self.rides = cp["rides"]
        validate_checkpoint_rides(self.rides)
        self.train, self.calibration = split_dates(cp, self.days, "validation")
        self.test = split_dates(cp, self.days, "test")[1]
        self.future = sorted(k for k in self.days if k > max(self.train + self.calibration + self.test))
        self.metadata = {"run": DEFAULT_RUN, "epoch": cp["epoch"], "ride_ids": [r["id"] for r in self.rides],
                         "reference": self.train, "calibration": self.calibration, "version": 1}
        archive = [grid(self.day(key), self.rides, self.timezone) for key in self.train]
        self.rules = RefinedRules([r["name"] for r in self.rides], [r[0] for r in archive],
                                  np.stack([r[1] for r in archive]), HORIZON_MINUTES)
        self.model = build_model(**cp["model_config"])
        self.model.load_state_dict(cp["model_state"])
        self.model.to(device).eval().requires_grad_(False)

    def day(self, key):
        return with_schedule(modeling_day(self.days[key]), self.calendar.get(key))

    @torch.inference_mode()
    def forecast(self, gates, day, leads=HORIZON_MINUTES):
        """Forecast from an observed day prefix in archive format, in checkpoint ride order."""
        leads = tuple(leads)
        if not leads or not set(leads).issubset(HORIZON_MINUTES):
            raise ValueError("Choose one or more standard leads")
        times = day["timestamps"]
        if not times or str(times[-1]) in day.get("interpolated_ticks", {}):
            raise ValueError("The last tick must be observed")
        steps = max(leads) // 5
        future = [times[-1] + i * TICK_SECONDS for i in range(1, steps + 1)]
        if not set(future).issubset(day["expected_timestamps"]):
            raise ValueError("Requested leads cross an operating session boundary")
        schedule, tokens, slots, _ = grid(day, self.rides, self.timezone)
        history = align_day(day, self.rides).to(self.device)
        features = time_features(list(times[1:]) + future, self.timezone, events=event_slots(day, V4))
        probabilities = self.model.forecast_probabilities(
            history, torch.tensor(features, device=self.device, dtype=torch.float32),
            steps, history_timestamps=times).cpu()
        original = decode_availability_sequence(probabilities[None], history[-1:].cpu())[0]
        context = HybridDay(self.rules, schedule, tokens[:slots[-1] + 1], leads)
        result = {}
        for minutes in leads:
            i = minutes // 5 - 1
            inputs = context.inputs(minutes, slots[-1:], probabilities[i:i+1].numpy())
            forecasts = predict(gates, minutes, inputs, original[i:i+1])
            result[minutes] = {name: value[0] for name, value in forecasts.items()}
        return result

    def batches(self, dates, label):
        """Yield one day and horizon at a time, preserving the v4 evaluation mask."""
        for start in range(0, len(dates), 4):
            keys = dates[start:start + 4]
            batch = [self.day(key) for key in keys]
            raw = {}

            def capture(day, lead, origins, p):
                raw.setdefault((day, lead), []).append((origins, p))

            outputs = forecast_days(self.model, batch, self.rides, self.device, 96,
                                    horizon_batch_size=24, on_probabilities=capture)
            for row, (day, (forecasts, _)) in enumerate(zip(batch, outputs, strict=True)):
                schedule, tokens, slots, observed = grid(day, self.rides, self.timezone)
                context = HybridDay(self.rules, schedule, tokens, HORIZON_MINUTES)
                for minutes in HORIZON_MINUTES:
                    if (row, minutes) not in raw:
                        continue
                    captured, probs = [torch.cat(xs) for xs in zip(*raw.pop((row, minutes)))]
                    selected = [f[1:] for f in forecasts if f[0] == minutes]
                    origins, original, targets = [torch.cat(xs) for xs in zip(*selected)]
                    if not torch.equal(captured, origins):
                        raise ValueError("Neural distributions and replay origins differ")
                    keep = observed[origins] & observed[origins + minutes // 5]
                    indices = slots[origins[keep].numpy()]
                    inputs = context.inputs(minutes, indices, probs[keep].numpy())
                    posted = torch.from_numpy(context.posted[minutes][indices])
                    yield start + row, minutes, inputs, original[keep], posted, targets[keep]
            print(f"{label} {start + len(keys)}/{len(dates)}", flush=True)

    def fit(self):
        parts = []
        for day, _, inputs, original, _, y in self.batches(self.calibration, "calibration"):
            valid = (original >= 0) & (original < OVERFLOW) & (y >= 0) & (y < OVERFLOW)
            values = [x[valid] for x in inputs] + [y[valid], torch.full_like(y[valid], day)]
            parts.append(tuple(x.to(self.device) for x in values))
        samples = tuple(torch.cat(xs) for xs in zip(*parts))
        del parts
        gates = fit_mixers(samples, self.device)
        torch.save({"metadata": self.metadata, "weights": gates.state_dict()}, self.folder / "mixer.pt")
        return gates

    def load(self):
        saved = torch.load(self.folder / "mixer.pt", map_location="cpu", weights_only=True)
        if saved["metadata"] != self.metadata:
            raise ValueError("Rebuild mixer for this v4 reference archive")
        gates = torch.nn.ModuleList([Mixer() for _ in range(3)])
        gates.load_state_dict(saved["weights"])
        return gates.eval()

    def evaluate(self, gates, split):
        dates = {"test": self.test, "future": self.future}[split]
        if not dates:
            raise ValueError(f"No dates available for {split}")
        pairs = ("hybrid", "mode", "fixed", "against_rules", "against_neural_mode")
        results = {p: {d: {h: Counter() for h in HORIZON_MINUTES} for d in dates} for p in pairs}
        for j, h, inputs, original, rules, targets in self.batches(dates, split):
            forecasts = predict(gates, h, inputs, original)
            for name, output in forecasts.items():
                results[name][dates[j]][h].update(score(original, output, targets))
            results["against_rules"][dates[j]][h].update(score(rules, forecasts["hybrid"], targets))
            cdf = inputs[1]
            mode = torch.diff(cdf, dim=-1, prepend=torch.zeros_like(cdf[..., :1])).argmax(-1)
            neural_mode = torch.where((original >= 0) & (original < OVERFLOW), mode, original)
            results["against_neural_mode"][dates[j]][h].update(score(neural_mode, forecasts["mode"], targets))
        payload = {"park": "disneyland", **self.metadata, "split": split, "dates": dates,
                   **{key: report(rows) for key, rows in results.items()}}
        write_report(self.folder / f"{split}.json", payload)
        for key in pairs:
            print(key, payload[key]["all_leads"]["mae_delta"], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reuse", action="store_true", help="Load the local mixer instead of fitting it again")
    parser.add_argument("--split", choices=("test", "future", "both"), default="both")
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    args = parser.parse_args()
    torch.set_num_threads(2)
    replay = Replay(select_device(args.device))
    gates = replay.load() if args.reuse else replay.fit()
    for split in (("test", "future") if args.split == "both" else (args.split,)):
        replay.evaluate(gates, split)


if __name__ == "__main__":
    main()
