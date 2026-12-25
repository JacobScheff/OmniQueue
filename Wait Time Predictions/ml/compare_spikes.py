"""Local paired spike diagnostics on the source model's held-out operating days."""
import argparse
from collections import Counter
from itertools import combinations
from pathlib import Path

import torch

from ml.attractions import modeling_day
from ml.availability import decode_availability_sequence
from ml.compare_waits import PRIMARY_MINUTES, score_pairs, summarize as summarize_pairs
from ml.data import OVERFLOW, TOKEN_LABELS, WAIT_STEP, load_dataset
from ml.events import SPIKE, V4, load_calendar, with_schedule
from ml.model import build_model, select_device
from ml.parks import PARKS, settings_for
from ml.spikes import JUMP, WINDOWS, spike_targets
from ml.test import (HORIZON_MINUTES, _prepare_test_day, empty_transitions, forecast_days,
                     summarize_transitions, write_report)


def ranking(scores, actual):
    """Average precision with tied scores counted together, plus a fixed alert budget."""
    ordered, order = scores.sort(descending=True)
    hits = actual[order].float()
    n = max(1, int(.05 * len(hits)))
    ends = torch.ones_like(hits, dtype=torch.bool)
    ends[:-1] = ordered[:-1] != ordered[1:]
    cumulative = hits.cumsum(0)[ends]
    precision = cumulative / (ends.nonzero().flatten() + 1)
    positives = hits.sum().clamp_min(1)
    return dict(average_precision=float((precision * cumulative.diff(prepend=hits.new_zeros(1))).sum() / positives),
                precision_top5=float(hits[:n].mean()), recall_top5=float(hits[:n].sum() / positives))


def summarize(rows, names):
    result = {}
    for window, chunks in rows.items():
        if not chunks or not any(len(chunk) for chunk in chunks):
            continue
        data = torch.cat(chunks)
        event = data[:, 0].bool()
        stats = dict(windows=len(data), spikes=int(event.sum()))
        predictions = data[:, 4::4]
        matched = event & ((predictions >= 0) & (predictions < OVERFLOW)).all(1)
        stats["matched_spikes"] = int(matched.sum())
        for i, name in enumerate(names):
            wait, risk, peak, duration = data[:, 4 + 4*i:8 + 4*i].unbind(1)
            metrics = ranking(risk, event)
            if matched.any():
                metrics["window_end_mae"] = float((wait - data[:, 3])[matched].abs().mean() * WAIT_STEP)
            if i:
                metrics["brier"] = float((risk - event.float()).square().mean())
                if event.any():
                    metrics["peak_mae"] = float((peak - data[:, 1])[event].abs().mean())
                    metrics["duration_mae"] = float((duration - data[:, 2])[event].abs().mean())
            stats[name] = metrics
        result[window * 5] = stats
    return result


def evaluation_dates(source, days, future):
    splits = [source[key] for key in ("train_dates", "validation_dates", "test_dates")]
    used = sum(splits, [])
    if not all(splits) or len(used) != len(set(used)):
        raise ValueError("Expected nonempty, disjoint training, validation and test dates")
    if source["split"]["method"] == "chronological" and not (
            max(splits[0]) < min(splits[1]) and max(splits[1]) < min(splits[2])):
        raise ValueError("Chronological split is out of order")
    if future:
        selected = sorted(k for k in days if k > max(used) and len(days[k]["timestamps"]) >= 2)
        if not selected:
            raise ValueError("No later operating days in the local archive")
        return selected
    return sorted(splits[2])


def paired_forecasts(settings, models, days, rides, device):
    """Decode every five-minute step once per model, then compare at all normal leads."""
    pairs = list(combinations(models, 2))
    daily = {pair: [] for pair in pairs}
    totals = {name: empty_transitions() for name in models}
    for start in range(0, len(days), settings.TEST_DAY_BATCH_SIZE):
        batch = days[start:start + settings.TEST_DAY_BATCH_SIZE]
        outputs = {name: forecast_days(model, batch, rides, device, settings.BATCH_SIZE,
                                       horizon_batch_size=settings.TEST_HORIZON_BATCH_SIZE)
                   for name, model in models.items()}
        for index, day in enumerate(batch):
            observed = torch.tensor([str(t) not in day.get("interpolated_ticks", {}) for t in day["timestamps"]])
            for name, output in outputs.items():
                for event, counts in output[index][1].items():
                    for field, value in counts.items():
                        totals[name][event][field] += value
            for pair in pairs:
                scores = {m: Counter() for m in HORIZON_MINUTES}
                left, right = (outputs[name][index][0] for name in pair)
                for (m, idx, a, y), (n, other, b, target) in zip(left, right, strict=True):
                    if m != n or not torch.equal(idx, other) or not torch.equal(y, target):
                        raise ValueError("Unmatched forecast targets")
                    keep = observed[idx] & observed[idx + m // 5]
                    scores[m].update(score_pairs(a[keep], b[keep], y[keep]))
                daily[pair].append(scores)
        print(f"Compared {start + len(batch)}/{len(days)} days", flush=True)

    reports = {}
    for pair, records in daily.items():
        def pooled(leads):
            return summarize_pairs([sum((day[m] for m in leads), Counter()) for day in records])

        reports["-vs-".join(pair)] = {
            "primary": pooled(PRIMARY_MINUTES), "all": pooled(HORIZON_MINUTES),
            "horizons": {m: pooled([m]) for m in HORIZON_MINUTES},
        }
    return {"comparisons": reports, "transitions": {k: summarize_transitions(v) for k, v in totals.items()}}


@torch.inference_mode()
def compare_spikes(settings, baseline, folder, *, joint=False, future=False, include_frozen=True):
    device = select_device(settings.DEVICE)
    variant = "joint" if joint else "graph"
    paths = {"v4": baseline, "head": folder / "head.pt", variant: folder / f"{variant}.pt"}
    if not include_frozen:
        del paths["head"]
    models = {}
    epochs = {}
    source = torch.load(baseline, map_location="cpu", weights_only=True)
    if source["model_config"]["architecture"] != V4 or source["token_labels"] != TOKEN_LABELS:
        raise ValueError("Expected the original v4 checkpoint")
    for name, path in paths.items():
        cp = torch.load(path, map_location="cpu", weights_only=True)
        for field in ("rides", "park_id", "train_dates", "validation_dates", "test_dates", "token_labels"):
            if cp[field] != source[field]:
                raise ValueError(f"Unmatched {field}")
        if name != "v4" and (cp["model_config"]["architecture"] != SPIKE
                             or bool(cp["model_config"].get("graph")) != (name == "graph")
                             or bool(cp.get("joint")) != (name == "joint")):
            raise ValueError(f"Unexpected variant at {path}")
        model = build_model(**cp["model_config"])
        model.load_state_dict(cp["model_state"])
        models[name] = model.eval().to(device)
        epochs[name] = cp["epoch"]
    archive = load_dataset(settings.DATASET)
    if settings.PARK_ID != source["park_id"] or settings.PARK_ID != archive["park_id"]:
        raise ValueError("Mismatched parks")
    calendar = load_calendar(settings.DATASET, settings.PARK_ID, V4)
    rows = {w: [] for w in WINDOWS}
    dates = evaluation_dates(source, archive["days"], future)
    days = [with_schedule(modeling_day(archive["days"][key]), calendar.get(key)) for key in dates]
    for day in days:
        d = _prepare_test_day(day, source["rides"], V4)
        indices = [i for i in d["origins"] if d["remaining"][i] >= min(WINDOWS)]
        if not indices:
            continue
        idx = torch.tensor(indices)
        tokens, features = d["tokens"].to(device), d["features"].to(device)
        x = tokens[idx]
        leads = torch.arange(1, max(WINDOWS) + 1)
        future_indices = idx[:, None] + leads
        queries = features[(future_indices - 1).clamp_max(len(features)-1)]
        age_map = dict(zip(d["origins"], d["ages"], strict=True))
        ages = torch.stack([age_map[i] for i in indices]).to(device)
        outputs = {}
        for name, model in models.items():
            immediate, states = model(tokens[None, :-1], features[None], return_state_sequence=True)
            args = (states[:, 0, idx], x, queries, leads.to(device))
            if name == "v4":
                logits = model.horizon_logits(*args)
            else:
                logits, (risk, magnitude, minutes) = model.query(*args)
            logits[:, 0] = immediate[0, idx]
            probs = model.direct_probabilities(logits, ages, leads.to(device))
            decoded = decode_availability_sequence(probs, x)
            if name == "v4":
                # v4 provides marginals, not a joint probability of consecutive highs.
                tail = torch.arange(OVERFLOW, device=device) >= x[:, None, :, None] + JUMP
                p = (logits[..., :OVERFLOW].softmax(-1) * tail).sum(-1)
                score = torch.minimum(p[:, 1:], p[:, :-1]).cummax(1).values
                outputs[name] = (decoded, torch.cat((p[:, :1], score), 1), p * 0, p * 0)
            else:
                outputs[name] = (decoded, risk.sigmoid(), magnitude, minutes)
        for window in WINDOWS:
            pos = future_indices[:, :window].clamp_max(len(tokens) - 1)
            valid = (torch.tensor(d["remaining"])[idx] >= window) & d["observed"][idx]
            valid &= d["observed"][pos].all(1)
            y = tokens[pos].transpose(1, 2)
            numeric, event, peak, duration = spike_targets(x, y)
            keep = numeric & valid.to(device)[:, None]
            values = [event, peak, duration, y[..., -1]]
            for out in outputs.values():
                values.extend(v[:, window-1] for v in out)
            rows[window].append(torch.stack(values, -1)[keep].cpu())
    spikes = summarize(rows, ["v4_proxy", *list(paths)[1:]])
    if not joint:
        return spikes
    return dict(dates=dates, rides=len(source["rides"]), epochs=epochs, spikes=spikes,
                **paired_forecasts(settings, models, days, source["rides"], device))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--park", default="disneyland", choices=PARKS)
    parser.add_argument("--joint", action="store_true", help="Compare v4, frozen-trunk and joint models at every lead")
    parser.add_argument("--future", action="store_true", help="Use only dates after all checkpoint splits")
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    torch.set_num_threads(4)
    settings = settings_for(args.park, migrate=False, DEVICE=args.device,
                            BATCH_SIZE=96, TEST_HORIZON_BATCH_SIZE=24)
    result = compare_spikes(settings, args.baseline, args.folder, joint=args.joint, future=args.future)
    suffix = "-future" if args.future else ""
    name = "joint-comparison" if args.joint else "spike-metrics"
    write_report(args.folder / f"{name}{suffix}.json", result)
    print(result["comparisons"]["head-vs-joint"]["primary"] if args.joint else result)


if __name__ == "__main__":
    main()
