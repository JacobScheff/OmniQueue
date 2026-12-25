"""Local Disneyland hybrid. V4 decides availability and supplies the neural distribution."""
import numpy as np
import torch
from torch import nn

from ml.data import OVERFLOW, WAIT_STEP
from ml.wait_rules import age_of_reading, numeric


def rule_distribution(rules, levels, minutes, tokens, posted):
    """Map the empirical sign changes to absolute numeric wait buckets.

    Return zero mass when there is no supported history. Callers must then
    use the neural distribution alone.
    """
    changes = rules.changes[minutes]
    usable = numeric(tokens) & numeric(posted)
    ticks, rides = np.nonzero(usable)
    expected = rules._expected(levels, minutes // 5)
    current = tokens[usable]
    gap = expected[usable] / WAIT_STEP - current
    mass, supported = changes.distribution(rides, current, gap, levels.momentum[usable])
    mass[~supported] = 0
    mass /= mass.sum(1, keepdims=True).clip(1e-10)
    shifts = np.arange(-changes.radius, changes.radius + 1)
    buckets = (current[:, None] + shifts).clip(1, OVERFLOW - 1)
    result = np.zeros((*tokens.shape, OVERFLOW), dtype=np.float32)
    np.add.at(result, (ticks[:, None], rides[:, None], buckets), mass)
    return result, expected


class Mixer(nn.Module):
    """A small neural gate over two conditional wait CDFs, shared across rides."""
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(nn.Linear(30, 32), nn.SiLU(), nn.Linear(32, 16),
                                    nn.SiLU(), nn.Linear(16, 2))

    def forward(self, features, neural, rules):
        weight, tilt = self.layers(features).chunk(2, dim=-1)
        mixed = neural.lerp(rules, .85 * weight.sigmoid())
        # For |tilt| <= 1 this transform is increasing and fixes 0 and 1.
        return mixed + tilt.tanh() * mixed * (1 - mixed)


def fixed_weight(minutes):
    if minutes == 5:
        return 0.
    return .25 if minutes <= 30 else .42


def moments(p):
    bins = np.arange(p.shape[-1], dtype=np.float32)
    mean = (p * bins).sum(-1)
    variance = (p * bins**2).sum(-1) - mean**2
    return mean, np.sqrt(variance.clip(0))


class HybridDay:
    """Causal R2 signals. Tokens can be a live prefix or an entire replay grid."""
    def __init__(self, rules, calendar, tokens, leads):
        self.rules = rules
        self.calendar = calendar
        self.tokens = tokens
        self.age = age_of_reading(tokens)
        self.levels = rules._levels(calendar, tokens, rules.profile(calendar)[0])
        self.posted = rules.forecast(calendar, tokens, leads)

    def inputs(self, minutes, origins, probabilities):
        """Prepare tensors at selected grid indices. Never consumes targets."""
        historical, expected = rule_distribution(self.rules, self.levels, minutes,
                                                  self.tokens, self.posted[minutes])
        a = np.asarray(probabilities[..., :OVERFLOW], dtype=np.float32)
        if a.shape != (len(origins), self.tokens.shape[1], OVERFLOW):
            raise ValueError("Expected a neural distribution per origin and ride")
        a = a / a.sum(-1, keepdims=True).clip(1e-12)
        b = historical[origins]
        missing = b.sum(-1) == 0
        b[missing] = a[missing]
        mean, std = moments(a)
        other, spread = moments(b)
        current = self.tokens[origins]
        active = numeric(current)
        stay = np.take_along_axis(a, current.clip(0, OVERFLOW - 1)[..., None], axis=-1)[..., 0]
        age = self.age[origins]
        recovery = self.levels.recovery[origins]
        motion = self.levels.momentum[origins] - 3
        recent = self.levels.recent[origins]
        sustained = self.levels.sustained[origins]
        offset = self.levels.medium[origins]
        gap = expected[origins] / WAIT_STEP - mean
        origin = np.asarray(origins)[:, None]
        remaining = self.calendar.closing - origin - minutes // 5
        inputs = np.broadcast_arrays(
            np.log(minutes / 60), origin / 100 - 1, remaining / 100 - 1,
            np.maximum(0, 1 - remaining / 12), np.maximum(0, 1 - (origin - 12) / 24),
            age == 0, recent, sustained, offset, age.clip(0, 12) / 6 - 1,
            recovery / 10 - 1, motion / 3, active, np.where(active, stay, 0),
            mean / 6 - 1, std - 1, other - mean, spread - std, gap,
            np.where(active, current - mean, 0), abs(other - mean), a.max(-1), b.max(-1),
            abs(motion), abs(offset), np.maximum(0, 1 - age / 3), abs(gap),
            np.where(active, abs(current - mean), 0), recent - sustained, np.exp(-minutes / 25))
        features = np.stack(inputs, axis=-1).clip(-3, 3).astype(np.float32)
        return tuple(torch.from_numpy(x) for x in (features, a.cumsum(-1), b.cumsum(-1)))


def fit_mixers(samples, device, seed=42):
    """One pass per gate. Each excludes a different third of calibration days."""
    features, neural, rules, labels, day = samples
    gates = nn.ModuleList()
    torch.manual_seed(seed)
    thresholds = torch.arange(OVERFLOW, device=device)
    for fold in range(3):
        selected = torch.nonzero(day % 3 != fold).flatten()
        gate = Mixer().to(device)
        optimizer = torch.optim.AdamW(gate.parameters(), lr=.006)
        for batch in selected[torch.randperm(len(selected), device=device)].split(8192):
            estimate = gate(features[batch], neural[batch], rules[batch])
            observed = (thresholds >= labels[batch, None]).float()
            # Ranked probability score penalizes distant misses more.
            loss = (estimate - observed).square().sum(-1).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        gates.append(gate.eval().cpu())
    return gates


@torch.inference_mode()
def predict(gates, minutes, inputs, original):
    """Return the median, exact-bucket mode and fixed-weight control on CPU."""
    features, neural, rules = inputs
    fixed = neural.lerp(rules, fixed_weight(minutes))
    if minutes == 5:
        mixed = neural
    else:
        learned = torch.stack([gate(features, neural, rules) for gate in gates]).mean(0)
        mixed = fixed.lerp(learned, .5)
    valid = (original >= 0) & (original < OVERFLOW) & (neural[..., -1] > .99)
    def median(cdf):
        bucket = (cdf < .5).sum(-1).clamp_max(OVERFLOW - 1)
        return torch.where(valid, bucket, original)

    mode = torch.diff(mixed, dim=-1, prepend=torch.zeros_like(mixed[..., :1])).argmax(-1)
    return {"hybrid": original if minutes == 5 else median(mixed),
            "mode": torch.where(valid, mode, original),
            "fixed": original if minutes == 5 else median(fixed)}
