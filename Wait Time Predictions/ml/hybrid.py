"""A bounded one-bucket correction to Disneyland's conditional wait distribution."""
import numpy as np
import torch

from ml.data import DOWN, OVERFLOW, WAIT_STEP
from ml.hybrid_features import GROUP, N, exposure, preference, simulated

# Every arm sees the same origins, targets, and neural forecasts.
ARMS = {
    "recalibration": ("base",),
    "no_distance": ("base", "fixed"),
    "shuffled": ("base", "shuffled"),
    "legacy": ("base", "legacy"),
    "app": ("base", "app"),
    "legacy_sim": ("base", "legacy", "legacy_sim"),
    "app_sim": ("base", "app", "app_sim"),
    "app_mix": ("base", "app", "mix"),
    "app_sim_mix": ("base", "app", "app_sim", "mix"),
    "app_sim_placebo": ("base", "app", "app_sim", "placebo"),
}


def features(state, matrices, parameters, draws, groups=None):
    """Return per-destination features. Index 0 is five minutes after the origin."""
    wanted = set(groups or set().union(*ARMS.values()))
    result = {}
    if "fixed" in wanted:
        result["fixed"] = exposure(state, np.full((N, N), 240.))
    if "shuffled" in wanted:
        permuted = np.random.default_rng(42).permutation(np.where(matrices["app"].diagonal() >= 0)[0])
        matrix = matrices["app"].copy()
        matrix[:, np.sort(permuted)] = matrix[:, permuted]
        result["shuffled"] = exposure(state, matrix)
    for name, matrix in matrices.items():
        if name in wanted:
            result[name] = exposure(state, matrix)
        if name + "_sim" in wanted:
            result[name + "_sim"] = simulated(state, matrix, parameters[name], draws)
    if {"mix", "placebo"} & wanted:
        near = np.any((matrices["app"][state["prior"] >= 0] >= 0)
                      & (matrices["app"][state["prior"] >= 0] <= 120), axis=0)
        for name, group in (("mix", GROUP), ("placebo", np.random.default_rng(42).permutation(GROUP))):
            result[name] = preference(state["history"], state["exclude"] | near, group)[:, None]
    result["base"] = np.column_stack([
        np.ones(N), state["wait"] / 60, state["trend"], state["persistence"] / 12,
        state["deviation"] / 20, np.full(N, state["common"] / 20),
        np.full(N, (state["prior"] >= 0).sum()), (state["wait"] == 0).astype(float)])
    return result


def design(parts, lead, indices, probabilities):
    """Common inputs plus a linear interaction with time to target."""
    p = probabilities[:, :OVERFLOW]
    p = p / p.sum(1, keepdims=True).clip(min=1e-8)
    mean = p @ np.arange(OVERFLOW, dtype=np.float32)
    sd = np.sqrt((p * (np.arange(OVERFLOW) - mean[:, None]) ** 2).sum(1))
    result = {}
    for name, values in parts.items():
        x = values[lead-1, indices] if values.ndim == 3 else values[indices]
        if name == "base":
            x = np.column_stack([x, mean / 12 - x[:, 1], sd / 5, p.max(1)])
        result[name] = np.column_stack([x, x * (lead-3) / 3]).astype(np.float32)
    return result


def shift_distribution(p, shift):
    """Move numeric mass by at most one bucket, leaving overflow and statuses untouched."""
    if p.shape[:-1] != shift.shape or p.shape[-1] < DOWN:
        raise ValueError("One shift per probability row required")
    amount = shift.to(device=p.device, dtype=p.dtype).clamp(-1, 1).unsqueeze(-1)
    out = p.clone()
    flow = amount.clamp_min(0) * p[..., :OVERFLOW-1] + amount.clamp_max(0) * p[..., 1:OVERFLOW]
    out[..., :OVERFLOW-1] -= flow
    out[..., 1:OVERFLOW] += flow
    return out


def fit_shift(x, p, target, penalty=.003):
    """Ridge fit to a linearization of the ranked probability score at zero shift.

    An upward move reduces CDF[k] by p[k], a downward move increases it by
    p[k+1]. Use their midpoint derivative, then validate the exact discrete median.
    """
    x = x.double()
    numeric = p[:, :OVERFLOW].double()
    numeric /= numeric.sum(1, keepdim=True).clamp_min(1e-9)
    slope = .5 * (numeric[:, 1:] + numeric[:, :-1])
    residual = numeric.cumsum(1)[:, :-1] - (target[:, None] <= torch.arange(OVERFLOW-1)).double()
    w = slope.square().sum(1)
    rhs = (slope * residual).sum(1)
    scale = x.square().mean(0).sqrt().clamp_min(.05)
    normalized = x / scale
    gram = normalized.T @ (w[:, None] * normalized)
    gram.diagonal().add_(penalty * len(x))
    return (torch.linalg.solve(gram, normalized.T @ rhs) / scale).float()


def predict_shift(x, weights):
    return (x @ weights).clamp(-1., 1.)


def corrected_marginals(probabilities, state, positions, matrices, parameters, draws, arm, weights):
    """Apply to one prefix, including intervening ticks. Identity on unsupported rows."""
    if state is None or len(probabilities) < 2:
        return probabilities
    parts = features(state, matrices, parameters, draws, ARMS[arm])
    indices = np.array([i for i in positions if state["wait"][i] >= 0], dtype=int)
    if not len(indices):
        return probabilities
    columns = [positions[i] for i in indices]
    result = probabilities.clone()
    for lead in range(2, min(len(result), 6)+1):
        p = probabilities[lead-1, columns].cpu()
        blocks = design(parts, lead, indices, p.numpy())
        x = torch.from_numpy(np.column_stack([blocks[k] for k in ARMS[arm]]))
        shift = predict_shift(x, weights)
        result[lead-1, columns] = shift_distribution(p, shift).to(result.device)
    return result
