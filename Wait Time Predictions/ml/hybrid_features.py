"""Causal, Disneyland-only disruption features in the native simulator's ride order."""
from datetime import date

import numpy as np

from ml.data import DOWN, OVERFLOW, TICK_SECONDS, UNKNOWN, WAIT_STEP, align_day
from ml.hybrid_routes import catalog

N = 34
THRILL = [0, 2, 7, 10, 13, 28]
FAMILY = [3, 14, 15, 16, 17, 19, 21, 23]
GROUP = np.zeros(N)
GROUP[THRILL], GROUP[FAMILY] = 1, -1
NUMERIC = lambda x: (x >= 0) & (x < OVERFLOW)


def aligned(day, rides, ids):
    """Mask repairs, missing readings, and rides outside this checkpoint's catalog."""
    allowed = {r["id"] for r in rides}
    observed = [str(t) not in day.get("interpolated_ticks", {}) for t in day["timestamps"]]
    tokens = align_day(day, [{"id": i} for i in ids]).numpy()
    tokens[:, [i not in allowed for i in ids]] = UNKNOWN
    tokens[~np.array(observed)] = UNKNOWN
    return tokens


def fit_profile(days, rides):
    """Pool to ride means for sparse weekday/hour cells. Use training days only."""
    ids = catalog()
    counts, totals, drift = (np.zeros((8, 24, N)) for _ in range(3))
    changes = np.zeros_like(counts)
    for key, day in days.items():
        x = aligned(day, rides, ids)
        weekday = date.fromisoformat(key).weekday()
        hours = np.minimum(23, np.arange(len(x)) // 12)
        valid = NUMERIC(x)
        continuous = np.diff(day["timestamps"]) == TICK_SECONDS
        ok = valid[1:] & valid[:-1] & continuous[:, None]
        for w in (weekday, 7):
            np.add.at(totals[w], hours, np.where(valid, x * WAIT_STEP, 0))
            np.add.at(counts[w], hours, valid)
            np.add.at(drift[w], hours[:-1], np.where(ok, np.diff(x, axis=0), 0))
            np.add.at(changes[w], hours[:-1], ok)
    ride = totals[7].sum(0) / counts[7].sum(0).clip(min=1)
    hourly = (totals[7] + 36 * ride) / (counts[7] + 36)
    expected = (totals[:7] + 120 * hourly) / (counts[:7] + 120)
    load = 1 + drift[7] / (changes[7] + 36)
    attraction = np.clip((ride + 10) / 30, .35, 2.)
    return dict(expected=expected, load=load.clip(.5, 1.5), attraction=attraction)


def recent_sources(x):
    """At most one active queue evacuation per ride, onset up to two ticks ago."""
    prior, age = np.full(N, -1.), np.zeros(N, dtype=int)
    active = np.ones(N, dtype=bool)
    for lag in range(min(3, len(x)-1)):
        active &= x[-1-lag] == DOWN
        before = x[-2-lag]
        onset = active & NUMERIC(before)
        prior[onset] = before[onset] * WAIT_STEP
        age[onset] = lag
    return prior, age


def preference(residuals, exclude, group=GROUP):
    """Leave the destination out of a shrunken one-hour contrast."""
    if len(residuals) < 12:
        return np.zeros(N)
    window = residuals[-12:]
    n = np.isfinite(window).sum(0)
    mean = np.nansum(window, axis=0) / n.clip(min=1)
    def others(sign):
        valid = (n >= 6) & ~exclude & (group == sign)
        count = valid.sum() - valid.astype(int)
        values = np.where(valid, mean, 0)
        return count, (values.sum() - values) / count.clip(min=1)
    na, a = others(1)
    nb, b = others(-1)
    return np.where((na >= 3) & (nb >= 3), ((a - b) / 20).clip(-1, 1) * group, 0.)


def snapshots(key, day, rides, profile, hazards, ids):
    """Iterate forward only. No interpolation, no crossing a session boundary."""
    tokens = aligned(day, rides, ids)
    hours = np.minimum(23, np.arange(len(tokens)) // 12)
    expected = profile["expected"][date.fromisoformat(key).weekday(), hours]
    residual = np.where(NUMERIC(tokens), tokens * WAIT_STEP - expected, np.nan)
    positions = {r["id"]: i for i, r in enumerate(rides)}
    if hazards is None:
        raise ValueError("Expected training-only outage hazards")
    hz = np.zeros((N, len(hazards[0])))
    for j, entity in enumerate(ids):
        if entity in positions:
            hz[j] = hazards[positions[entity]]
    start = 0
    for t, stamp in enumerate(day["timestamps"]):
        if t and stamp - day["timestamps"][t-1] != TICK_SECONDS:
            start = t
        if t == start or not np.any(tokens[t] == DOWN):
            continue
        x = tokens[max(start, t-11):t+1]
        prior, age = recent_sources(x)
        available = NUMERIC(x[-1])
        if not (prior >= 0).any() or available.sum() < 6:
            continue
        wait = np.where(available, x[-1] * WAIT_STEP, -1)
        history = residual[max(start, t-11):t+1]
        common = np.median(history[-1, available])
        trend = np.where(available & NUMERIC(x[-2]), (x[-1] - x[-2]).clip(-3, 3), 0)
        load = (profile["load"][hours[t]] + .12 * trend).clip(.4, 1.6)
        hz_index = (age + np.arange(6)[:, None]).clip(max=hz.shape[1]-1)
        persistence = (x[::-1] == x[-1]).cumprod(axis=0).sum(0)
        yield t, dict(wait=wait, prior=prior, age=age, load=load, hazard=hz[np.arange(N), hz_index],
                      attraction=profile["attraction"], trend=trend, common=common,
                      deviation=np.nan_to_num(history[-1] - common), persistence=persistence,
                      history=history, exclude=(x == DOWN).any(0) | ~available,
                      seed=int(stamp) // TICK_SECONDS)


def simulated(state, walks, parameters, draws=4):
    import _park_sim
    snap = _park_sim.DisruptionSnapshot()
    snap.wait_sec = np.maximum(-1, state["wait"] * 60)
    snap.prior_sec = np.maximum(-1, state["prior"] * 60)
    snap.elapsed_sec = state["age"] * TICK_SECONDS
    snap.background = state["load"]
    snap.reopen_hazard = state["hazard"]
    snap.attraction = state["attraction"]
    snap.walk_sec = walks
    values = []
    for i in range(draws):
        result = _park_sim.forecast_disruption(snap, state["seed"] * 100 + i, *parameters)
        values.append([result.extra_wait_sec, result.arrivals, result.walking])
    values = np.asarray(values)
    mean = values.mean(0)
    return np.stack([mean[0] / 300, mean[1] / 20, mean[2] / 20, values[:, 0].std(0) / 300], axis=-1)


def exposure(state, walks):
    src = state["prior"] >= 0
    sec = walks[src]
    reachable = (sec >= 0) & (state["wait"] >= 0)
    proximity = np.where(reachable, np.exp(-sec / 240), 0)
    nearest = np.where(reachable, sec, np.inf).min(0)
    pressure = (1 + state["prior"][src, None] / 30) * proximity
    similar = (GROUP[src, None] == GROUP) & (GROUP != 0)
    return np.stack([proximity.sum(0), pressure.sum(0), (pressure * similar).sum(0),
                     (pressure * state["age"][src, None]).sum(0),
                     np.exp(-nearest / 120)], axis=-1)


def calibrate(days, rides, profile, hazards, walks):
    """Choose redistribution settings against changes relative to park-wide movement."""
    ids = catalog()
    observations = []
    keys = sorted(days)
    for k in np.linspace(0, len(keys)-1, min(24, len(keys)), dtype=int):
        key = keys[k]
        day = days[key]
        tokens = aligned(day, rides, ids)
        for t, state in snapshots(key, day, rides, profile, hazards, ids):
            if (t+3 >= len(tokens) or day["timestamps"][t+3]-day["timestamps"][t] != 900
                    or not ((state["prior"] >= 0) & (state["age"] == 0)).any()):
                continue
            keep = (state["wait"] >= 0) & NUMERIC(tokens[t+3])
            if keep.sum() < 10:
                continue
            change = tokens[t+3, keep] * WAIT_STEP - state["wait"][keep]
            observations.append((state, keep, change - np.median(change)))
    if not observations:
        raise ValueError("No observed outages for calibration")
    scores = []
    for walk in (120., 240., 420.):
        for wait in (1200., 3000.):
            for diversion in (.25, .6):
                params = (walk, wait, diversion)
                loss = []
                for state, keep, actual in observations:
                    effect = simulated(state, walks, params, draws=3)[2, keep, 0] * WAIT_STEP
                    loss.append(np.mean((effect - actual.clip(-15, 15)) ** 2))
                scores.append((float(np.mean(loss)), params))
    return min(scores)[1], dict(events=len(observations), scores=scores)
