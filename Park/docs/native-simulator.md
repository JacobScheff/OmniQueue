# Native C++ Simulator

**Modules:** `native/`, `_park_sim` (pybind11 extension)

## Overview

The discrete event simulator and heuristic router run in **C++17** and are exposed to Python via **`_park_sim`**. PyTorch / RL code stays in Python; call `run_day(seed)` for fast rollouts.

## Build (Windows, macOS, Linux)

```bash
pip install -e .
```

Requires a C++17 compiler:

- **Windows:** Visual Studio Build Tools with "Desktop development with C++"
- **macOS:** Xcode command line tools
- **Linux:** `g++` or `clang++`

Regenerate static graph data after editing `config.py` or the park graph:

```bash
python tools/export_native_data.py
pip install -e .
```

## Python Usage

```python
from simulator import run_day, record_day, native_backend_name

print(native_backend_name())  # "native" or "unavailable"
metrics = run_day(seed=42)
metrics = run_day(seed=42, backend="native")

# Full-day event log for the Pygame visualizer (see docs/visualization.md)
recording = record_day(seed=42, sample_interval_sec=60)
```

Environment variable: `OMNIQUEUE_BACKEND=auto|native`

The legacy Python DES (`backend="python"`) was removed; build the native extension to run simulations.

## Offline Disneyland outage forecasts

`_park_sim.forecast_disruption(snapshot, seed, walk_decay, wait_decay, diversion)` runs the
forecast experiment's two short queue scenarios. It leaves the full-day simulator,
PPO environments and heuristic router unchanged. Build the extension in the same
Python environment used by the [forecast experiment](../../Wait%20Time%20Predictions/reports/disneyland-hybrid.md).

`DisruptionSnapshot` uses the 34-ride order from `config.RIDES`. Supply the following arrays.

| Field | Units |
|---|---|
| `wait_sec`, `prior_sec` | Current wait and last numeric wait before a recent outage. Use −1 for unavailable destinations or absent disruptions respectively. |
| `elapsed_sec` | Seconds since each first DOWN reading |
| `background`, `attraction` | Offered demand as a fraction of guest service capacity, and a multiplier on ride popularity |
| `walk_sec` | Directed 34 × 34 nominal walk seconds, with −1 for missing routes |
| `reopen_hazard` | Six rows of conditional reopening probabilities by ride at successive five-minute ticks |

Walking and wait decay are in seconds. Diversion is the fraction of displaced parties
seeking another modeled ride. A seeded stream per source samples repairs, party sizes,
minimum member speed and destinations. Queue evacuation proceeds one party every four
seconds. The code integrates common demand in both branches and schedules only the extra
party arrivals. Each party adds its size divided by guests per second to the service
clock. Previously arrived parties are assumed to be in the observed backlog. Reset from
the latest observed state for every call. The caller limits forecasts to the continuous
operating session.

`DisruptionResult` contains six five-minute rows of cumulative extra arriving parties,
parties still walking and extra queue seconds. This is a conditional spillover estimate.
The full-day routing wait formula and its fixed 15-hour day do not enter this path.

## Benchmark

```bash
python benchmark.py --seed 42 --runs 5
python benchmark.py --seed 42 --runs 5 --backend native
```

Typical throughput is **~0.2s per full park day** (~50k guests) on modern hardware.

## RL / PyTorch Integration (Phase 2–3)

- `run_day(seed)` returns `DayMetrics` for throughput testing and behavioral cloning labels.
- `ParkEnv` exposes `reset` / `step` / `exchange_batch` for rollouts, plus **`reset_personal(seed, n_focals)`** / `personal_stats` for personal-planner PPO (N focals + heuristic crowd; batch results include `party_ids`).
- **Interactive / shadow play:** `ParkEnv.reset_play` + `play_advance` hybrid routing (focal human/heuristic/PPO, crowd heuristic or PPO), and `run_play_day` for heuristic crowd+focal with a custom focal profile. See `docs/interactive-play.md`.
- **Watch mid-day prefs:** `ParkEnv.play_update_focal_preferences` updates the focal guest’s preference weights / must-dos without resetting location or ride history; `play_focal_state` / `play_focal_ride_history` expose live focal status. See `docs/watch.md`.
- **Reward contract:** each routing step applies a **dense party-local urgency** cost on remaining must-dos / unfinished preference mass raised to `PPO_PREF_REWARD_EXP`, plus any **pending preference / must-do bonus** for the party being routed (earned at the previous `RideComplete`, `preference**EXP`-weighted, time-decayed and optionally × `party_size`). Episode end adds a normalized unfulfilled must-do penalty and leftover pending preference. Wait variance is **not** rewarded. See `docs/training.md`.

## Notes

- C++ uses `std::mt19937_64` for party spawn and routing randomness.
- Operating day is `DAY_SECONDS` (54,000). Soft close continues the timing wheel for up to `CLOSE_DRAIN_SEC` afterward so queued/on-ride parties can finish and exit.
- Spawn/router/PPO reward constants in `native/include/park_sim.hpp` must stay in sync with `config.py` manually until a shared export step exists.
