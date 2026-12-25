# Disneyland hybrid wait forecasts

**Keep the neural model in service.** In the 78-day Disneyland comparison, adding simulated arrivals with the app's walking routes increased mean absolute error (MAE) by 0.051 seconds per prediction. The interval includes zero. No variant met the proposed 0.5% improvement threshold, equivalent to 1.27 seconds here. The simulator also missed the separate 0.25% gain required over the best simpler validation model. Do not expand this experiment to other parks on these results.

## Results

The local run `disneyland-01` used 426 complete days through December 20, 2026, seed 42 and four simulation draws. The final 32-ride chronological joint v5 model trained on 320 days and used the next 28 for early stopping. Its comparison period ran October 2 through December 20, 2026. Of **1,490,098 matched numeric forecasts**, 266,006 were eligible for correction. Positive changes mean more error. Intervals are 95% paired day bootstrap intervals in seconds per forecast.

| Approach | MAE (minutes) | Change (seconds) | Interval (seconds) |
|---|---:|---:|---:|
| Neural baseline | 4.234389 | — | — |
| Recalibration only | 4.234171 | −0.013 | −0.038 to +0.012 |
| Fixed travel time | 4.233993 | −0.024 | −0.066 to +0.018 |
| Shuffled destinations | 4.234550 | +0.010 | −0.044 to +0.062 |
| Old routes without simulation | 4.233812 | −0.035 | −0.078 to +0.007 |
| App routes without simulation | 4.233970 | −0.025 | −0.072 to +0.020 |
| Old routes with simulation | 4.235131 | +0.044 | −0.028 to +0.115 |
| App routes with simulation | 4.235235 | +0.051 | −0.026 to +0.125 |
| App routes and demand mix without simulation | 4.234356 | −0.002 | −0.060 to +0.054 |
| App routes, simulation and demand mix | 4.235369 | +0.059 | −0.016 to +0.130 |
| App routes, simulation and shuffled mix | 4.235255 | +0.052 | −0.027 to +0.128 |

### Why correcting the bias did not improve MAE

On affected rows, the app-route simulator reduced average underprediction from 0.284 to 0.043 minutes. But the displayed median changed by a full five-minute bucket on 16,006 forecasts. **7,877 improved and 8,129 worsened.** MAE rose from 3.7612 to 3.7659 minutes on those eligible rows. The p90 quantile loss also rose by 1.91%, exceeding the 1% tolerance. The 15-minute MAE fell by 0.037 seconds per forecast, while the 30-minute MAE rose by 0.235 seconds. There was no correction at 60 or 120 minutes.

Adding simulation to app distances increased error by 0.076 seconds compared with app distances alone (interval +0.023 to +0.128). Switching the simulator from old to app distances changed error by +0.006 seconds (−0.008 to +0.021). The thrill/family contrast added +0.008 seconds (−0.005 to +0.022) to the app simulator. Although the mix model won on validation, there is no reliable evidence here that this proxy improves later forecasts.

### Robustness and limits

- With eight draws the app simulator still increased error by 0.042 seconds (−0.034 to +0.117). The app graph connected all 930 directed ride pairs. Swift distance parity remains unverified on Windows.
- A separate check used the locally active **36-ride** joint checkpoint, including the four railroad stations that lacked numeric training data in the chronological model. On the 10 complete dates after its split cutoff, December 10–20 excluding December 17, MAE was 4.137527 minutes versus 4.137394 with the app simulator. The difference was −0.008 seconds (−0.180 to +0.165) across 225,207 pairs. These dates overlap the main comparison. All five railroad IDs passed through unchanged.
- The app calibration selected 420 seconds of walk decay, 1,200 seconds of wait decay and 60% diversion in every fold. These are grid boundaries. They should not be read as measured preferences. The experiment tests a snapshot-based disruption response. It does not settle whether a fully calibrated all-day attendance model, different posted-wait measurement model or separately trained reopening response would help.
- A local CPU replay of 63 eligible October 2 origins with the app simulator and demand mix preserved the exact operating probabilities and unavailable statuses. Extra correction time was 6.5 ms median and 13.5 ms at the 95th percentile, excluding model and artifact loading.
- No production model was published or activated. A prospective 60-day test, multiple neural seeds and hosted CPU benchmarking remain outside this retrospective result. With no candidate clearing the initial screen, the appropriate stopping point is the existing neural forecast.

## How the experiment works

The [original plan](disneyland-hybrid-plan.md) identified recent ride outages as a promising source of error. This implementation tests that hypothesis locally. It never publishes, switches active models, writes to Firestore or changes route planning. The comparison is specific to Disneyland Park, Anaheim.

1. [Train five baselines](../ml/hybrid_folds.py) in time order. The first 180 complete days supply 152 training days and 28 validation days. Each subsequent fold adds 42 days to the available history. Fit v4, a frozen v5 spike head, then joint v5. Early stopping, attraction eligibility and outage hazards use the earlier dates appropriate to each fold. The first three 42-day blocks fit the correction, the fourth chooses the estimator and strength, and all four refit its weights. The fifth block is for comparison only. These historical days have already informed the feasibility work.
2. [Join by ride ID](../ml/hybrid_routes.py). Derive a directed walk matrix from the app's OSM ways with its pedestrian restrictions, entrance connectivity, snapping and endpoint connectors. Use nominal 1.4 m/s for both shortest-path matrices. The Python export uses a local approximation to MapKit distance. No live mapping requests or personal location data are used.
3. [Calibrate the simulator](../ml/hybrid_features.py). Learn shrunk hourly and weekday wait profiles, attraction weights and ordinary demand relative to capacity. On 24 evenly spaced earlier training days per fold, compare 12 combinations of distance sensitivity, wait sensitivity and diversion fraction using three common random draws. Minimize clipped 15-minute change error after removing the median movement across operating rides. This tunes the incremental response to an outage. It cannot identify real attendance or throughput.
4. [Generate paired scenarios](../../Park/docs/native-simulator.md#offline-disneyland-outage-forecasts). At an observed numeric-to-DOWN transition and the two following ticks if still DOWN, use the latest waits to initialize queues. Skip interpolations and session breaks. Redistribute the source backlog and incoming parties until a sampled repair. Treat other destinations as available according to the current observation. The native engine shares its ride parameters, party-size distribution, walking speed, evacuation interval and queue state with the existing simulator. It evolves only the affected parties. Integrate ordinary demand in both scenarios and record extra arrivals, parties en route, backlog and variation across seeds. An observed update replaces the previous snapshot. The original full-day simulation, its 15-hour clock and its routing wait estimate remain unchanged.
5. [Fit the correction](../ml/hybrid.py) to the network's out-of-sample probabilities. Compare a regularized linear approximation to ranked probability loss with a version emphasizing thresholds near the median. Select a multiplier of 0, 0.25, 0.5, 0.75 or 1 by validation MAE, favoring smaller changes on ties. Shift numeric mass at most one five-minute bucket. Keep overflow and availability probabilities fixed. Local replay interpolates the correction over leads 10–30 minutes. The standard evaluation measures it at 15 and 30. The five-minute and longer-than-30-minute forecasts are identical.
6. [Compare against controls](../ml/compare_hybrid.py). Recalibration uses the neural distribution, own wait and recent change, persistence, load, deviation from normal and outage count. Geographic variants add source wait, outage age, walk time and ride type. Fixed-distance and shuffled destinations test for a spurious map benefit. The optional mix feature compares recent thrill and family deviations with the destination and nearby disrupted rides excluded. A shuffled group assignment is its placebo. It never classifies visitors.

The correction runs only on currently operating mapped destinations. For each lead the evaluator preserves the full forecast catalog's denominators, including unaffected rides and unchanged times. Primary MAE pools numeric observed targets and numeric forecasts at 15, 30, 60 and 120 minutes. Disabled, unsupported and unchanged rows count toward the result. Interpolated origins and targets are excluded. The report includes 10,000 whole-day bootstrap draws, a seven-operating-day block check, subgroups, per-lead scores, numeric coverage and quantile diagnostics on affected rows. Intervals reflect day variation for one fitted seed. Trying multiple variants on the same dates makes these comparisons exploratory.

## Local reproduction

Run from `Wait Time Predictions` with the original local archive, opening calendar and attraction locations. Use one environment with the model requirements and a freshly built sibling `Park` extension. A C++17 toolchain is required. Verify which extension imported, especially if the machine has multiple editable installs.

```powershell
$python = '.venv/Scripts/python.exe'
uv pip install --python $python -r requirements-model.txt
uv pip install --python $python --no-deps -e ../Park
& $python -c "import _park_sim as s; print(s.__file__); assert hasattr(s, 'forecast_disruption')"
& $python -m ml.hybrid_folds dl-repeat --device cuda
& $python -m ml.hybrid_replay dl-repeat --device cuda
& $python -m ml.compare_hybrid dl-repeat
```

Use a fresh name per training run. Private artifacts live under `data/disneyland/hybrid/<run>/`. Each fold has a baseline checkpoint, completion manifest and cached replay. Completed folds can be reused with identical inputs. If a training fold stops mid-write, keep that folder for inspection and start a fresh run. Replay checks the archive, calendar, ordered catalog, model, graph, native binary, code and decoder versions. Use `--fold 0` through `--fold 4` to replay selected blocks. Pass `--draws 8` to both replay and comparison to run the larger ensemble.

```powershell
& $python -m ml.hybrid_shadow dl-repeat --arm app_sim_mix --day 2026-10-02 --start 08:30
& $python -m ml.hybrid_transfer dl-repeat path/to/other-disneyland-joint.pt --device cuda
& $python -m ml.hybrid_shadow dl-repeat --future --device cuda
```

The first command compares a single six-tick prefix forecast with the frozen neural model. Times are local and the start is the first forecast tick. It prints changed quantiles or a fallback reason. The second command checks another compatible catalog only on retrospective dates after all of that checkpoint's splits. It retains the original correction and uses the other model's training-only outage hazards. The last command requires 60 new complete collector days after the frozen cutoff. It uses the first 60 in order and writes a separate report once. No command activates a model.

The primary output is `comparison-4.json`. Its `arms` entries show the fitted strength, validation error, paired forecast metrics, full-strength diagnostic and screening results. `incremental` compares approaches directly. `corrections-4.pt` contains the matching configuration and fitted weights. The [test suite](../tests/test_hybrid.py) covers future masking, session boundaries, identity, fallback, group exclusions and sparse scoring. The [Swift parity test](../tests/test_hybrid_mapkit.py) requires macOS and the local coordinates. It checks all directed distances within five meters.
