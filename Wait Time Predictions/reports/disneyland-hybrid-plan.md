# Disneyland hybrid wait forecasts

This document records the original proposal. See the [implementation and results](disneyland-hybrid.md) for the actual experiment and its limits.

**Recommendation — run a small offline experiment first.** Keep the neural network responsible for the forecast. Test whether a ride going down creates a predictable wave of arrivals at nearby alternatives. Start with a cheap correction based on observed outages and walking time. Then give the old simulator a specific job, estimating **how many extra parties reach each ride and when**. Keep it only if it beats the cheaper correction on later days.

The target is the **posted standby wait** seen by a guest using the app. The archive cannot identify actual time spent in line, guest counts, individual routes, or the percentage of visitors who prefer thrill rides. A better fit to past wait curves alone will not establish a forecasting gain.

This is a feasibility study and implementation plan for Disneyland Park in Anaheim. No forecast model, app, simulator behavior, or publication has changed. California Adventure and all other parks stay out of the experiment.

## What the local evidence says

The audit used repository revision `837086d`, the local Disneyland archive through December 20, 2026, and the locally built Windows simulator. These are retrospective checks. **No hybrid was trained or scored.**

| Question | Evidence | Decision |
|---|---|---|
| Is there enough history? | 426 complete operating days from October 19, 2025 through December 20, 2026. Of those, 395 are labeled historical, 30 Firestore and one unlabeled. Only 152 have exactly 180 five-minute slots, the simulator's 15-hour day. | Enough to test a small number of shared parameters. Use the actual operating schedule and confirm on fresh live-source days. |
| Do the rides line up? | [Known entity IDs](../../Park/companion/server/ride_map.py) match 31 of 34 simulator rides to 31 of 36 eligible forecast IDs. Canoes, Tiki Room and Columbia are excluded from forecasting. The general railroad entry and four stations lack simulator counterparts. | Score the entire forecast catalog. Pass railroad predictions through unchanged. Allow unmodeled attractions and breaks to absorb demand. |
| Can the app routes be used? | All 930 directed trips between the 31 matched rides connected on the bundled app network. Estimated median absolute change from the existing shortest walk was 40 seconds, 90th percentile 94 seconds, maximum 161 seconds. | Compare both matrices. Replacing the map alone is unlikely to solve the largest errors. |
| Can the raw simulator predict waits? | In five uncalibrated simulations, the pooled median was 9.1 minutes and the 90th percentile 61.0. The corresponding historical values were 20 and 45. Space Mountain's simulated median was 2.2 minutes versus 50 historically. | Directly averaging the two forecasts is a poor starting point. Calibrate service and demand first and extract changes from paired scenarios. |
| Is there a measurable gap in the network? | On the chronological replay, nearby rides tended to have higher observed waits relative to forecast just after another ride went DOWN. The pattern was strongest at 15–30 minutes. | Test short-lived spillover first. Avoid adding a constant to every nearby wait. |

### A closer look at outages

I replayed the local chronological joint `ride_spike_v5` checkpoint on its existing 62 test days, October 8 through December 9, 2026. It covers 32 rides because the four stations lacked numeric training observations. Its own numeric predictions had **4.248 minutes MAE** over 1,181,258 observations at the four main leads. The [previous joint study](disneyland-joint-spikes.md) reports a slightly different value on the intersection of three models' numeric predictions. The local active model is a separate 36-ride joint v5 trained on a random split. The published iOS version was not checked.

For each observed change from a numeric wait to DOWN, I compared the five nearest other matched rides by app walking distance with the remaining 25. Signed error here is **actual minus predicted**. Positive values mean the model underestimated waits.

| Lead from first DOWN reading | Eligible transitions | Near mean error | Farther mean error | Near minus farther, 95% interval (minutes) |
|---|---:|---:|---:|---:|
| 15 min | 1,865 | +0.60 | −0.08 | +0.68 [ +0.54, +0.81 ] |
| 30 min | 1,797 | +0.47 | +0.10 | +0.38 [ +0.21, +0.54 ] |
| 60 min | 1,791 | −0.02 | −0.04 | +0.02 [ −0.17, +0.20 ] |
| 120 min | 1,660 | −0.29 | +0.02 | −0.31 [ −0.51, −0.12 ] |

As a check, I subtracted each destination's error at the same lead from an origin one hour earlier, when the source ride had two consecutive numeric readings. The nearby-minus-farther difference was still **+0.67 minutes** at 15 minutes (1,510 transitions, interval +0.46 to +0.87) and **+0.52** at 30 minutes (1,456, +0.27 to +0.78). Using the old matrix gave +0.78 and +0.52 on slightly different eligible sets. Neither comparison establishes a superior map.

These are **bias differences**, not reductions in MAE. Nearby rides actually had lower average absolute error at 15 minutes than farther rides, 3.12 versus 3.37 minutes. Timing, repeated status changes, simultaneous disruptions, and ride mix can confound the result. A sub-minute shift may leave the predicted five-minute bucket unchanged. Test whether the right individual predictions change and count any new mistakes.

### How much effort to spend on guest preferences

Start with **low priority**. I tested whether early underprediction on one set of thrill rides relative to family rides carried over to different rides later in the day. On 61 eligible days the correlations ranged from −0.16 to −0.08 across the four leads. This small check found no useful positive persistence. It does not rule out preference changes or patterns already learned by the network.

There is also a cost to adding complexity. The [v4 experiments](disneyland-v4.md) found that a bundle of distance, event attendance, duration, movement and ride-response features increased MAE by 0.57%. The [spike study](disneyland-spikes.md) found no clear incremental gain from a learned directed graph over the spike head. The new experiment should isolate the value of **timed redistribution** after a known disruption.

## Implementation sequence

### 1. Freeze a fair comparison

1. Add a Disneyland-only offline experiment under `ml/` with an explicit park ID check for `7340550b-c14d-4def-80bb-acdb51d49a66`. Store private features, manifests and results under ignored `data/disneyland/`. Record archive revision, date lists, checkpoint hashes, ordered ride IDs, schedule version, graph inputs, simulator build, decoder version and random seeds. Preserve the existing activation settings.
2. Use [forecast_days](../ml/test.py), [paired error scoring](../ml/compare_waits.py) and the [availability decoder](../ml/availability.py). Reproduce the chronological v5 result before changing inputs. Treat every date already inspected as development data. Use the 36-ride random split for compatibility only. Record the actual deployed Disneyland baseline before any release decision.
3. For development, sort the 426 days by operating date. Use days 1–180 as initial history. Generate forward predictions on four successive 42-day blocks (181–348), refitting on earlier days only. Use the last 28 preceding days for neural early stopping. Fit historical statistics, graph feature normalization and simulator parameters only on the preceding training portion. Never initialize a fold from a checkpoint that has seen its future. Use a training-only catalog per fold and record every mapping change.
4. Train the correction on those out-of-sample predictions. Compare fixed variants on days 349–426 with base models and simulator settings fitted using earlier dates. Select one candidate, freeze the code and thresholds, then start a **new** forward evaluation. If retraining for that evaluation, regenerate chronological correction inputs through the cutoff and give every baseline the same history. Preserve matched seeds and report the 31-ride subset separately.
5. Every origin ends at the last reading the app could see. Use only that prefix, the operating schedule and show schedule available then. Respect local opening date, midnight, session breaks, unknowns, opening repairs and interpolation endpoints. Exclude interpolated origins and targets. Never feed realized repair times, final attendance, later show updates or full-day statistics into a forecast. Keep calendar gaps and missing readings explicit.

**Acceptance test.** Truncate a day at the origin, then independently scramble every future wait and status in the full file. Both runs must produce identical features and predictions through the same forecast horizon. Also test revision of an earlier reading, which must invalidate affected cached state.

### 2. Build the cheap challenger and the walking matrices

Export a directed distance table offline from the Disneyland [app asset](../../Companion%20app/OmniQueueCompanion/Resources/Walkways/7340550b-c14d-4def-80bb-acdb51d49a66.json). Follow [ParkWalkRoutes](../../Companion%20app/OmniQueueCompanion/Models/ParkWalkRoutes.swift) and [PlannerMapRoute](../../Companion%20app/OmniQueueCompanion/Models/PlannerMapRoute.swift) for access restrictions, queue exclusions, direction, connected entrance network, snapping, shortest paths and the 1.3 multiplier on endpoint connectors. Export the actual app coordinates, entrance and ride IDs. Keep graph and direct-distance fallbacks flagged. Check all pairs against a Swift fixture on macOS and investigate any snap mismatch or distance discrepancy over 5 m. Include hubs used by the simulator and explicitly document any legacy hub fallback.

The [old graph](../../Park/docs/park-graph.md) already uses OSM paths, shortest walks for decisions and near-shortest variants for execution. Compare deterministic shortest walks on both graphs first, holding speed and endpoint definitions as close as possible. Use the selected matrix for both choices and travel. Then test route variation independently. Keep seconds until aggregating arrivals into five-minute windows. Do not run shortest-path searches per guest or per live request.

Build the following controls with the **same small correction model** and training budget.

| Variant | Additional information | Question |
|---|---|---|
| A | Frozen neural forecast only | What does the user get today on this split? |
| B | Recent own-ride changes, persistence, park-wide level, lead, uncertainty and outage counts | Does ordinary recalibration suffice? |
| C | B plus source ride's last wait, time since DOWN or reopening, destination walk time, category match and alternative availability | Does location help without a simulator? |
| D | C plus paired simulated changes in arrivals, queue pressure and uncertainty | Does the simulator add information beyond C? |
| E | Best previous variant plus a causal demand-mix estimate | Does that extra state transfer to other rides? |

Run C and D with each matrix. Include a shuffled-destination control and a fixed delay with no geography. Start with numeric-to-DOWN events, track multiple outages without counting the same queue twice, and test reopenings separately. Distinguish CLOSED, end-of-day changes and scheduled interruptions. Evaluate ordinary periods and simultaneous outages as well as isolated events. If C already wins, it becomes the benchmark for the simulator.

### 3. Calibrate a forecast mode in the old simulator

Keep the existing heuristic, PPO training, play and watch defaults unchanged. In [the native engine](../../Park/native/src/park_sim.cpp) and [bindings](../../Park/native/src/bindings.cpp), expose a separate forecast configuration, seeded initialization, advance-to-time, snapshot/restore and compact five-minute counters. Start with one reproducible outage replay before building a full-day fitter.

| Issue | Proposed change | Verification |
|---|---|---|
| Boarding units | The engine advances the service clock once per party, regardless of size, and rounds each start up to a second. Define effective standby capacity in guests/hour, consume party size, and carry fractional service time forward. | With a saturated queue, served guests per hour match configured throughput within one party. Test mixed party sizes and downtime. |
| Wait estimate | The current routing estimate adds pending and on-ride parties to an already reserved boarding delay. Track remaining workload once. Separate simulated time to board from the posted estimate guests see. | An empty queue with passengers on the ride has no queue delay. Log simulated entry-to-board times and compare with predicted delay under fixed service. |
| Behavior | Replace the fixed 40–45 minute balk range in forecast mode with a pooled willingness-to-wait distribution. Include an outside option for meals, shows, other attractions and leaving. | Check observed high-wait frequencies, queue decay and total party conservation. Avoid forcing all displaced guests onto the 31 rides. |
| Clock and disruptions | Replace the fixed 54,000-second assumption in forecast mode, including arrival, departure, close and drain logic. Replay observed outages only up to the origin. Distinguish initial closed state from evacuation. | Cover short and long days, late opening, a ride down at park open, a second breakdown, and queue evacuation with no duplicate parties. |

**Fit in stages.** First estimate typical posted waits by ride, time since opening and weekday with partial pooling across days. Fix walking speed, party sizes, ride durations and nominal capacity ratios initially. Fit a few shared arrival-curve weights, effective demand scale, popularity adjustments, wait sensitivity and outside-option probability. Permit limited capacity adjustments only after those fit, with strong regularization toward configured values. Demand and capacity can offset one another. Treat them as effective parameters, never attendance estimates.

Use the historical waits as noisy, rounded observations. Compare a basic five-minute rounding rule with one shared reporting lag and a small persistent bias per ride. Fit on operating readings only. Treat overflow as censored and unavailable states separately. Score simulated median and upper-tail wait curves, 15-minute changes, persistence and the near-versus-far response after disruptions. Weight rides and days evenly for calibration. Keep forecast MAE on subsequent days as the selection criterion.

Begin with 24 stratified training days, 32 bounded parameter sets and three common seeds per set. Screen the best few on additional training days and independent seeds. Cache counters without visualization records. Check sensitivity by varying one parameter family at a time. Stop expanding the simulator if equally good fits imply opposite spillover responses or if calibrated scenarios cannot beat a historical ride/time profile on internal held-out days.

### 4. Generate only information available at forecast time

1. **Maintain a small set of possible park states.** Initialize from the historical prior. Every five minutes, advance parties and service, apply observed statuses and weight scenarios by robust error against recent posted waits. Use partial adjustments toward observed backlog, with bounded updates and explicit accounting for added or removed workload. Do not reset all queues from scratch each tick. Back off to the neural forecast when too little history is available or all scenarios disagree sharply.
2. **Branch before an observed disruption.** Restore the last pre-event state. In one branch apply the observed DOWN transition and reroute affected parties. In the other keep that ride available. Match seeds, arrivals and unrelated shocks. Keep a separate stream for each source of randomness. Use only the known prefix in either branch. For future repair uncertainty sample from training-only outage survival conditional on elapsed downtime. Never use the real reopening tick. Treat the no-outage branch as a feature, not a claim about causality.
3. **Measure the difference.** For each destination and lead, save extra parties en route, expected excess arrivals, backlog change in service minutes, spread across seeds and confidence in the current state. Start with four paired draws and 30 minutes of simulation. Test eight draws for stability. Reuse the forecast path for all intervening leads. Replace old branches when a new observation changes the state. Model simultaneous outages together. Try 60 minutes only if validation supports it.
4. **Correct the forecast distribution.** Use a regularized, shared model to predict a bounded shift in the neural wait distribution from these features. Start with at most one five-minute bucket up or down, moving fractional probability mass between neighboring numeric buckets. Preserve total numeric mass, overflow and all status probabilities. Fit on out-of-sample predictions with an ordered probability loss and choose shrinkage by decoded MAE. Keep zero shift for no signal, unsupported rides, locked statuses, the five-minute lead and leads beyond the tested window. Recompute p10, p50 and p90 with the existing decoder. An identity correction must reproduce every original output.

**Example.** If Space Mountain goes DOWN at 10:10, compare the two simulated arrival curves for Star Tours by 10:25 and 10:40. If the extra arrivals can be served immediately, the correction should be near zero. If the network already raised Star Tours' forecast enough, the trained correction should also stay near zero.

### 5. Optional test for daily demand mix

Only try this after the simple controls. Compute each ride's recent deviation from its training-only expectation for that time, weekday and park load. Remove common park movement. Compare robust averages for predeclared thrill and family groups, excluding the destination, unavailable rides and recent outage neighbors. Require at least three usable rides per group and an hour of history. Smooth over the last hour and shrink toward zero when evidence is weak. Reset after a scheduled break.

Compare park load alone, this single contrast, and a placebo with shuffled groups. First use the contrast in C. If useful, allow a small shift in simulated attraction choice while holding overall demand fixed. Require improvement on rides withheld from estimating the contrast and on later dates. Drop the feature if a single headliner drives the gain. Never label guests or expose estimated demographic shares.

## Decision and release

**Proposed thresholds** are engineering choices. Agree on them before looking at new outcomes. Test one frozen finalist against the neural baseline and the strongest simpler alternative. Estimate required days from development-day differences, then lock a sample size of at least 60 new complete operating days. Include weekends and live collector data. If uncertainty remains too large, report the result as inconclusive.

| Check | Proposed rule |
|---|---|
| Primary accuracy | Pool identical observed numeric ride/origin pairs at 15, 30, 60 and 120 minutes across the full forecast catalog. Require at least 0.5% lower MAE versus the neural baseline (about 1.3 seconds at 4.25 minutes) and a paired 95% interval for candidate minus baseline entirely below zero. |
| Cost of simulation | D must independently beat the best non-simulated alternative with a paired interval below zero and at least 0.25% additional MAE reduction. Otherwise choose the simpler qualifying model. A gain confined to an outage subset warrants further research only. |
| Reliability | Resample whole days 10,000 times, check a week-block sensitivity analysis, and rerun development finalists with three seeds. Report wins, losses, changed buckets, signed error, RMSE, exact matches, numeric coverage and counts. No primary lead may worsen by more than 0.05 minutes. |
| App impact | Verify identical statuses, operating probabilities, coverage and closure/reopening timing. Report all nine existing leads, conditional quantile losses, p10–p90 coverage and high-wait misses. Require no more than 1% relative degradation in p90 loss or 1 percentage point loss of interval coverage. Inspect per-ride, outage, event, opening, late-day, weekend and source slices. |
| Serving | Benchmark full-day replay, cold start, warm p95 latency, memory and repeated requests on the target CPU. Proposed warm overhead budget is 100 ms at p95 with no extra Firestore reads. Missing assets, invalid state or timeouts must return the unmodified neural forecast. |

The [forecast Docker image](../Dockerfile) builds from the prediction directory and currently excludes the native engine and app graph. Five local full recording runs took roughly 0.76–0.81 seconds **each**. They do not benchmark short rollouts or the hosted CPU. Keep training and simulation offline initially. If D wins but serving is expensive, train a small model to predict its corrections from the observed prefix and exported matrix. Evaluate that model independently against the same gates on fresh data before release.

For a qualifying model, integrate the same correction before decoding in [batch testing](../ml/test.py) and [app inference](../ml/run.py). Package the matrix, ID mapping and correction weights with the exact base checkpoint. Validate schema and hashes, version the forecast policy and cache, and keep historical issued forecasts immutable. Exercise disabled, absent and corrupt-artifact paths. Compare in shadow mode without changing user-visible forecasts. Enable only for Disneyland after parity and performance checks. Roll back by disabling the correction and restoring the previous model version.

**Other parks remain gated.** If only B or C wins, carry forward that simpler method. If D wins, isolate park-specific data behind a configuration for attraction IDs, service priors, paths, hours, grouping and status behavior. Validate the next park independently against its own strongest baseline before enabling it. If no candidate clears the gates, retain the existing network.

## Audit notes for reproduction

- **Simulation.** Run `_park_sim.record_day(seed, 300)` for seeds 42–46. Pool nonbroken samples before second 54,000 on the 31 shared IDs, dividing seconds by 60. Compare with numeric readings in the first 180 slots per day on the 291 chronological training days through August 5, 2026. This checks distributions, with no attempt to pair a simulated day to a real one.
- **Routes.** Use local `data/disneyland/attraction_locations.json`, the bundled graph and app snapping rules. The exploratory Python calculation approximated MapKit distances using 111,195 m per latitude degree and 92,390 m per longitude degree. Compare shortest seconds at 1.4 m/s with the ride block in [the native matrix](../../Park/native/generated/graph_data.hpp), verified against `Park/data/walk_matrix.npz`. Results include endpoint differences and are approximate until Swift parity is tested.
- **Replay.** Load `data/disneyland/spikes-chron/joint.pt` with its ordered rides, attached opening calendar and test dates. Use batches of four days, 96 origins and 24 leads. Exclude interpolated transition readings, origins and targets. Require at least three numeric prediction/target pairs among the five neighbors and 15 among the 25 others. For the earlier comparison require the same destinations at both times. Average within each group per event, then weight events equally. Intervals resample whole days 10,000 times with seed 42. They exclude training variability.
- **Preference check.** Average signed 30-minute errors by ride for origins 1–3 hours after opening, then subtract the mean for Dumbo, Snow White, Pinocchio and Pooh from that for Space Mountain, Big Thunder and Indiana Jones. Repeat at each lead for origins 4–8 hours after opening with Matterhorn, Rise and Tiana's versus Alice, Peter Pan, Mr. Toad and Storybook. Require two rides per group in each period. Correlate the two contrasts across days. These provisional groups are a diagnostic only.
