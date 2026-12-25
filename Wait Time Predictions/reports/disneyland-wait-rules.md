# Disneyland wait rules compared with v4

**Keep Disneyland v4 Final.** On the 62 saved test days it had lower mean absolute error (MAE) at every standard lead. The rules gave more numeric forecasts. They also did better at long leads on ten later December days, a much narrower sample.

## Results by test group

Each pair compares the same ride, issue time and target time. MAE is in minutes. Negative differences favor the rules. The primary comparison pools 15, 30, 60 and 120 minutes as in the v4 report. The other rows are descriptive. Each observation has equal weight, so shorter horizons contribute more pairs.

| Test group | Leads | Matched waits | v4 MAE | Rules MAE | Difference | 95% interval | Days rules won |
|---|---|---:|---:|---:|---:|---:|---:|
| Saved | Primary | 1,197,034 | 4.148 | 4.337 | +0.189 | +0.152 to +0.226 | 5/62 |
| Saved | All nine | 2,180,525 | 4.152 | 4.306 | +0.155 | +0.102 to +0.205 | 12/62 |
| Saved | 4–10 hours | 664,574 | 5.486 | 5.644 | +0.158 | +0.036 to +0.274 | 20/62 |
| Later | Primary | 225,255 | 4.174 | 4.181 | +0.007 | −0.099 to +0.126 | 6/10 |
| Later | All nine | 416,357 | 4.129 | 4.042 | −0.087 | −0.208 to +0.033 | 7/10 |
| Later | 4–10 hours | 131,297 | 5.347 | 5.049 | −0.298 | −0.531 to −0.080 | 8/10 |

**Rules** is the default forecast, which aims to minimize the size of a miss. **Mode** uses the same estimates and availability logic but chooses the most likely posted bucket. At 15 minutes on the saved split, mode raised exact accuracy by 1.76 percentage points but increased MAE by 0.348 minutes. Across the primary leads the default rules returned a number for 99.54% of numeric targets, compared with 98.73% for v4. On each method's own numeric pairs the respective MAEs were 4.366 and 4.147.

### Saved test days, October 22, 2025 through December 6, 2026

| Lead (min) | Matched waits | v4 MAE | Rules MAE | Mode MAE | v4 exact | Rules exact | Mode exact | 95% interval for rules Δ |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 5 | 318,917 | 1.386 | 1.404 | 1.404 | 84.19% | 84.38% | 84.38% | +0.015 to +0.021 |
| 15 | 313,287 | 3.167 | 3.362 | 3.515 | 62.31% | 61.28% | 64.07% | +0.171 to +0.220 |
| 30 | 307,645 | 4.029 | 4.280 | 4.599 | 50.17% | 48.05% | 50.41% | +0.213 to +0.289 |
| 60 | 298,307 | 4.541 | 4.667 | 4.851 | 42.88% | 41.19% | 42.33% | +0.079 to +0.173 |
| 120 | 277,795 | 4.962 | 5.145 | 5.240 | 38.53% | 36.54% | 37.65% | +0.113 to +0.251 |
| 240 | 232,165 | 5.290 | 5.529 | 5.623 | 36.35% | 34.43% | 35.37% | +0.137 to +0.337 |
| 360 | 188,164 | 5.504 | 5.675 | 5.751 | 35.51% | 33.92% | 35.22% | +0.048 to +0.289 |
| 480 | 144,081 | 5.655 | 5.770 | 5.846 | 35.32% | 33.67% | 35.27% | -0.046 to +0.266 |
| 600 | 100,164 | 5.661 | 5.672 | 5.738 | 35.82% | 33.84% | 35.96% | -0.182 to +0.195 |

### Later days, December 10–16 and 18–20, 2026

| Lead (min) | Matched waits | v4 MAE | Rules MAE | Mode MAE | v4 exact | Rules exact | Mode exact | 95% interval for rules Δ |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 5 | 59,805 | 1.290 | 1.310 | 1.310 | 85.24% | 85.31% | 85.31% | +0.014 to +0.026 |
| 15 | 58,762 | 3.036 | 3.174 | 3.370 | 63.71% | 63.10% | 65.44% | +0.089 to +0.199 |
| 30 | 57,737 | 4.009 | 4.126 | 4.484 | 50.36% | 49.27% | 51.47% | +0.020 to +0.222 |
| 60 | 56,139 | 4.639 | 4.593 | 4.793 | 42.25% | 41.11% | 42.06% | -0.197 to +0.126 |
| 120 | 52,617 | 5.129 | 4.924 | 4.972 | 37.07% | 37.91% | 39.22% | -0.364 to -0.035 |
| 240 | 44,898 | 5.254 | 5.078 | 5.118 | 36.30% | 36.67% | 37.84% | -0.437 to +0.094 |
| 360 | 36,670 | 5.406 | 5.027 | 5.041 | 35.02% | 36.58% | 38.51% | -0.629 to -0.132 |
| 480 | 28,814 | 5.353 | 5.029 | 5.064 | 35.26% | 35.87% | 37.93% | -0.587 to -0.094 |
| 600 | 20,915 | 5.434 | 5.051 | 5.112 | 35.86% | 35.79% | 37.54% | -0.655 to -0.131 |

The 5.58% reduction in 4–10 hour MAE on later days is worth checking on more dates. This grouping was examined after reviewing the individual leads. All ten dates are close together in the holiday season. Across all nine leads the interval includes zero, and the saved split shows the opposite long-range result.

## How the rules work

- Use the 291 reference days to build a typical curve for each ride in local five-minute slots. Smooth over adjacent slots and put more weight on nearby dates, similar weekdays, matching opening and closing hours, and similar evening shows. Use a separate approximate holiday window for “it's a small world”, whose average posted wait rose from about 7 minutes in August 2026 to 26 in November.
- Compare the busiest and quietest quarters of historical days at each time. When today's waits run high, increase the forecast more for rides whose levels usually differ most between busy and quiet times. Compare square roots of waits to limit the influence of extreme readings.
- Separate a 20-minute crowd reading from a two-hour one. Carry a ride's own deviations for shorter periods, with extra persistence for Tiana's Bayou Adventure. Let abrupt jumps fade quickly. Count how often each ride changes its sign at each wait level. For example, among numeric starting readings the same wait was still posted 15 minutes later about 38% of the time on Space Mountain and 93% on the Disneyland Railroad.
- Keep the current numeric sign at five minutes in ordinary operation. For longer leads, move toward the expected wait and use common signs to resolve close rounding decisions. The optional mode favors holding the current sign and common nearby buckets more strongly. Use historical outage durations, scheduled closure patterns and current refurbishment or missing status to decide when to withhold a numeric prediction.

All formulas are hand-written. The candidate uses historical counts and averages, with no model fitting or v4 predictions as input. The 63 validation dates informed the choices before testing. The v4 checkpoint supplies the original forecast, ride catalog and saved splits. Both methods use the same 36 attractions. The rules also use archived operating hours as schedule information. These hours are assumed known at opening. Show listings are restricted to information available at opening.

## Evaluation and reproduction

The saved split randomly assigns whole days. Reference days can be later than a saved test day. The later group follows every date in all three saved splits and uses the same fixed reference history. No held-out day is added to the reference archive. The evaluator uses eligible five-minute origins, respects session breaks and excludes interpolated origins and targets. The rules mask interpolated readings and use only the prefix through each origin. Tests compare full-day replay against truncated inputs at every lead.

MAE uses numeric targets where both predictions were numeric. Exact accuracy follows `ml.test` and scores wait buckets, overflow and DOWN. The JSON also contains `token_accuracy` from `ml.compare_waits`, which includes CLOSED. Intervals use 10,000 paired resamples of whole operating days and have no multiple-comparison correction. Replayed v4 MAE on its own pairs, exact accuracy and origin counts matched the saved v4 test report at every horizon.

From the wait prediction directory with the local archive and checkpoint present, run

```powershell
.venv/Scripts/python -m ml.compare_rules --split test
.venv/Scripts/python -m ml.compare_rules --split future
.venv/Scripts/python -m unittest tests.test_wait_rules
```

The default baseline is the local Disneyland v4 Final run `01a278a91c877b0398a485d2ef036b74`, epoch 58. The future command includes all complete days after the checkpoint's dates and will expand if the archive grows. The local [test results](../data/disneyland/experiments/wait-rules/test.json) and [later results](../data/disneyland/experiments/wait-rules/future.json) include the exact date lists, coverage, signed error, MSE and RMSE. The experiment does not register a checkpoint or change the selected forecast model.
