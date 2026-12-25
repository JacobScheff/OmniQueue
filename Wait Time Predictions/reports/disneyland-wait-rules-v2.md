# Disneyland wait rules, second revision

**The second revision improved on the first at all nine leads on the 62 saved days.** Across 2,180,525 numeric forecasts shared with Disneyland v4 Final, the new rules cut mean absolute error (MAE) from 4.306 to 4.225 minutes. V4 averaged 4.152. The rules closed about 52% of the original gap. V4 remains the safer choice for minimizing error across seasons.

On the ten later days, the new rules averaged **4.001 minutes** against v4's **4.129**, a 3.10% reduction. The 4–10 hour reduction was 6.20%. These dates fall in the same December holiday period. They were also evaluated in the [first experiment](disneyland-wait-rules.md), so this is a repeat comparison on a short period.

## Matched results

R1 is the first rule-based forecast. R2 uses the median historical change to minimize error in minutes. Mode uses the same counts to choose the most frequent change. The MAEs below use only cases where all three predictors returned numeric waits and an actual number was observed. Both rule revisions made identical availability decisions. Exact accuracy follows the standard test and includes wait buckets, overflow and DOWN. It excludes CLOSED.

### Saved split, 62 days from October 22, 2025 to December 6, 2026

| Lead (min) | Pairs | v4 MAE | R1 MAE | R2 MAE | Mode MAE | v4 exact | R1 exact | R2 exact | Mode exact |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 5 | 318,917 | 1.386 | 1.404 | 1.401 | 1.405 | 84.19% | 84.38% | 84.29% | 84.37% |
| 15 | 313,287 | 3.167 | 3.362 | 3.283 | 3.475 | 62.31% | 61.28% | 62.82% | 64.48% |
| 30 | 307,645 | 4.029 | 4.280 | 4.219 | 4.566 | 50.17% | 48.05% | 49.12% | 50.93% |
| 60 | 298,307 | 4.541 | 4.667 | 4.614 | 4.852 | 42.88% | 41.19% | 41.99% | 43.04% |
| 120 | 277,795 | 4.962 | 5.145 | 5.043 | 5.248 | 38.53% | 36.54% | 37.82% | 38.69% |
| 240 | 232,165 | 5.290 | 5.529 | 5.412 | 5.658 | 36.35% | 34.43% | 35.66% | 36.36% |
| 360 | 188,164 | 5.504 | 5.675 | 5.536 | 5.833 | 35.51% | 33.92% | 35.44% | 36.09% |
| 480 | 144,081 | 5.655 | 5.770 | 5.625 | 5.935 | 35.32% | 33.67% | 35.40% | 36.31% |
| 600 | 100,164 | 5.661 | 5.672 | 5.531 | 5.820 | 35.82% | 33.84% | 35.73% | 37.32% |

R2's small advantages over v4 at 8 and 10 hours are uncertain. The 95% intervals for R2 minus v4 MAE are −0.197 to +0.130 and −0.324 to +0.053 minutes, respectively. Mode had higher exact accuracy than v4 at each lead, including a difference of only 0.007 percentage points at four hours. Across all nine leads it increased exact matches from 50.07% to 50.74% while increasing MAE from 4.152 to 4.447 minutes. Larger misses make that a poor trade for minimizing total wait error.

### Later days, December 10–16 and 18–20, 2026

| Lead (min) | Pairs | v4 MAE | R1 MAE | R2 MAE | Mode MAE | v4 exact | R1 exact | R2 exact | Mode exact |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 5 | 59,805 | 1.290 | 1.310 | 1.304 | 1.309 | 85.24% | 85.31% | 85.25% | 85.31% |
| 15 | 58,762 | 3.036 | 3.174 | 3.103 | 3.286 | 63.71% | 63.10% | 64.40% | 66.14% |
| 30 | 57,737 | 4.009 | 4.126 | 4.046 | 4.361 | 50.36% | 49.27% | 50.51% | 52.59% |
| 60 | 56,139 | 4.639 | 4.593 | 4.543 | 4.786 | 42.25% | 41.11% | 42.09% | 42.90% |
| 120 | 52,617 | 5.129 | 4.924 | 4.912 | 5.127 | 37.07% | 37.91% | 38.20% | 39.12% |
| 240 | 44,898 | 5.254 | 5.078 | 5.013 | 5.289 | 36.30% | 36.67% | 37.31% | 38.47% |
| 360 | 36,670 | 5.406 | 5.027 | 4.996 | 5.332 | 35.02% | 36.58% | 37.36% | 37.67% |
| 480 | 28,814 | 5.353 | 5.029 | 5.039 | 5.375 | 35.26% | 35.87% | 35.61% | 37.24% |
| 600 | 20,915 | 5.434 | 5.051 | 5.023 | 5.441 | 35.86% | 35.79% | 36.55% | 37.52% |

R2 improved on R1 at eight of nine leads. The exception was eight hours, where error rose by 0.010 minutes. R2 beat v4 at each lead from one hour through ten hours. Across the primary 15-, 30-, 60- and 120-minute leads, the estimated 1.13% reduction compared with v4 is too small to distinguish from day-to-day variation here.

## Paired differences in minutes

Negative values favor R2. Each row uses the numeric pairs shared by the two methods in that row. The rules give numeric predictions in more cases than v4 (99.62% versus 99.07% across all leads on the saved split). The direct R1 comparison therefore includes additional pairs. The intervals use 10,000 paired resamples of whole days, without adjustment for multiple comparisons. Shorter leads have more eligible origins and contribute more weight.

| Dates | Compared with | Leads | Pairs | MAE change | 95% interval | Days R2 won |
|---|---|---|---:|---:|---:|---:|
| Saved | R1 | Primary | 1,207,026 | −0.073 | −0.088 to −0.059 | 59/62 |
| Saved | R1 | All | 2,192,826 | −0.081 | −0.104 to −0.060 | 50/62 |
| Saved | v4 | Primary | 1,197,034 | +0.116 | +0.084 to +0.149 | 8/62 |
| Saved | v4 | All | 2,180,525 | +0.074 | +0.022 to +0.124 | 21/62 |
| Saved | v4 | 4–10 h | 664,574 | +0.025 | −0.097 to +0.147 | 31/62 |
| Later | R1 | Primary | 227,428 | −0.054 | −0.073 to −0.037 | 10/10 |
| Later | R1 | All | 419,615 | −0.041 | −0.062 to −0.019 | 9/10 |
| Later | v4 | Primary | 225,255 | −0.047 | −0.147 to +0.063 | 7/10 |
| Later | v4 | All | 416,357 | −0.128 | −0.244 to −0.014 | 8/10 |
| Later | v4 | 4–10 h | 131,297 | −0.331 | −0.554 to −0.126 | 8/10 |

## What changed

- R2 counts past changes in the posted wait for each ride, lead and gap between the current sign and an estimate of the usual wait at the target time. It also separates recent increases from decreases for leads through 30 minutes. Sparse groups borrow counts from the broader ride history. The forecast falls back to R1 outside the supported range.
- The timing of a jump matters. On Big Thunder, Indiana Jones, Rise of the Resistance and Space Mountain, a rise of at least ten minutes since the previous reading was followed by another 0.8 minutes of growth on average over the next 15 minutes. A net rise of at least ten minutes over the previous half-hour was followed by a 4.8-minute decline. For leads up to 15 minutes the rules compare current conditions with the 25–95 minutes before the forecast.
- The clock profile now includes typical deviations for each weekday and scheduled closing time. Short-term adjustments account for shared changes among family rides and among thrill rides. Reopening rules account for the initial dip and rebound after downtime.
- The reference archive contains only the same 291 days used to train v4. R2 excludes each reference date from its own initial calendar curve. Fixed rules and descriptive counts provide the predictions. V4 outputs serve only as a benchmark. The 63 validation dates informed the adjustments. No model was trained or published.

The saved split mixes dates across the year. Some reference dates come after a test date. All ten later dates follow the full saved archive. Each prediction uses only the current day's readings up to its issue time, scheduled operating hours and opening show listings. Interpolated readings are masked. The evaluator excludes interpolated origins and targets. Both R1 modes reproduced the previous report for every lead in both groups.

## Local reproduction

From the wait prediction directory, run

```powershell
.venv/Scripts/python -m ml.compare_rules --refined --split test
.venv/Scripts/python -m ml.compare_rules --refined --split future
.venv/Scripts/python -m unittest tests.test_wait_rules
```

The local [saved split](../data/disneyland/experiments/wait-rules-v2/test.json) and [later days](../data/disneyland/experiments/wait-rules-v2/future.json) results include coverage, bias, RMSE, interval estimates and dates. The future group expands when additional complete days become available. Omitting `--refined` reproduces the first experiment in its own directory.
