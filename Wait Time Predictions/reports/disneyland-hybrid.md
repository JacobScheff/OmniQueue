# Disneyland wait forecasts with v4 and historical rules

The hybrid reduced mean absolute error (MAE) from **4.152 to 4.066 minutes** on 62 saved test days. That is a 2.06% reduction, or about 5.1 seconds less error per numeric forecast. It beat v4 on 49 days, tied on one and lost on 12. The largest improvement came at 10 hours, where the average miss shrank by 0.226 minutes (4.0%). The five-minute forecast is identical to v4.

## How the forecasts work

1. Disneyland v4 Final estimates the likelihood of each posted wait and decides whether a ride will be available. The hybrid leaves those availability decisions and all nonnumeric predictions intact.
2. [The second set of rules](disneyland-wait-rules-v2.md) estimates where the wait is heading from the ride's usual pattern, today's park conditions and the latest changes. It counts how often similar past situations led to each change in the posted wait. Adding those changes to the current wait gives a second set of probabilities. When history is sparse or the sign is unavailable, this input falls back to v4's probabilities.
3. Three small neural networks each decide how much to trust the historical probabilities and how to shift the combined forecast toward shorter or longer waits. Their inputs include disagreement between forecasts, time until closing, how long the wait has stayed the same, recent movement and recovery from downtime. Each can give the rules up to 85% weight before the adjustment.
4. To limit overreaction, the hybrid averages the three results and gives that average half the final weight. The other half comes from a fixed blend with 25% rules at 15 and 30 minutes and 42% rules at one hour or longer. The default forecast picks the median wait to minimize error in minutes. At five minutes it keeps v4's original answer because the blend did worse in calibration.

## What each part contributed

All MAEs are in minutes. Each row pools predictions across leads, giving equal weight to each shared numeric forecast.

| Evaluation | v4 | Fixed blend | Hybrid | MAE reduction vs v4 |
|---|---:|---:|---:|---:|
| Saved, all nine leads | 4.152 | 4.088 | 4.066 | 2.06% |
| Saved, 15 min through 2 h | 4.147 | 4.100 | 4.081 | 1.61% |
| Saved, 4 through 10 h | 5.486 | 5.361 | 5.325 | 2.93% |
| Later, all nine leads | 4.130 | 3.960 | 3.928 | 4.88% |
| Later, 15 min through 2 h | 4.174 | 4.046 | 4.026 | 3.54% |
| Later, 4 through 10 h | 5.347 | 5.028 | 4.962 | 7.20% |

The fixed blend accounts for about three quarters of the saved-test improvement. The learned adjustment contributed another 0.022 minutes per forecast. Compared directly with the rules alone, the hybrid reduced MAE from 4.225 to 4.066 on 2,180,525 shared numeric forecasts and won 59 of 62 days. On the later dates it reduced MAE from 4.001 to 3.928 on 416,357 shared forecasts. The 95% interval for that later difference against the rules includes zero (−0.144 to +0.0005 minutes).

**Choosing the most likely wait instead of the median** increased saved-test exact accuracy to 51.71%, but raised MAE to 4.285 minutes. Applying the same choice to v4 alone gave 51.30% exact accuracy and 4.348 minutes MAE. The default hybrid keeps the median because the size of a miss matters. The optional mode column below includes a change of decision at five minutes using v4's probabilities alone.

## All standard intervals

Numeric pairs require an observed numeric wait and a numeric forecast from both models. Numeric coverage is identical between v4 and the hybrid at every lead. Exact accuracy uses the standard test's denominator, which includes posted waits, overflow and DOWN, and excludes CLOSED, refurbishment and unknown targets. Intervals use 10,000 paired resamples of whole days. A negative difference means lower hybrid error.

### 62 saved test days from October 22, 2025 through December 6, 2026

| Lead (min) | Numeric pairs | v4 MAE | Fixed MAE | Hybrid MAE | v4 exact | Hybrid exact | Mode exact | 95% interval for Δ MAE |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 5 | 318,917 | 1.386 | 1.386 | 1.386 | 84.19% | 84.19% | 84.40% | +0.000 to +0.000 |
| 15 | 313,287 | 3.167 | 3.153 | 3.140 | 62.31% | 62.49% | 65.01% | -0.033 to -0.020 |
| 30 | 307,731 | 4.029 | 4.005 | 3.984 | 50.17% | 50.35% | 52.43% | -0.055 to -0.034 |
| 60 | 298,362 | 4.541 | 4.467 | 4.450 | 42.88% | 43.36% | 44.40% | -0.110 to -0.072 |
| 120 | 277,804 | 4.962 | 4.878 | 4.851 | 38.53% | 39.10% | 39.84% | -0.138 to -0.085 |
| 240 | 232,175 | 5.290 | 5.208 | 5.174 | 36.35% | 36.91% | 37.86% | -0.159 to -0.075 |
| 360 | 188,173 | 5.504 | 5.382 | 5.346 | 35.51% | 36.25% | 37.36% | -0.214 to -0.105 |
| 480 | 144,088 | 5.656 | 5.502 | 5.465 | 35.32% | 35.88% | 37.28% | -0.263 to -0.125 |
| 600 | 100,171 | 5.661 | 5.476 | 5.435 | 35.82% | 36.17% | 37.69% | -0.304 to -0.154 |

Across 2,180,708 pairs, the 95% interval for hybrid MAE minus v4 MAE was −0.107 to −0.066 minutes. Numeric coverage was 99.07%. Exact accuracy rose from 50.07% to 50.43% and root mean squared error dropped from 7.174 to 7.043 minutes. Signed error (forecast minus posted wait) moved from −0.477 to −0.495 minutes, a slightly larger average underestimate.

### 10 later days on December 10–16 and 18–20, 2026

| Lead (min) | Numeric pairs | v4 MAE | Fixed MAE | Hybrid MAE | v4 exact | Hybrid exact | Mode exact | 95% interval for Δ MAE |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 5 | 59,805 | 1.290 | 1.290 | 1.290 | 85.24% | 85.24% | 85.38% | +0.000 to +0.000 |
| 15 | 58,762 | 3.036 | 2.997 | 2.990 | 63.71% | 64.13% | 66.81% | -0.063 to -0.028 |
| 30 | 57,737 | 4.009 | 3.941 | 3.923 | 50.36% | 50.94% | 53.50% | -0.127 to -0.045 |
| 60 | 56,154 | 4.640 | 4.454 | 4.448 | 42.25% | 43.32% | 44.20% | -0.273 to -0.104 |
| 120 | 52,617 | 5.129 | 4.899 | 4.846 | 37.07% | 38.53% | 39.66% | -0.370 to -0.192 |
| 240 | 44,898 | 5.254 | 4.987 | 4.927 | 36.30% | 37.79% | 38.74% | -0.461 to -0.187 |
| 360 | 36,670 | 5.406 | 5.044 | 4.956 | 35.02% | 37.01% | 38.35% | -0.578 to -0.324 |
| 480 | 28,814 | 5.353 | 5.047 | 4.969 | 35.26% | 36.68% | 37.73% | -0.477 to -0.288 |
| 600 | 20,915 | 5.434 | 5.064 | 5.036 | 35.86% | 37.12% | 37.26% | -0.489 to -0.311 |

The hybrid won all 10 days. Across 416,372 pairs, the 95% interval for the change in MAE was −0.258 to −0.142 minutes. Numeric coverage was 98.92%. Exact accuracy rose from 49.82% to 50.78%. Signed error moved from −0.587 to −0.668 minutes.

## Evaluation limits and reproduction

The experiment used 36 rides from the local Disneyland archive. The original v4 weights stayed frozen at epoch 58 of run `01a278a91c877b0398a485d2ef036b74`. The rule tables use the 291 saved training dates. The blend uses the 63 saved validation dates for calibration, with each network trained for one pass on a different two-thirds of those days using ranked probability score. Neither evaluation set was used to fit the networks. The saved splits are interleaved in time, so the original training set contains dates later than some test dates. The ten later days come after all saved splits but cover just one holiday period. Both evaluation sets were seen during earlier rule experiments. These are retrospective results. A fresh month of observations would give a better estimate of performance in other seasons.

The replay uses the original v4 evaluator's forecast origins and excludes interpolated origins and targets. A separate check using the saved mixer and only the first 30 snapshots of October 22, 2025 matched the full replay at that origin for every ride and lead.

Run from `Wait Time Predictions` with the local archive and checkpoint available.

```powershell
.venv/Scripts/python -m ml.compare_hybrid --reuse
.venv/Scripts/python -m unittest tests.test_hybrid tests.test_wait_rules
```

Omit `--reuse` to refit the three networks. The [replay script](../ml/compare_hybrid.py) writes only the local experiment files under `data/disneyland/experiments/hybrid/`. These include `mixer.pt`, `test.json` and `future.json`. For one prediction, use `Replay.forecast` with an observed day prefix, its full operating schedule and the requested standard leads. The [hybrid implementation](../ml/hybrid.py) leaves the active model and publishing workflow unchanged.
