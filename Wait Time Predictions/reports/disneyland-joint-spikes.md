# Disneyland joint spike training

The jointly trained model reduced mean absolute error (MAE) against v4 on the main 15-, 30-, 60- and 120-minute forecasts. The gain was **2.95 seconds** on the 36-ride random split and **0.87 seconds** on the 32-ride chronological split. The additional gain over the [previous frozen model](disneyland-spikes.md) was clear on the random split and uncertain on the chronological split. Keep this candidate local for more forward testing.

## Forecast results

All three models in each row were scored on matching numeric waits. The frozen model retains v4's availability predictions. The joint model can change them. The change and 95% interval compare joint training with v4. Negative changes mean less error. Each row weights individual forecasts equally.

| Evaluation | Matched predictions | v4 MAE (min) | Frozen MAE (min) | Joint MAE (min) | Change in seconds (95% interval) | Days joint won vs v4 |
|---|---:|---:|---:|---:|---:|---:|
| Random, main intervals | 1,196,531 | 4.1477 | 4.1203 | 4.0986 | −2.95 (−3.78 to −2.17) | 52/62 |
| Chronological, main intervals | 1,178,633 | 4.2599 | 4.2506 | 4.2454 | −0.87 (−1.58 to −0.17) | 39/62 |
| Random, all nine | 2,179,676 | 4.1519 | 4.1238 | 4.1022 | −2.98 (−4.04 to −1.96) | 48/62 |
| Chronological, all nine | 2,160,246 | 4.3221 | 4.3221 | 4.3127 | −0.56 (−1.47 to +0.32) | 32/62 |
| 36 rides, newer days, main intervals | 224,969 | 4.1740 | 4.1562 | 4.1324 | −2.50 (−4.22 to −0.44) | 8/10 |
| 32 rides, newer days, main intervals | 198,021 | 4.6703 | 4.6532 | 4.6487 | −1.29 (−2.79 to +0.40) | 7/10 |

Against the frozen model on the main intervals, joint training reduced error by 1.30 seconds on random days (95% interval for the change −1.75 to −0.88) and 0.31 seconds on chronological days (−0.68 to +0.04). Intervals use 10,000 paired resamples of whole days. They reflect day variation for one training seed and exclude training variability. The two 62-day sets overlap. The 10 newer days are the same calendar dates for both catalogs, from December 10 through December 20, 2026, excluding December 17. These small samples should be read separately.

### MAE by interval in minutes

| Lead | Random v4 | Frozen | Joint | Chronological v4 | Frozen | Joint |
|---|---:|---:|---:|---:|---:|---:|
| 5 min | 1.3862 | 1.3877 | 1.3863 | 1.3692 | 1.3688 | 1.3680 |
| 15 min | 3.1666 | 3.1655 | 3.1409 | 3.1883 | 3.1789 | 3.1720 |
| 30 min | 4.0288 | 3.9969 | 3.9877 | 4.1047 | 4.0825 | 4.0805 |
| 1 h | 4.5424 | 4.5119 | 4.4939 | 4.6918 | 4.6893 | 4.6852 |
| 2 h | 4.9622 | 4.9136 | 4.8773 | 5.1771 | 5.1749 | 5.1669 |
| 4 h | 5.2906 | 5.2456 | 5.2197 | 5.6243 | 5.6438 | 5.6295 |
| 6 h | 5.5051 | 5.4582 | 5.4384 | 5.8669 | 5.8622 | 5.8370 |
| 8 h | 5.6570 | 5.6155 | 5.5716 | 5.9952 | 6.0244 | 5.9837 |
| 10 h | 5.6639 | 5.6279 | 5.5812 | 5.9848 | 6.0182 | 6.0177 |

On the main intervals, numeric coverage moved from 98.731% to 98.775% on random days and from 98.018% to 98.173% on chronological days. On the newer days it fell from 98.659% to 98.631% for 36 rides and rose from 97.740% to 97.931% for 32 rides. With all nine leads pooled, chronological RMSE fell from 7.343 to 7.304 minutes.

On chronological days, timing MAE for matched closures worsened from 83.37 to 84.85 minutes, and matched reopening MAE improved from 31.07 to 29.21 minutes. Closure false alarms fell from 2,371 to 2,280 and reopening false alarms rose from 705 to 833. The number of matched events changed, so these timing averages cover different cases. Counts represent repeated forecast opportunities.

## Sustained spikes

A spike requires two consecutive five-minute readings at least 15 minutes above the observed origin. Only continuously observed numeric windows count. V4 ranks windows by the highest minimum exceedance probability of adjacent readings. The other two models predict spike risk directly. The endpoint error columns cover matched numeric forecasts in windows with a spike, even when the jump faded before the endpoint.

| Split and window | Spike windows | Average precision (%) v4 / frozen / joint | Endpoint MAE (min) v4 / frozen / joint |
|---|---:|---|---|
| Random 15 min | 9,535 | 34.24 / 35.04 / 35.58 | 13.210 / 13.093 / 13.064 |
| Random 30 min | 23,335 | 57.27 / 57.71 / 58.16 | 10.543 / 10.489 / 10.406 |
| Random 60 min | 40,265 | 69.54 / 69.68 / 70.22 | 8.909 / 8.865 / 8.817 |
| Chronological 15 min | 9,135 | 31.87 / 32.82 / 32.71 | 13.644 / 13.001 / 13.237 |
| Chronological 30 min | 22,397 | 53.73 / 54.23 / 54.07 | 10.870 / 10.321 / 10.289 |
| Chronological 60 min | 38,835 | 64.76 / 65.97 / 66.11 | 9.001 / 8.810 / 8.789 |

## Method and local reproduction

Each experiment used the original v4 split of 291 training, 63 validation and 62 test days, with seed 42. Chronological training ended August 5, validation ended October 7 and testing ran October 8 through December 9, 2026. The four railroad stations had no numeric readings during chronological training. The random and chronological models started independently from their corresponding v4 checkpoints. No graph was used.

The frozen heads selected epochs 27 and 25 respectively. Joint fine-tuning enabled dropout and updated all shared parameters at 0.00004 and the spike head at 0.0005 with AdamW. The loss adds half the dense five-minute forecast loss and half the spike loss to the sampled forecast loss. Validation selected joint epochs 7 and 6, with training stopping after five epochs without improvement. These comparisons measure the full training change, including extra supervision and optimization.

The existing local folders are `data/disneyland/spikes-v5` and `data/disneyland/spikes-chron`. Each has `head.pt`, `joint.pt`, `joint-comparison.json` and `joint-comparison-future.json`. The reports include all nine intervals, pairwise comparisons, availability and spike metrics. No model was published or activated.

Run from the wait prediction directory with the same local archive and calendar. The forward evaluation automatically includes later dates if the archive grows. Use fresh run names for training.

```powershell
$python = '.venv/Scripts/python.exe'
$sources = @{
    'random-repeat' = 'checkpoints/disneyland/runs/01a278a91c877b0398a485d2ef036b74/best.pt'
    'chron-repeat' = 'checkpoints/disneyland/runs/52590f45556246c692dfa8795d4c334e/best.pt'
}
foreach ($run in $sources.Keys) {
    $baseline = $sources[$run]
    $folder = "data/disneyland/$run"
    & $python -m ml.fit_spikes $baseline --variant head --device cuda --run $run
    & $python -m ml.fit_spikes "$folder/head.pt" --variant joint --epochs 20 --device cuda --run $run
    & $python -m ml.compare_spikes $baseline $folder --joint --device cuda
    & $python -m ml.compare_spikes $baseline $folder --joint --device cuda --future
}
```
