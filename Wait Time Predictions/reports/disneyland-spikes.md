# Disneyland spike forecasts

The **spike head alone** is the simpler choice for further testing. Across all nine intervals, its mean absolute error (MAE) fell from 4.1516 to 4.1235 minutes, a 0.68% reduction or 1.68 seconds per forecast. The directed graph reached 4.1256 minutes. Both improved eight intervals and slightly worsened the five-minute forecast. All models covered the same 2,180,708 numeric pairs. Pooling weights each forecast equally, so shorter intervals contribute more.

These are local experiments. Neither checkpoint was activated or published.

## Standard forecast results

Each row shows minutes of error and exact prediction accuracy on the same 62 test days. Accuracy counts exact five-minute wait buckets, overflow and DOWN using the standard test evaluator. MAE and root mean squared error (RMSE) require numeric predictions and observations. The last two columns list v4, head and graph in that order.

| Lead | Pairs | v4 MAE | Head MAE | Head + graph MAE | RMSE | Accuracy (%) |
|---|---:|---:|---:|---:|---|---|
| 5 min | 318,917 | **1.3862** | 1.3877 | 1.3887 | 4.175 / 4.169 / 4.169 | 84.19 / 84.14 / 84.12 |
| 15 min | 313,287 | 3.1667 | 3.1656 | **3.1599** | 6.136 / 6.095 / 6.095 | 62.31 / 62.03 / 62.15 |
| 30 min | 307,731 | 4.0290 | 3.9971 | **3.9969** | 6.835 / 6.780 / 6.776 | 50.17 / 50.19 / 50.19 |
| 1 h | 298,362 | 4.5413 | **4.5109** | 4.5137 | 7.280 / 7.245 / 7.245 | 42.88 / 43.09 / 43.05 |
| 2 h | 277,804 | 4.9617 | **4.9131** | 4.9161 | 7.727 / 7.678 / 7.678 | 38.53 / 38.91 / 38.86 |
| 4 h | 232,175 | 5.2902 | **5.2452** | 5.2475 | 8.165 / 8.118 / 8.117 | 36.35 / 36.64 / 36.65 |
| 6 h | 188,173 | 5.5043 | **5.4573** | 5.4644 | 8.508 / 8.455 / 8.459 | 35.51 / 35.76 / 35.70 |
| 8 h | 144,088 | 5.6555 | **5.6139** | 5.6270 | 8.777 / 8.723 / 8.735 | 35.32 / 35.46 / 35.41 |
| 10 h | 100,171 | 5.6612 | **5.6252** | 5.6303 | 8.876 / 8.811 / 8.817 | 35.82 / 35.88 / 35.84 |

The repository's primary comparison pools 15, 30, 60 and 120 minutes. All three models covered 98.731% of numeric observations, or 1,197,184 pairs. Closure and reopening timing results were identical.

| Model | MAE (min) | Change vs v4 (seconds) | 95% interval (seconds) | Days won vs v4 |
|---|---:|---:|---:|---:|
| Disneyland v4 - Final | 4.14747 | — | — | — |
| Spike head | 4.12012 | −1.64 | −2.30 to −1.01 | 44/62 |
| Spike head + graph | 4.11998 | −1.65 | −2.22 to −1.11 | 48/62 |

The graph's incremental difference from the head was −0.008 seconds per forecast (95% interval −0.22 to +0.20 seconds). The graph won 28 days, lost 33 and tied one. Intervals use 10,000 paired resamples of whole days with seed 42. They quantify day variation for these fitted models. We used one training seed and the original random day split. A future chronological holdout would help check generalization.

## Spike detection

A spike requires a posted wait at least 15 minutes above the origin for two consecutive five-minute observations. Only complete, continuously observed numeric windows qualify. Windows overlap, so counts represent forecast opportunities. The v4 ranking proxy takes each adjacent pair's lower marginal exceedance probability and then the maximum across pairs. This proxy has no joint probability interpretation.

| Window | Positive / eligible | Average precision (%) v4 / head / graph | MAE at window end on spike windows (min) v4 / head / graph |
|---|---:|---|---|
| 15 min | 9,535 / 308,608 | 34.24 / **35.04** / 34.39 | 13.21 / 13.09 / **12.92** |
| 30 min | 23,335 / 296,374 | 57.27 / **57.71** / 56.98 | 10.54 / 10.49 / **10.36** |
| 60 min | 40,265 / 273,534 | 69.54 / **69.68** / 69.23 | 8.91 / 8.86 / **8.83** |

The head ranked spikes best at each window. At 30 minutes, flagging the highest-risk 5% of windows gave 65.03% precision and 41.29% recall for the head, versus 64.76% and 41.12% for the v4 proxy. The graph reduced endpoint error most in windows where a spike actually happened. Some spikes had already subsided by the endpoint. This subset excludes windows with any nonnumeric wait and requires all three models to predict numeric waits at the endpoint.

## Training and limitations

Both variants start from Disneyland v4 - Final, epoch 58, using its 36 rides, frozen opening schedules and original 291 training, 63 validation and 62 test days. Both ran for 30 epochs with seed 42. Validation selected epoch 27 for the head (14,923 new parameters) and 25 for the graph (46,283 new parameters). All original v4 parameters were verified unchanged. The two variants share the same training procedure but have different input sizes and initializations.

The head estimates risk, peak increase and total elevated minutes within each window. Magnitude and duration are conditional on a spike. A learned correction changes the conditional wait distribution at all nine leads, preserving availability mass. Training combines wait cross-entropy and ordinal error with half the auxiliary loss for spike occurrence, magnitude and duration. The head also has a direct path from its hidden features to the wait correction, so this comparison cannot isolate how much the auxiliary labels alone contributed.

The graph learns distinct source-to-destination weights for breakdown, reopening, and one-tick increases and decreases of at least 15 minutes. It uses the last six observed transitions and excludes self-edges. Lags are measured in readings. History can span scheduled breaks under the existing encoder policy. These edges capture predictive associations and do not establish guest movements.

## Local reproduction

Run in the wait prediction directory using the same archive and opening calendar. Use a fresh run name. The existing checkpoints and JSON reports are in `data/disneyland/spikes-v5/`. Each local test below supplies an explicit checkpoint.

```powershell
$baseline = 'checkpoints/disneyland/runs/01a278a91c877b0398a485d2ef036b74/best.pt'
$run = 'spikes-v5-repeat'
$folder = "data/disneyland/$run"
$python = '.venv/Scripts/python.exe'
& $python -m ml.fit_spikes $baseline --device cuda --run $run
& $python -m ml.test --checkpoint $baseline --output "$folder/v4-standard.json"
foreach ($variant in 'head', 'graph') {
    & $python -m ml.test --checkpoint "$folder/$variant.pt" --output "$folder/$variant-standard.json"
    & $python -m ml.compare_waits $baseline "$folder/$variant.pt" --output "$folder/$variant-comparison.json" --device cuda
}
& $python -m ml.compare_spikes $baseline $folder
```

The recorded standard and paired evaluations batched 4 days, 96 origins and 24 leads per query for speed. The CLI defaults use smaller batches and may give minor floating-point differences.
