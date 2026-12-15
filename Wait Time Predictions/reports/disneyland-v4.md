# Disneyland v4 wait forecasts

**Disneyland v4 - Final** covers all 36 attractions in the active Disneyland catalog, including four railroad stations. The selected checkpoint is epoch 58. It uses the opening show schedule in the history encoder and direct forecast queries. The 36 extra inputs add 13,824 weights. The recurrent model, cross-ride attention, wait distribution and availability decoder are unchanged.

The final model lowered mean absolute error by **1.82%**, or **4.6 seconds per prediction**, against a v3 model trained on the same days. Forecasts near parade starts improved by **2.63%**, or **6.9 seconds**. The separate chronological test improved by **1.38%**. Its two-hour wait error was essentially unchanged and exact matches fell slightly.

## Matched results

Both comparisons use 416 complete days with 291 for training, 63 for validation and 62 for testing. Each v3 and v4 pair used seed 42, a batch size of 16 and identical ride IDs and dates. The best validation objective selected each checkpoint independently. The primary measure pools 15-, 30-, 60- and 120-minute leads. Wait errors are in minutes. Negative changes favor v4.

| Test group | Days | Matched pairs | v3 MAE | v4 MAE | Change |
| --- | ---: | ---: | ---: | ---: | ---: |
| Final · 36 rides, random days | 62 | 1,191,737 | 4.223 | 4.146 | -0.077 |
| Chronological · 32 rides | 62 | 1,170,294 | 4.305 | 4.246 | -0.059 |

| Split | Epochs v3 / v4 | Numeric coverage v3 → v4 | Exact match v3 → v4 | Days v4 won | 95% interval for MAE change |
| --- | ---: | ---: | ---: | ---: | ---: |
| Random | 69 / 58 | 98.39% → 98.73% | 49.51% → 50.51% | 45/62 | -0.107 to -0.047 |
| Chronological | 26 / 34 | 97.64% → 98.02% | 49.63% → 48.96% | 47/62 | -0.093 to -0.025 |

The randomized split follows the model library default. It tests unseen days throughout the year. The chronological comparison reserves October 8 through December 9, 2026 for testing. Those models could learn only 32 rides because training ended August 5 and the four railroad stations first reported numeric waits November 10. The two splits answer different questions and overlap. Their results should be read separately.

### By forecast horizon

| Lead | Final v3 | Final v4 | Chronological v3 | Chronological v4 |
| --- | ---: | ---: | ---: | ---: |
| 15 min | 3.227 | 3.166 | 3.240 | 3.188 |
| 30 min | 4.095 | 4.026 | 4.216 | 4.100 |
| 60 min | 4.640 | 4.540 | 4.733 | 4.668 |
| 120 min | 5.043 | 4.964 | 5.159 | 5.160 |

### Event timing in the final model

| Test group | Days | Matched pairs | v3 MAE | v4 MAE | Change |
| --- | ---: | ---: | ---: | ---: | ---: |
| Parades | 39 | 119,406 | 4.389 | 4.274 | -0.115 |
| Major events including parades | 56 | 314,550 | 4.261 | 4.155 | -0.106 |
| Other times on scheduled days | 60 | 835,122 | 4.252 | 4.186 | -0.067 |
| Days with no schedule | 2 | 42,065 | 3.353 | 3.289 | -0.064 |

The target time falls between 30 minutes before and 45 minutes after a scheduled start, inclusive. Major events include parades, cavalcades, fireworks and Fantasmic! The parade row is a subset of the major event row. The opening calendar covered 60 of 62 randomized test days and 52 of 62 chronological test days. Missing programs supply zeros. Two days with missing schedules are too few to establish fallback performance.

Wait MAE uses only observed numeric waits where both models predicted numeric waits. Numeric coverage uses all observed numeric waits. Exact match scores the precise five-minute bucket or supported status, including DOWN and CLOSED. Interpolated origins and targets are excluded. Intervals use 10,000 paired resamples of whole test days, conditional on the fitted models. They do not measure training variability. Earlier trials informed feature selection on the same archive, so these are retrospective results.

## What made the cut

The two-seed pilot on 52 scheduled days reduced wait MAE by 1.04% overall, with most of the overall gain in one seed. The 7.36% reduction near parades was similar across both seeds. This justified keeping the schedule inputs and checking their effect again on the final split.

The correlation graph raised MAE by 0.23% in the two-seed trial. Ride distances, estimated event attendance and duration, crowd movement and prior ride responses together raised wait MAE by 0.57% over the schedule model. Their operating-status accuracy gain was 0.10 percentage points. V4 omits both experiments and keeps one availability decoder.

## Reproduction

Run from the wait prediction directory with the same local waits and opening calendar. Choose fresh checkpoint destinations. For the chronological version, add `--chronological` to both training commands.

```powershell
python -m ml.train --park disneyland --architecture ride_horizon_v3 --seed 42 --epochs 180 --batch-size 16 --checkpoint data/comparison/v3.pt
python -m ml.train --park disneyland --architecture ride_horizon_v4 --seed 42 --epochs 180 --batch-size 16 --checkpoint data/comparison/v4.pt
python -m ml.compare_waits data/comparison/v3.pt data/comparison/v4.pt --park disneyland --output data/comparison/paired.json
```

The saved comparisons used 96 forecast origins, four days and 24 leads per GPU batch. Floating-point rounding can change a few bucket selections at other batch sizes. The separate event-window check used the same matched predictions and is saved locally in `data/disneyland/experiments/final-v4-20261214/event_windows.py`. The local run folders contain `best.pt`, `best.test.json` and `v3-v4.json`. The final run also contains `event-windows.json`. Checkpoints and raw archives stay outside Git.
