# V4 opening show schedules across parks

**Disney World** wait-time mean absolute error (MAE) fell from **5.040 to 4.964 minutes**, or **1.51%**, across 1,718,895 matched predictions. That is 4.6 seconds per prediction. All four parks improved. Magic Kingdom had the largest relative reduction (2.02%).

Across the 12 parks with broad coverage, 10 improved. Pooled error fell 1.09%, or 3.5 seconds per prediction, over 4,617,880 matched predictions. I would use v4 for all four Disney World parks and the six additional parks with lower error. The two parks with slightly higher error were SeaWorld San Diego and Busch Gardens Tampa Bay.

The estimates compare each park’s saved v3 checkpoint with a v4 copy trained only on its new schedule inputs. Each model kept its original ride catalog and day splits. The earlier Disneyland evaluation trained both networks from scratch, so its estimates are separate.

## Walt Disney World

MAE is in minutes. Positive reductions and positive time savings favor v4. The final column gives a day-level interval for the reduction in seconds. Scheduled test days count nonempty schedules out of all test days.

| Park | Rides | Scheduled test days | Pairs | v3 MAE | v4 MAE | Error reduction | 95% interval (seconds) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Magic Kingdom | 28 | 60/61 | 876,425 | 4.123 | 4.039 | +2.02% | +3.91 to +6.07 |
| EPCOT | 13 | 60/60 | 393,743 | 4.794 | 4.748 | +0.95% | +1.63 to +3.87 |
| Hollywood Studios | 9 | 60/60 | 293,443 | 7.324 | 7.240 | +1.15% | +3.15 to +7.05 |
| Animal Kingdom | 6 | 59/59 | 155,284 | 6.526 | 6.428 | +1.50% | +2.74 to +9.10 |

### Where the improvement occurred

| Park | 15 min | 30 min | 60 min | 120 min | Numeric coverage (pp) | Exact match (pp) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Magic Kingdom | +1.41% | +1.90% | +2.04% | +2.57% | +0.08 | +0.47 |
| EPCOT | +0.90% | +0.98% | +0.64% | +1.28% | +0.07 | +0.72 |
| Hollywood Studios | +0.28% | +0.94% | +1.28% | +1.86% | +0.13 | +0.18 |
| Animal Kingdom | -0.60% | +1.01% | +1.80% | +3.00% | -0.24 | -0.04 |

Across the four parks, the pooled MAE reduction was 0.80% at 15 minutes, 1.36% at 30 minutes, 1.51% at 60 minutes, 2.16% at 120 minutes. Animal Kingdom’s 15-minute error increased slightly. Numeric coverage and exact match changes are percentage points (pp).

### Timing around shows

| Park | Target time | Days | Pairs | v3 MAE | v4 MAE | Error reduction |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Magic Kingdom | Near a start | 60 | 362,587 | 4.088 | 3.991 | +2.36% |
| Magic Kingdom | Other times | 60 | 498,621 | 4.094 | 4.018 | +1.84% |
| EPCOT | Near a start | 60 | 76,157 | 4.440 | 4.394 | +1.05% |
| EPCOT | Other times | 60 | 317,591 | 4.879 | 4.833 | +0.93% |
| Hollywood Studios | Near a start | 60 | 32,655 | 6.832 | 6.720 | +1.63% |
| Hollywood Studios | Other times | 60 | 260,788 | 7.386 | 7.305 | +1.09% |
| Animal Kingdom | Near a start | 59 | 125,454 | 6.744 | 6.624 | +1.78% |
| Animal Kingdom | Other times | 59 | 29,830 | 5.607 | 5.600 | +0.13% |

Magic Kingdom’s parade windows covered 60 test days. MAE decreased by 8.2 seconds (3.31%). Around fireworks, MAE fell by 11.3 seconds (5.37%) on 53 days.

EPCOT fireworks windows improved by 1.80% on 60 days. At Hollywood Studios, the one test day with a fireworks window had 5.52% higher error in that window. A single day cannot establish a pattern.

This separate CPU replay uses scheduled days only. A target falls near a start if it is 30 minutes before through 45 minutes after a parade, cavalcade, fireworks display, headline show or projection. Overlapping windows count once. Estimates outside these windows still include daily show counts and smaller performances. This comparison measures forecast errors. It cannot establish how performances affected crowd movements.

## Other parks with broad schedule coverage

These eight parks contributed 2,898,985 matched predictions. Pooled MAE fell from 5.524 to 5.476 minutes (0.87%). SeaWorld Orlando improved by 1.48%, while the San Diego park had a 0.06% increase in error. Busch Gardens Tampa Bay had a 0.12% increase. I would keep v3 at SeaWorld San Diego and Busch Gardens Tampa Bay. Both estimated differences were small and both intervals include zero.

| Park | Rides | Scheduled test days | Pairs | v3 MAE | v4 MAE | Error reduction | 95% interval (seconds) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Disney California Adventure | 22 | 59/59 | 624,265 | 5.259 | 5.228 | +0.59% | +0.87 to +2.86 |
| Universal Studios Florida | 24 | 59/60 | 334,140 | 5.877 | 5.823 | +0.91% | +2.10 to +4.35 |
| Universal Islands of Adventure | 22 | 59/60 | 484,788 | 5.371 | 5.326 | +0.84% | +1.06 to +4.48 |
| Universal Epic Universe | 12 | 59/60 | 344,546 | 7.969 | 7.880 | +1.11% | +3.11 to +7.45 |
| Universal Studios Hollywood | 25 | 58/59 | 348,470 | 5.437 | 5.361 | +1.39% | +3.04 to +6.06 |
| SeaWorld Orlando | 22 | 57/59 | 245,017 | 6.894 | 6.791 | +1.48% | +0.85 to +11.97 |
| SeaWorld San Diego | 15 | 59/59 | 217,715 | 2.907 | 2.909 | -0.06% | -2.55 to +2.04 |
| Busch Gardens Tampa Bay | 31 | 58/59 | 300,044 | 4.007 | 4.012 | -0.12% | -2.84 to +1.91 |

| Park | 15 min | 30 min | 60 min | 120 min | Numeric coverage (pp) | Exact match (pp) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Disney California Adventure | +0.02% | +0.13% | +0.73% | +1.24% | +0.14 | +0.14 |
| Universal Studios Florida | +0.76% | +0.60% | +0.96% | +1.24% | +0.09 | +0.32 |
| Universal Islands of Adventure | +0.15% | +0.43% | +0.95% | +1.40% | +0.03 | +0.23 |
| Universal Epic Universe | +0.37% | +0.75% | +1.36% | +1.57% | +0.58 | -0.02 |
| Universal Studios Hollywood | +0.94% | +1.53% | +1.68% | +1.23% | -0.32 | +0.42 |
| SeaWorld Orlando | +1.06% | +1.91% | +1.68% | +1.22% | +0.02 | -0.32 |
| SeaWorld San Diego | +0.38% | -0.15% | -0.16% | -0.09% | +0.28 | -0.19 |
| Busch Gardens Tampa Bay | +0.08% | -0.63% | -0.37% | +0.38% | +0.43 | -0.13 |

## Limited data

These four parks have only one to nine test days with nonempty schedules. I would retain v3 at all four until more listings accumulate. Their experimental checkpoints stayed outside the model library. A missing schedule gives the model zero event inputs, so the results over all days mainly measure unchanged forecasts.

| Park | Rides | Scheduled test days | Pairs | v3 MAE | v4 MAE | Error reduction | 95% interval (seconds) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Knott's Berry Farm | 51 | 9/58 | 368,612 | 4.365 | 4.358 | +0.17% | +0.03 to +0.98 |
| Six Flags Magic Mountain | 51 | 2/46 | 552,111 | 2.276 | 2.271 | +0.22% | -0.00 to +0.87 |
| Six Flags Discovery Kingdom | 41 | 2/28 | 169,041 | 2.884 | 2.883 | +0.03% | -0.14 to +0.33 |
| Cedar Point | 28 | 1/23 | 178,291 | 6.981 | 6.979 | +0.03% | -0.00 to +0.36 |

The local history for Dollywood and Hersheypark contained no usable opening listings. No schedule weights were fitted there.

## Schedule availability

| Park | Days with listings | Distinct programs | Scheduled starts |
| --- | ---: | ---: | ---: |
| Magic Kingdom | 395/415 | 152 | 10,700 |
| EPCOT | 396/417 | 192 | 22,128 |
| Hollywood Studios | 396/417 | 73 | 19,289 |
| Animal Kingdom | 395/416 | 109 | 24,882 |
| Disney California Adventure | 396/415 | 126 | 15,584 |
| Universal Studios Florida | 398/417 | 117 | 29,067 |
| Universal Islands of Adventure | 399/418 | 55 | 15,846 |
| Universal Epic Universe | 399/418 | 100 | 15,377 |
| Universal Studios Hollywood | 392/410 | 250 | 14,210 |
| SeaWorld Orlando | 389/400 | 181 | 8,375 |
| SeaWorld San Diego | 392/399 | 189 | 6,148 |
| Busch Gardens Tampa Bay | 390/397 | 85 | 4,293 |
| Knott's Berry Farm | 52/394 | 21 | 1,290 |
| Six Flags Magic Mountain | 21/313 | 10 | 344 |
| Six Flags Discovery Kingdom | 16/192 | 7 | 81 |
| Cedar Point | 12/153 | 3 | 279 |
| Dollywood | 0/316 | 0 | 0 |
| Hersheypark | 0/204 | 0 | 0 |

Counts refer to complete cached wait days through December 2026. The archive stores the latest listing available by opening. A distinct program means a distinct set of category and start-time pairs relative to opening, with duplicates counted once. The schedule source is the locally cached [ThemeParks.wiki history](https://www.themeparks.wiki/api). Some missing dates have no archived listing and some may have no performances.

## Evaluation details

Each pair used its original disjoint, randomized whole-day splits. Starting from v3’s selected weights, only the added columns in the recurrent input and direct forecast query were trainable. All inherited weights were checked for equality afterward. Training used batches of six days for up to eight epochs, selecting by validation objective with patience three. Evaluation used three days, 24 origins and eight leads per batch. The models ran sequentially.

The primary score pools predictions 15, 30, 60 and 120 minutes ahead at eligible five-minute origins. It includes an observation only when both forecasts and the target are numeric. Interpolated origins and targets are excluded. Park aggregates weight each matched prediction equally. Numeric coverage is the fraction of recorded numeric targets with a numeric forecast. Exact match includes the correct five-minute wait bucket or supported status.

Intervals use 10,000 paired bootstrap resamples of whole operating days within each park. They describe day-to-day variation for the fitted checkpoints. They do not capture variation across training seeds, correlation across neighboring days or adjustment for the number of parks tested. Earlier trials used parts of this archive. These retrospective results do not guarantee performance on future days.

See [training and replay instructions](../README.md#adding-schedules-to-an-existing-park-model). Named checkpoints appear under **Data & models** as the park name followed by **v4 - Event schedules**. A paired score file sits beside each checkpoint. The four sparse comparisons are experimental and remain outside the library. The local experiment folder is `data/schedule-v4-20261215/`. The active and published models were left unchanged. The live service and collector must be deployed to use the opening schedules in live forecasts.

## Saved models

| Park | Source epoch | Selected v4 epoch | Training days with schedules | Checkpoint folder |
| --- | ---: | ---: | ---: | ---: |
| Magic Kingdom | 112 | 7 | 277/283 | `5a7586237e6f44939e866fc949f3e702` |
| EPCOT | 51 | 8 | 276/278 | `fed349ef7f2c463c91d65a1f3d1261ac` |
| Hollywood Studios | 66 | 7 | 276/278 | `bcb50cbdc56248f9b579d3ba4d70bae4` |
| Animal Kingdom | 50 | 8 | 276/278 | `498ef2c5eba44d4497fd2d8fa2d6ad7f` |
| Disney California Adventure | 114 | 8 | 276/277 | `12693330ccc34ee1bbaff55e0023a39d` |
| Universal Studios Florida | 77 | 7 | 279/282 | `18a324fcaeb64186a38662639282dca2` |
| Universal Islands of Adventure | 85 | 8 | 279/283 | `537e2ffa12614e3ca60f341eab5d8855` |
| Universal Epic Universe | 62 | 3 | 279/283 | `7218db6816bb40df819cda646aef67e4` |
| Universal Studios Hollywood | 82 | 8 | 275/276 | `fbd24490550d444ba35c0c37eff67674` |
| SeaWorld Orlando | 55 | 8 | 272/277 | `e9586bea64034debacab361c23062bb5` |
| SeaWorld San Diego | 42 | 8 | 273/277 | `75d3b90805fe4acfb91af6bc4c572af4` |
| Busch Gardens Tampa Bay | 65 | 6 | 273/276 | `c1329d5189da408fbc6959eaf1cca1ba` |

The folders above are under `checkpoints/<park>/runs/`. Each includes `best.pt` and `v3-v4.json`. The combined `results.json` in the experiment folder includes source and destination paths, accuracy, coverage, uncertainty, and the individual horizon results.
