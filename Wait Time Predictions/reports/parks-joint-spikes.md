# Joint spike forecasts across 18 parks

For each park, the same two-stage model was trained on its own history and compared with its original baseline. Disneyland is excluded. The main score pools 15-, 30-, 60- and 120-minute forecasts. **Positive reductions mean smaller errors.** MAE is mean absolute error in minutes on matched numeric predictions.

**Use park-specific results to guide further testing.** The joint model improved the main score at 15 of the 16 parks with saved v4 checkpoints, a pooled reduction of 0.77%. On later dates it improved 7 of 15, and the pooled gain shrank to 0.04%. Including both parks without schedule data, the later result was 0.05% worse. A single rollout decision would hide meaningful differences.

All four Walt Disney World parks and Six Flags Magic Mountain improved on both sets, with individual day-level intervals above zero for both. The four Disney World parks combined improved 0.79% on held-out days and 1.22% on newer days. The biggest later regressions with intervals entirely below zero were at Islands of Adventure and Busch Gardens Tampa Bay.

The strongest cross-park signal was spike ranking. Among parks with saved v4, 30-minute average precision improved at 16 of 16 parks on held-out days and 14 of 15 on later dates. On later dates the equal-park average rose from 34.69% to 36.35%. Wait error in those actual spike windows improved at only 7 of 15. Test spike alerts separately from changes to the displayed wait forecast.

## Overall results

| Group | Intervals | Pairs | Baseline | Joint | Reduction | Seconds saved | Parks improved |
|---|---:|---:|---:|---:|---:|---:|---:|
| Saved v4, held out | Main four | 5,892,406 | 4.9317 | 4.8937 | +0.77% | +2.28 | 15/16 |
| Saved v4, held out | All nine | 9,986,980 | 5.0151 | 4.9740 | +0.82% | +2.46 | 15/16 |
| Saved v4, newer | Main four | 2,118,529 | 4.7587 | 4.7570 | +0.04% | +0.10 | 7/15 |
| Saved v4, newer | All nine | 3,586,315 | 4.8952 | 4.8934 | +0.04% | +0.11 | 8/15 |
| All parks, held out | Main four | 6,650,060 | 4.7742 | 4.7379 | +0.76% | +2.18 | 17/18 |
| All parks, held out | All nine | 11,187,619 | 4.8570 | 4.8158 | +0.85% | +2.47 | 17/18 |
| All parks, newer | Main four | 2,269,381 | 4.6792 | 4.6818 | -0.05% | -0.15 | 7/17 |
| All parks, newer | All nine | 3,819,907 | 4.8153 | 4.8172 | -0.04% | -0.11 | 8/17 |

Aggregates give every matched prediction equal weight. The original test sets are random whole days. Newer days come strictly after all training, validation and test dates in the source checkpoint. Cedar Point has no later days in the archive. The two date groups are reported separately.

## Original held-out days

| Park | Baseline | Days | Pairs | Baseline MAE | Joint MAE | Reduction | Seconds saved | 95% interval in seconds | Days won | Coverage Δ (pp) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Disney California Adventure | v4 | 59 | 624,659 | 5.2294 | 5.2138 | +0.30% | +0.93 | +0.02 to +1.86 | 38/59 | -0.03 |
| Magic Kingdom | v4 | 61 | 877,769 | 4.0431 | 4.0276 | +0.38% | +0.93 | +0.50 to +1.43 | 40/61 | +0.06 |
| Disney's Animal Kingdom | v4 | 59 | 155,041 | 6.4258 | 6.3394 | +1.35% | +5.19 | +2.96 to +7.47 | 44/59 | -0.14 |
| Disney's Hollywood Studios | v4 | 60 | 293,837 | 7.2512 | 7.2005 | +0.70% | +3.04 | +1.70 to +4.40 | 41/60 | +0.03 |
| EPCOT | v4 | 60 | 394,337 | 4.7423 | 4.6773 | +1.37% | +3.90 | +2.71 to +5.35 | 51/60 | +0.11 |
| Universal Studios Hollywood | v4 | 59 | 348,718 | 5.3645 | 5.3153 | +0.92% | +2.95 | +1.05 to +4.79 | 42/59 | +0.14 |
| Universal Studios Florida | v4 | 60 | 334,408 | 5.8196 | 5.7925 | +0.47% | +1.62 | +0.59 to +2.60 | 40/60 | +0.10 |
| Universal Islands of Adventure | v4 | 60 | 485,105 | 5.3283 | 5.2851 | +0.81% | +2.59 | +1.11 to +4.29 | 40/60 | +0.12 |
| Universal Epic Universe | v4 | 60 | 346,535 | 7.8910 | 7.8380 | +0.67% | +3.18 | +1.25 to +5.06 | 43/60 | +0.22 |
| Knott's Berry Farm | Sparse v4 | 58 | 368,642 | 4.3576 | 4.3122 | +1.04% | +2.72 | +0.52 to +5.10 | 37/57 | +0.15 |
| SeaWorld San Diego | v4 | 59 | 218,035 | 2.9111 | 2.9474 | -1.25% | -2.18 | -5.19 to +0.60 | 25/59 | -0.08 |
| SeaWorld Orlando | v4 | 59 | 245,310 | 6.7991 | 6.7680 | +0.46% | +1.87 | -0.48 to +4.33 | 34/59 | +0.37 |
| Six Flags Magic Mountain | Sparse v4 | 46 | 552,068 | 2.2734 | 2.2177 | +2.45% | +3.34 | +1.63 to +5.18 | 26/45 | +0.40 |
| Six Flags Discovery Kingdom | Sparse v4 | 28 | 169,005 | 2.8827 | 2.8257 | +1.98% | +3.42 | -1.96 to +8.66 | 16/28 | +0.67 |
| Busch Gardens Tampa Bay | v4 | 59 | 301,326 | 4.0562 | 4.0380 | +0.45% | +1.09 | +0.30 to +1.85 | 40/59 | +0.34 |
| Cedar Point | Sparse v4 | 23 | 177,611 | 6.9663 | 6.8600 | +1.53% | +6.37 | -0.35 to +13.67 | 15/23 | -0.12 |
| Dollywood | Zero schedule | 47 | 305,925 | 5.0140 | 4.9606 | +1.06% | +3.20 | +1.32 to +4.99 | 29/47 | +0.60 |
| Hersheypark | Zero schedule | 30 | 451,729 | 2.5578 | 2.5557 | +0.08% | +0.13 | -8.64 to +5.65 | 24/29 | -0.00 |

### Original held-out days by interval

| Park | 5 min | 15 min | 30 min | 1 h | 2 h | 4 h | 6 h | 8 h | 10 h | All nine |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Disney California Adventure | -0.02% | +0.63% | +0.46% | +0.11% | +0.11% | +0.10% | +0.35% | +0.14% | +0.10% | +0.24% |
| Magic Kingdom | -0.01% | +0.24% | +0.61% | +0.33% | +0.34% | +0.56% | +0.85% | +0.82% | +1.11% | +0.51% |
| Disney's Animal Kingdom | -0.02% | +1.52% | +1.15% | +1.64% | +1.10% | +0.96% | +1.95% | -0.21% | +0.18% | +1.16% |
| Disney's Hollywood Studios | -0.07% | +1.10% | +0.89% | +0.42% | +0.50% | +0.37% | +0.44% | -0.09% | +1.61% | +0.57% |
| EPCOT | +0.04% | +0.58% | +1.13% | +1.90% | +1.58% | +1.48% | +1.55% | +1.18% | +1.06% | +1.32% |
| Universal Studios Hollywood | -0.12% | +0.28% | +0.99% | +1.21% | +0.92% | +1.49% | +3.41% | +0.81% | +1.56% | +1.26% |
| Universal Studios Florida | -0.06% | -0.35% | +0.49% | +0.90% | +0.52% | +0.15% | +1.91% | +0.03% | +1.53% | +0.53% |
| Universal Islands of Adventure | -0.03% | +0.51% | +0.83% | +0.93% | +0.85% | +1.10% | +1.46% | +1.32% | +1.77% | +0.99% |
| Universal Epic Universe | +0.00% | +0.47% | +0.92% | +0.85% | +0.40% | +0.67% | +1.01% | +0.37% | +1.35% | +0.69% |
| Knott's Berry Farm | +0.00% | +0.05% | +0.84% | +1.03% | +1.44% | +0.53% | +1.13% | +2.21% | +2.85% | +1.12% |
| SeaWorld San Diego | -1.18% | +0.07% | -4.24% | -0.41% | -0.68% | +0.48% | -0.13% | -0.77% | +0.54% | -0.67% |
| SeaWorld Orlando | +0.52% | +0.22% | -0.11% | +0.85% | +0.66% | +1.35% | +0.70% | +0.14% | +1.10% | +0.63% |
| Six Flags Magic Mountain | -1.23% | +0.23% | +0.17% | +3.29% | +3.87% | +2.02% | +1.25% | +2.20% | +2.81% | +2.14% |
| Six Flags Discovery Kingdom | +0.00% | -0.49% | -1.13% | +2.03% | +4.18% | +3.25% | +3.52% | +10.36% | — | +2.46% |
| Busch Gardens Tampa Bay | -0.05% | +0.38% | +0.31% | +0.54% | +0.48% | +1.25% | +0.78% | +0.88% | +0.57% | +0.64% |
| Cedar Point | -0.11% | +0.43% | +1.44% | +1.19% | +2.27% | +0.74% | +1.21% | +1.77% | +3.60% | +1.40% |
| Dollywood | -0.03% | +1.02% | +1.46% | +1.31% | +0.51% | -0.10% | +1.00% | +1.20% | +1.89% | +0.85% |
| Hersheypark | +1.10% | -1.26% | -2.87% | +0.38% | +1.59% | +2.43% | +5.26% | +7.23% | +10.13% | +1.60% |

### Original held-out days during spikes

Average precision (AP) measures how well the scores rank upcoming spikes. A spike is a rise of at least 15 minutes above the origin for two consecutive readings. The baseline proxy ranks windows by the highest of the lower probabilities in each adjacent pair. Only windows with continuous numeric observations qualify. Endpoint MAE is measured at the end of windows in which a spike occurred, including those where waits fell again.

| Park | 30 min positive windows | Base AP 30 | Joint AP 30 | AP Δ 15 (pp) | AP Δ 30 (pp) | AP Δ 60 (pp) | Base MAE 30 | Joint MAE 30 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Disney California Adventure | 16,204 | 55.42% | 55.95% | +0.59 | +0.53 | +0.90 | 12.805 | 12.657 |
| Magic Kingdom | 14,339 | 48.93% | 50.76% | +2.15 | +1.83 | +1.70 | 10.191 | 10.016 |
| Disney's Animal Kingdom | 4,178 | 38.92% | 40.13% | +0.72 | +1.21 | +1.30 | 15.102 | 15.638 |
| Disney's Hollywood Studios | 10,043 | 49.66% | 50.98% | +0.83 | +1.32 | +1.20 | 15.138 | 14.954 |
| EPCOT | 7,658 | 47.76% | 50.40% | +3.23 | +2.65 | +1.90 | 14.463 | 14.685 |
| Universal Studios Hollywood | 7,570 | 40.16% | 42.11% | +1.58 | +1.95 | +1.36 | 13.980 | 13.456 |
| Universal Studios Florida | 8,501 | 42.36% | 43.66% | +1.30 | +1.30 | +1.38 | 16.330 | 16.514 |
| Universal Islands of Adventure | 10,345 | 42.22% | 43.25% | +0.34 | +1.03 | +2.31 | 16.670 | 16.389 |
| Universal Epic Universe | 10,571 | 48.20% | 50.24% | +1.64 | +2.04 | +1.49 | 18.530 | 17.713 |
| Knott's Berry Farm | 5,140 | 29.25% | 30.06% | +0.40 | +0.81 | +1.17 | 24.083 | 24.029 |
| SeaWorld San Diego | 1,501 | 12.90% | 13.84% | +0.62 | +0.95 | +0.81 | 25.330 | 24.750 |
| SeaWorld Orlando | 5,646 | 40.11% | 45.18% | +4.05 | +5.07 | +4.03 | 23.115 | 22.909 |
| Six Flags Magic Mountain | 3,621 | 26.63% | 31.33% | +3.57 | +4.70 | +5.11 | 24.909 | 23.474 |
| Six Flags Discovery Kingdom | 1,268 | 17.91% | 23.05% | +2.47 | +5.13 | +5.24 | 28.470 | 25.674 |
| Busch Gardens Tampa Bay | 3,389 | 28.53% | 32.38% | +3.82 | +3.85 | +2.41 | 23.995 | 24.035 |
| Cedar Point | 3,802 | 35.43% | 36.30% | +0.52 | +0.88 | +1.17 | 26.724 | 25.053 |
| Dollywood | 4,172 | 31.58% | 32.68% | +1.28 | +1.09 | +0.47 | 17.564 | 17.463 |
| Hersheypark | 2,270 | 13.13% | 19.54% | +3.09 | +6.41 | +7.73 | 28.718 | 27.057 |

## Newer operating days

| Park | Baseline | Days | Pairs | Baseline MAE | Joint MAE | Reduction | Seconds saved | 95% interval in seconds | Days won | Coverage Δ (pp) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Disney California Adventure | v4 | 30 | 335,571 | 4.6329 | 4.6414 | -0.18% | -0.51 | -1.69 to +0.58 | 17/30 | +0.02 |
| Magic Kingdom | v4 | 21 | 314,010 | 4.1107 | 4.0881 | +0.55% | +1.36 | +0.58 to +2.18 | 16/21 | +0.07 |
| Disney's Animal Kingdom | v4 | 30 | 83,524 | 5.4052 | 5.3240 | +1.50% | +4.87 | +2.62 to +7.12 | 26/30 | -0.15 |
| Disney's Hollywood Studios | v4 | 29 | 145,761 | 7.0501 | 6.9827 | +0.96% | +4.04 | +2.27 to +5.90 | 24/29 | +0.02 |
| EPCOT | v4 | 29 | 193,251 | 5.2377 | 5.1225 | +2.20% | +6.91 | +5.21 to +8.60 | 27/29 | +0.07 |
| Universal Studios Hollywood | v4 | 25 | 160,076 | 5.3240 | 5.3909 | -1.26% | -4.01 | -6.62 to -1.56 | 5/24 | -0.03 |
| Universal Studios Florida | v4 | 24 | 109,538 | 5.9433 | 6.0015 | -0.98% | -3.49 | -5.96 to -0.98 | 7/24 | +0.06 |
| Universal Islands of Adventure | v4 | 25 | 187,694 | 5.5197 | 5.6312 | -2.02% | -6.69 | -10.16 to -2.85 | 4/25 | +0.15 |
| Universal Epic Universe | v4 | 25 | 135,653 | 6.7219 | 6.6966 | +0.38% | +1.52 | -1.21 to +4.19 | 15/25 | +0.39 |
| Knott's Berry Farm | Sparse v4 | 14 | 100,459 | 3.3959 | 3.4356 | -1.17% | -2.39 | -4.26 to -0.64 | 3/14 | +0.13 |
| SeaWorld San Diego | v4 | 14 | 66,500 | 1.2608 | 1.2784 | -1.40% | -1.06 | -3.38 to +0.88 | 9/14 | -0.01 |
| SeaWorld Orlando | v4 | 15 | 55,381 | 7.1343 | 7.1482 | -0.19% | -0.83 | -4.06 to +1.91 | 9/15 | +0.41 |
| Six Flags Magic Mountain | Sparse v4 | 13 | 153,258 | 1.0761 | 1.0460 | +2.79% | +1.80 | +0.27 to +3.63 | 8/12 | +1.03 |
| Six Flags Discovery Kingdom | Sparse v4 | 7 | 22,410 | 2.0426 | 2.0118 | +1.51% | +1.85 | -1.19 to +5.89 | 3/6 | +0.26 |
| Busch Gardens Tampa Bay | v4 | 14 | 55,443 | 4.7406 | 4.8166 | -1.60% | -4.56 | -8.19 to -1.67 | 4/14 | -0.27 |
| Dollywood | Zero schedule | 15 | 68,939 | 5.1527 | 5.2148 | -1.21% | -3.73 | -7.09 to -0.90 | 3/15 | +0.18 |
| Hersheypark | Zero schedule | 8 | 81,913 | 2.2239 | 2.2875 | -2.86% | -3.82 | -9.14 to +2.35 | 5/8 | -0.04 |

### Newer operating days by interval

| Park | 5 min | 15 min | 30 min | 1 h | 2 h | 4 h | 6 h | 8 h | 10 h | All nine |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Disney California Adventure | -0.06% | +0.65% | +0.17% | -0.48% | -0.83% | -1.23% | -1.18% | -0.79% | -0.55% | -0.51% |
| Magic Kingdom | -0.14% | +0.08% | +0.44% | +0.62% | +0.94% | +1.17% | +1.69% | +1.39% | +2.36% | +0.87% |
| Disney's Animal Kingdom | -0.01% | +0.92% | +0.56% | +2.10% | +2.08% | +1.64% | +3.07% | +1.18% | +1.91% | +1.61% |
| Disney's Hollywood Studios | +0.03% | +1.18% | +0.98% | +1.02% | +0.68% | +0.76% | +0.94% | +0.36% | +2.78% | +0.91% |
| EPCOT | +0.27% | +2.41% | +2.80% | +2.12% | +1.62% | +3.46% | +2.73% | +2.55% | +2.62% | +2.42% |
| Universal Studios Hollywood | -0.39% | +0.43% | -0.64% | -1.29% | -2.51% | -3.59% | -2.85% | -2.70% | -2.22% | -1.94% |
| Universal Studios Florida | +0.00% | +0.06% | +0.38% | -1.22% | -2.44% | -1.68% | -2.06% | -2.57% | +0.91% | -1.22% |
| Universal Islands of Adventure | +0.09% | -0.56% | -1.90% | -2.34% | -2.54% | -2.51% | -1.78% | -0.78% | +0.50% | -1.79% |
| Universal Epic Universe | +0.11% | +0.48% | +0.89% | +0.53% | -0.27% | -0.56% | +1.10% | +0.43% | +0.66% | +0.32% |
| Knott's Berry Farm | +0.17% | -0.32% | -0.05% | -1.62% | -1.62% | -2.04% | +0.42% | +1.62% | +5.33% | -0.53% |
| SeaWorld San Diego | +0.00% | +1.69% | +0.08% | -2.57% | -3.36% | +3.46% | +2.96% | +2.44% | -0.78% | +0.43% |
| SeaWorld Orlando | -0.05% | -0.59% | -0.25% | +0.10% | -0.13% | -1.80% | -1.92% | -4.11% | -4.76% | -1.01% |
| Six Flags Magic Mountain | -10.38% | +0.55% | +1.24% | +3.58% | +3.95% | +4.41% | +3.93% | +1.79% | -23.82% | +2.43% |
| Six Flags Discovery Kingdom | +0.00% | -4.60% | -4.61% | +3.58% | +4.04% | -0.11% | +4.98% | — | — | +1.47% |
| Busch Gardens Tampa Bay | -0.05% | -0.30% | +0.03% | -2.64% | -2.73% | +0.50% | +3.83% | +3.82% | +0.99% | -0.01% |
| Dollywood | +0.07% | -0.24% | -0.68% | -1.18% | -2.12% | -1.69% | -1.29% | -2.24% | -3.71% | -1.31% |
| Hersheypark | -0.17% | +2.16% | -2.07% | -3.54% | -4.04% | -1.14% | -1.56% | -1.63% | — | -2.29% |

### Newer operating days during spikes

Average precision (AP) measures how well the scores rank upcoming spikes. A spike is a rise of at least 15 minutes above the origin for two consecutive readings. The baseline proxy ranks windows by the highest of the lower probabilities in each adjacent pair. Only windows with continuous numeric observations qualify. Endpoint MAE is measured at the end of windows in which a spike occurred, including those where waits fell again.

| Park | 30 min positive windows | Base AP 30 | Joint AP 30 | AP Δ 15 (pp) | AP Δ 30 (pp) | AP Δ 60 (pp) | Base MAE 30 | Joint MAE 30 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Disney California Adventure | 7,856 | 54.98% | 55.45% | +0.42 | +0.47 | +0.61 | 10.552 | 10.357 |
| Magic Kingdom | 5,115 | 47.08% | 48.51% | +1.62 | +1.43 | +1.81 | 12.453 | 12.221 |
| Disney's Animal Kingdom | 1,686 | 29.14% | 30.32% | +1.40 | +1.18 | +1.43 | 15.905 | 16.263 |
| Disney's Hollywood Studios | 4,997 | 46.73% | 48.43% | +0.74 | +1.70 | +2.25 | 14.501 | 14.516 |
| EPCOT | 3,956 | 41.42% | 43.91% | +3.41 | +2.49 | +1.86 | 15.197 | 15.416 |
| Universal Studios Hollywood | 2,857 | 28.80% | 27.90% | -0.20 | -0.90 | -0.69 | 15.890 | 15.492 |
| Universal Studios Florida | 2,649 | 37.59% | 37.82% | +0.36 | +0.22 | +1.75 | 14.149 | 14.232 |
| Universal Islands of Adventure | 4,114 | 36.91% | 38.53% | +0.13 | +1.62 | +2.77 | 13.376 | 12.859 |
| Universal Epic Universe | 3,715 | 52.02% | 53.64% | +0.56 | +1.62 | +1.44 | 16.833 | 15.672 |
| Knott's Berry Farm | 1,034 | 28.06% | 29.41% | +1.08 | +1.35 | +0.85 | 23.946 | 23.951 |
| SeaWorld San Diego | 257 | 21.17% | 24.29% | +1.81 | +3.12 | +2.18 | 14.455 | 14.202 |
| SeaWorld Orlando | 1,724 | 46.40% | 49.31% | +1.99 | +2.91 | +3.11 | 18.477 | 18.794 |
| Six Flags Magic Mountain | 405 | 12.23% | 15.64% | +1.35 | +3.41 | +5.21 | 20.481 | 20.691 |
| Six Flags Discovery Kingdom | 98 | 6.33% | 7.61% | +0.79 | +1.28 | +1.77 | 21.173 | 21.173 |
| Busch Gardens Tampa Bay | 1,119 | 31.41% | 34.43% | +2.51 | +3.02 | +4.24 | 15.036 | 14.964 |
| Dollywood | 902 | 32.03% | 31.06% | -0.25 | -0.97 | -0.08 | 17.012 | 16.696 |
| Hersheypark | 469 | 16.84% | 22.37% | +3.05 | +5.53 | +4.22 | 25.085 | 21.759 |

## Method and local files

The original 16 v4 checkpoints include four experimental models with sparse show schedules. Dollywood and Hersheypark had no usable opening schedules and no saved v4. Their v3 weights were copied into v4 with zero schedule weights. A numerical equivalence check covered immediate and multi-horizon probabilities. These two comparisons measure improvement over the unscheduled model. They are excluded from the saved-v4 totals.

Training used the original catalog and disjoint day assignments for each park. The standalone head learned spike probability, magnitude, duration and a wait adjustment for up to 30 epochs. Joint training then updated the full model for up to 20 epochs, including dense five-minute supervision. Both phases selected by validation loss with five epochs of patience, using seed 42. The directed graph was omitted. No model was activated or published.

The evaluator recomputes both models on the same archive, preserving the standard availability decoder across intermediate five-minute steps. Each pair needs an observed origin and target and numeric wait predictions from both models. Numeric coverage is also shown because the joint model can change availability. Day-level 95% intervals use 10,000 paired bootstrap resamples. They exclude training-seed uncertainty and do not correct for multiple parks. Treat small samples and intervals spanning zero cautiously.

Each local folder under `data/<park>/spikes-v5/` contains the frozen head, joint checkpoint, source record and JSON results. The full numeric export is [available as CSV](parks-joint-spikes.csv).

| Park | Rides | Source epoch | Head epoch | Joint epoch | Later date range | Local checkpoint |
|---|---:|---:|---:|---:|---:|---:|
| Disney California Adventure | 22 | 8 | 13 | 13 | 2026-11-21 to 2026-12-20 | [california-adventure](../data/california-adventure/spikes-v5/joint.pt) |
| Magic Kingdom | 28 | 7 | 30 | 4 | 2026-11-30 to 2026-12-20 | [magic-kingdom](../data/magic-kingdom/spikes-v5/joint.pt) |
| Disney's Animal Kingdom | 6 | 8 | 12 | 16 | 2026-11-22 to 2026-12-21 | [animal-kingdom](../data/animal-kingdom/spikes-v5/joint.pt) |
| Disney's Hollywood Studios | 9 | 7 | 29 | 9 | 2026-11-22 to 2026-12-20 | [hollywood-studios](../data/hollywood-studios/spikes-v5/joint.pt) |
| EPCOT | 13 | 8 | 30 | 17 | 2026-11-22 to 2026-12-20 | [epcot](../data/epcot/spikes-v5/joint.pt) |
| Universal Studios Hollywood | 25 | 8 | 6 | 17 | 2026-11-22 to 2026-12-20 | [universal-studios-hollywood](../data/universal-studios-hollywood/spikes-v5/joint.pt) |
| Universal Studios Florida | 24 | 7 | 8 | 16 | 2026-11-27 to 2026-12-21 | [universal-studios-florida](../data/universal-studios-florida/spikes-v5/joint.pt) |
| Universal Islands of Adventure | 22 | 8 | 23 | 14 | 2026-11-27 to 2026-12-21 | [islands-of-adventure](../data/islands-of-adventure/spikes-v5/joint.pt) |
| Universal Epic Universe | 12 | 3 | 21 | 18 | 2026-11-27 to 2026-12-21 | [epic-universe](../data/epic-universe/spikes-v5/joint.pt) |
| Knott's Berry Farm | 51 | 8 | 12 | 6 | 2026-12-04 to 2026-12-20 | [knotts-berry-farm](../data/knotts-berry-farm/spikes-v5/joint.pt) |
| SeaWorld San Diego | 15 | 8 | 17 | 17 | 2026-12-04 to 2026-12-20 | [seaworld-san-diego](../data/seaworld-san-diego/spikes-v5/joint.pt) |
| SeaWorld Orlando | 22 | 8 | 21 | 18 | 2026-12-05 to 2026-12-21 | [seaworld-orlando](../data/seaworld-orlando/spikes-v5/joint.pt) |
| Six Flags Magic Mountain | 51 | 8 | 12 | 18 | 2026-12-03 to 2026-12-20 | [six-flags-magic-mountain](../data/six-flags-magic-mountain/spikes-v5/joint.pt) |
| Six Flags Discovery Kingdom | 41 | 6 | 18 | 18 | 2026-12-04 to 2026-12-20 | [six-flags-discovery-kingdom](../data/six-flags-discovery-kingdom/spikes-v5/joint.pt) |
| Busch Gardens Tampa Bay | 31 | 6 | 9 | 6 | 2026-12-05 to 2026-12-21 | [busch-gardens-tampa-bay](../data/busch-gardens-tampa-bay/spikes-v5/joint.pt) |
| Cedar Point | 28 | 8 | 30 | 13 | — | [cedar-point](../data/cedar-point/spikes-v5/joint.pt) |
| Dollywood | 38 | 78 | 24 | 6 | 2026-12-05 to 2026-12-21 | [dollywood](../data/dollywood/spikes-v5/joint.pt) |
| Hersheypark | 70 | 39 | 29 | 19 | 2026-12-05 to 2026-12-21 | [hersheypark](../data/hersheypark/spikes-v5/joint.pt) |

For a fresh local run, use a new run name. The following example uses the existing Magic Kingdom v4 checkpoint and local archive.

```powershell
.venv/Scripts/python.exe -m ml.park_spikes train magic-kingdom --run spikes-repeat
.venv/Scripts/python.exe -m ml.park_spikes test magic-kingdom --run spikes-repeat
.venv/Scripts/python.exe -m ml.park_spikes future magic-kingdom --run spikes-repeat
```
