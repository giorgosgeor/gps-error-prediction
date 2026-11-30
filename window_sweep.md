# How long must the board stand still?

Same data, split and training as `train.py`; only the length of the board's own average changes (`--hist-window`). History network = int8, as on the board. Rule = distance from that average.

| Board's average over | Test minutes | Network MAE (m) | Network R² | Rule MAE (m) | Rule R² | Fitted rule R² |
|---|---|---|---|---|---|---|
| 5 min | 853 | 1.00 | 0.17 | 1.18 | -0.10 | 0.19 |
| 10 min | 853 | 0.95 | 0.26 | 1.08 | 0.11 | 0.29 |
| 15 min | 853 | 0.94 | 0.30 | 1.04 | 0.18 | 0.33 |
| 20 min | 853 | 0.92 | 0.34 | 1.00 | 0.25 | 0.37 |
| 30 min | 853 | 0.86 | 0.41 | 0.93 | 0.35 | 0.44 |
| 1 h | 853 | 0.79 | 0.55 | 0.81 | 0.54 | 0.58 |
| 1.5 h | 853 | 0.76 | 0.58 | 0.77 | 0.60 | 0.62 |
| 2 h (used) | 853 | 0.71 | 0.63 | 0.73 | 0.65 | 0.66 |
| 3 h | 853 | 0.69 | 0.67 | 0.70 | 0.69 | 0.69 |
| 4 h | 853 | 0.66 | 0.69 | 0.69 | 0.71 | 0.71 |
| 6 h | 853 | 0.64 | 0.71 | 0.63 | 0.75 | 0.75 |

Always guessing the training average: MAE 1.07 m. Fitted rule = a + b x distance, two numbers fitted on the training minutes (for 5 min: 1.09 m + 0.60 x distance). With a short average the plain distance is usually too small, because the average drifts along with the error. The fit adds about a metre and shrinks large distances; the network learns much the same, which is where its lead over the plain rule comes from.

## Why short averages don't work

RMS distance between the true position and the position averaged over each length (back-to-back blocks over the whole recording):

| Averaged over | Blocks | RMS (m) | If the error were random (m) |
|---|---|---|---|
| one reading (10 s) | 25593 | 2.84 | 2.84 |
| 30 s | 8530 | 2.78 | 1.64 |
| 1 min | 4264 | 2.67 | 1.16 |
| 2 min | 2131 | 2.46 | 0.82 |
| 5 min | 853 | 2.13 | 0.52 |
| 10 min | 426 | 1.88 | 0.37 |
| 20 min | 213 | 1.61 | 0.26 |
| 30 min | 142 | 1.45 | 0.21 |
| 1 h | 71 | 1.21 | 0.15 |
| 2 h | 35 | 1.02 | 0.11 |
| 4 h | 17 | 0.71 | 0.07 |

The error drifts slowly (reflections change over tens of minutes), so a short average drifts with it. Random noise would shrink with the square root of the number of readings; this error doesn't.
