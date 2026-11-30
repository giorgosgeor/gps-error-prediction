# Results

- Data: 25,593 usable positions over 71.11 h from 1 file(s)
- Split by time: first 80% for training (20,474 rows), last 20% for testing (5,119 rows), split at 2026-11-28T23:53:00+00:00
- True position = average of the training rows only (no test data used)

## Predicting the current error (machine learning)

Inputs: sats_used, sats_view, sats_tracked, snr_mean, n_strong, hdop, pdop, vdop, speed_kmh, hour_sin, hour_cos, sid_sin, sid_cos

Network: 13 -> 16 -> 8 -> 1, ReLU, 344 weights + 25 biases, compacted to int8 = 444 bytes (2.14 KB model.json)

| Predictor (test period) | MAE (m) | RMSE (m) | R2 |
|---|---|---|---|
| Always the training average | 1.16 | 1.57 | -0.00 |
| Linear on HDOP only | 1.15 | 1.55 | 0.02 |
| Linear on all inputs | 1.22 | 1.59 | -0.03 |
| Network, all inputs (float) | 1.16 | 1.56 | 0.01 |
| Network (int8, on the board) | 1.16 | 1.56 | 0.01 |

## FFT

Strongest cycles in the error (hours): 3.95, 14.23, 1.15

## Day-to-day shift

The error pattern one day later matches best at a shift of -4.07 min (correlation 0.232, vs 0.105 at exactly 24 h). GPS satellites repeat every sidereal day, -3.93 min from 24 h.

## History network (board standing still for 120 min)

Extra inputs: where the GPS puts the board this minute and in the last 3 minutes, compared with the board's own 120-minute average position. Target: the error of each minute's average position. 853 test minutes.

| Predictor (test minutes) | MAE (m) | RMSE (m) | R2 |
|---|---|---|---|
| Always the training average | 1.06 | 1.43 | -0.00 |
| Distance from the 120-min average | 0.73 | 0.85 | 0.65 |
| History network (float) | 0.71 | 0.87 | 0.63 |
| History network (int8, on the board) | 0.71 | 0.87 | 0.63 |
