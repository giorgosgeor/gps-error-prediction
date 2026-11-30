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

## Forecasting the error ahead (ARIMA)

Model: ARIMA(3,0,0) on 1-minute averages of the east and north error.

| Mean forecast error (m) | 1 min | 5 min | 15 min | 30 min |
|---|---|---|---|---|
| ARIMA(3,0,0) | 1.53 | 2.11 | 2.24 | 2.27 |
| Persistence (last minute) | 1.68 | 2.59 | 2.74 | 2.97 |
| No correction (offset 0) | 2.26 | 2.26 | 2.26 | 2.27 |
| Same time yesterday (sidereal) | 2.94 | 2.93 | 2.94 | 2.92 |
