# Results

- Data: 25,593 usable positions over 71.11 h from 1 file(s)
- Split by time: first 80% for training (20,474 rows), last 20% for testing (5,119 rows), split at 2026-11-28T23:53:00+00:00
- True position = average of the training rows only (no test data used)

## Predicting the current error (machine learning)

Inputs: sats_used, sats_view, sats_tracked, snr_mean, n_strong, hdop, pdop, vdop, speed_kmh, hour_sin, hour_cos, sid_sin, sid_cos

Network: 13 -> 16 -> 8 -> 1, ReLU, 344 weights + 25 biases, compacted to int8 = 444 bytes (2.12 KB model.json)

| Predictor (test period) | MAE (m) | RMSE (m) | R2 |
|---|---|---|---|
| Always the training average | 0.50 | 0.63 | -0.00 |
| Linear on HDOP only | 0.50 | 0.62 | 0.02 |
| Linear on all inputs | 0.28 | 0.35 | 0.68 |
| Network, all inputs (float) | 0.28 | 0.35 | 0.69 |
| Network (int8, on the board) | 0.28 | 0.35 | 0.69 |

## FFT

Strongest cycles in the error (hours): 3.09, 0.19, 0.26

## Day-to-day shift

The error pattern one day later matches best at a shift of -3.00 min (correlation 0.018, vs 0.002 at exactly 24 h). GPS satellites repeat every sidereal day, -3.93 min from 24 h.

## Forecasting the error ahead (ARIMA)

Model: ARIMA(6,0,0) on 1-minute averages of the east and north error.

| Mean forecast error (m) | 1 min | 5 min | 15 min | 30 min |
|---|---|---|---|---|
| ARIMA(6,0,0) | 0.56 | 0.56 | 0.56 | 0.56 |
| Persistence (last minute) | 0.80 | 0.80 | 0.82 | 0.80 |
| No correction (offset 0) | 0.56 | 0.56 | 0.56 | 0.56 |
| Same time yesterday (sidereal) | 0.83 | 0.83 | 0.83 | 0.83 |
