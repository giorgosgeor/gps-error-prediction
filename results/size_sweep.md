# Network size sweep

Same data, split and training as `train.py` (13 inputs); only `--hidden` changes.
The validation loss is on the last eighth of the training period (lower is better,
1.0 = always guessing the training average). Test scores are for the float network.
A size would be chosen by validation, never by test.

| Hidden layers | Best validation loss | Test MAE (m) | Test RMSE (m) | Test R² |
|---|---|---|---|---|
| 4 (lowest validation loss) | 0.796 | 1.14 | 1.51 | 0.07 |
| 8 | 0.812 | 1.16 | 1.53 | 0.05 |
| 16, 8 (used) | 0.802 | 1.16 | 1.56 | 0.01 |
| 32, 16 | 0.865 | 1.19 | 1.57 | -0.01 |
| 64, 32 | 0.882 | 1.17 | 1.55 | 0.01 |
| 32, 16, 8 | 0.817 | 1.13 | 1.53 | 0.05 |
| 128, 64 | 0.927 | 1.17 | 1.55 | 0.02 |

Every size lands near R² = 0: the inputs, not the network size, limit the estimate.
Reproduce with e.g. `python tools/train.py data/gps_recording.csv --hidden 32,16 --out sweep`.
