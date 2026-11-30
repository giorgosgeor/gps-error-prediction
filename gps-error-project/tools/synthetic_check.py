"""Sanity check with SYNTHETIC data: does the pipeline find a pattern when one exists?

Keeps the real inputs of a recording (satellites, SNR, HDOP, weather, time) but replaces
each position with a made-up one whose error depends on those inputs:
    error = 2.0 + 0.6*z(HDOP) - 0.5*z(SNR) + 0.6*sin(sidereal phase) + noise(sd 0.35 m)
The noise caps the best possible R2 at about 0.70. Then run train.py on the output.

This is a check of the method, not a measurement: label it as synthetic wherever it is shown.

usage: python tools/synthetic_check.py data/gps_recording.csv data/synthetic_planted.csv
       python tools/train.py data/synthetic_planted.csv --out results_synthetic
"""
import sys

import numpy as np
import pandas as pd

SIDEREAL_DAY_S = 86164.0905
EARTH_R = 6371000.0


def main(src, dst, seed=42):
    rng = np.random.default_rng(seed)
    c = pd.read_csv(src)
    t = pd.to_datetime(c["gps_utc"], utc=True)
    fix = c["fix_q"] > 0

    def z(s):
        return (s - s[fix].mean()) / s[fix].std()

    phase = 2 * np.pi * ((t.astype("int64") / 1e9) % SIDEREAL_DAY_S) / SIDEREAL_DAY_S
    err = (2.0 + 0.6 * z(c["hdop"]).clip(-2, 4) - 0.5 * z(c["snr_mean"])
           + 0.6 * np.sin(phase) + rng.normal(0, 0.35, len(c))).clip(0.1)
    direction = rng.uniform(0, 2 * np.pi, len(c))
    lat0, lon0 = 35.0, 33.0
    c["lat"] = np.where(fix, lat0 + np.degrees(err * np.sin(direction) / EARTH_R), np.nan).round(7)
    c["lon"] = np.where(fix, lon0 + np.degrees(err * np.cos(direction)
                                               / (EARTH_R * np.cos(np.radians(lat0)))), np.nan).round(7)
    c.to_csv(dst, index=False)
    print(f"Wrote {dst}: planted error mean {err[fix].mean():.2f} m, sd {err[fix].std():.2f} m (SYNTHETIC)")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2])
