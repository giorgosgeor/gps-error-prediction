#!/usr/bin/env python3
"""
train.py - train and test the GPS error models, and export the network for the board.

    pip install numpy pandas matplotlib
    python tools/train.py                       # uses every data/gps_*.csv
    python tools/train.py data/gps_2026111*.csv

Everything it makes goes into results/:
    model.json     the compacted network -> copy it onto the ESP32
    results.png    the performance figures for the report
    summary.md     the numbers, ready to paste into the report
    metrics.json   the same numbers for code

What it does
  1. Splits the log by TIME: the first 80% trains, the last 20% tests.
     (Never a random split: neighbouring seconds are almost identical, so a
     random split would leak test data into training and flatter the model.)
  2. ML  - a tiny neural network predicts how far off the GPS is right now,
           from what the board knows live: satellites, signal strength, HDOP
           and time. Compared against simple baselines, then compacted
           to 8-bit integers (int8) for the board.
  3. FFT - finds repeating cycles in the error (expect about one day).
  4. Day-to-day shift - checks the error pattern repeats about 4 minutes
           earlier each day, as the GPS satellites' orbits do.
  5. History network - for a board that stands still: also gives the network the
           board's own 2-hour average position. Exported as model_hist.json.
"""
import argparse
import datetime as dt
import glob
import json
import math
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from quick_check import (BLUE, BLUE_LIGHT, EARTH_R, INK, INK_2, SPINE, SURFACE,  # noqa: E402
                         load, style_axes)

ORANGE, AQUA, YELLOW, GRAY = "#eb6834", "#1baf7a", "#eda100", "#a3a29c"

# Inputs the board can compute live. The board's main.py builds the same names.
CANDIDATES = ["sats_used", "sats_view", "sats_tracked", "snr_mean", "snr_max", "n_strong",
              "hdop", "pdop", "vdop", "speed_kmh",
              "hour_sin", "hour_cos", "sid_sin", "sid_cos"]
SIDEREAL_DAY_E4 = 861640905          # 86164.0905 s x 1e4 (same constant as board/gps.py)
SIDEREAL_DAY_S = 86164.0905


# ---------------------------------------------------------------- data prep

def add_time_features(df):
    """Same formulas as board/gps.py time_features()."""
    unix = ((df["t"] - pd.Timestamp("1970-01-01", tz="UTC")) // pd.Timedelta(seconds=1)).astype("int64")
    a = 2 * np.pi * (unix % 86400) / 86400
    b = 2 * np.pi * ((unix * 10000) % SIDEREAL_DAY_E4) / SIDEREAL_DAY_E4
    df["hour_sin"], df["hour_cos"] = np.sin(a), np.cos(a)
    df["sid_sin"], df["sid_cos"] = np.sin(b), np.cos(b)
    return df


def add_offsets(fix, train_end):
    """East/north/up error in metres. The true position of each session is the
    average of its TRAINING rows only, so nothing from the test period is used."""
    parts = []
    k = math.pi / 180 * EARTH_R
    for _, g in fix.groupby("session"):
        g = g.copy()
        ref = g[g["t"] < train_end]
        if len(ref) < 60:
            ref = g                     # session only exists in the test period
        lat0, lon0, alt0 = ref["lat"].mean(), ref["lon"].mean(), ref["alt_m"].mean()
        g["east_m"] = (g["lon"] - lon0) * k * math.cos(math.radians(lat0))
        g["north_m"] = (g["lat"] - lat0) * k
        g["up_m"] = g["alt_m"] - alt0
        parts.append(g)
    out = pd.concat(parts).sort_values("t").reset_index(drop=True)
    out["horiz_err_m"] = np.hypot(out["east_m"], out["north_m"])
    return out


def regression_metrics(y, p):
    err = p - y
    ss_tot = float(((y - y.mean()) ** 2).sum())
    return {"MAE_m": float(np.abs(err).mean()), "RMSE_m": float(np.sqrt((err ** 2).mean())),
            "R2": float(1 - (err ** 2).sum() / ss_tot) if ss_tot > 0 else float("nan")}


# --------------------------------------------------------------- tiny network

class TinyMLP:
    """A small fully-connected network (ReLU hidden layers) trained with Adam, in numpy."""

    def __init__(self, sizes, seed=0):
        rng = np.random.default_rng(seed)
        self.W = [rng.normal(0, math.sqrt(2 / a), (a, b)) for a, b in zip(sizes[:-1], sizes[1:])]
        self.b = [np.zeros(b) for b in sizes[1:]]

    def forward(self, X, W=None, b=None):
        W, b = W or self.W, b or self.b
        acts = [X]
        h = X
        for i in range(len(W)):
            z = h @ W[i] + b[i]
            h = np.maximum(z, 0) if i < len(W) - 1 else z
            acts.append(h)
        return h[:, 0], acts

    def fit(self, X, y, Xv, yv, epochs=60, batch=256, lr=1e-3, patience=6, seed=0, weight_decay=1e-4,
            log=print):
        rng = np.random.default_rng(seed)
        params = self.W + self.b
        m = [np.zeros_like(p) for p in params]
        v = [np.zeros_like(p) for p in params]
        b1, b2, eps, step = 0.9, 0.999, 1e-8, 0
        best, best_state, bad = np.inf, None, 0
        history = []
        for ep in range(epochs):
            order = rng.permutation(len(X))
            for s in range(0, len(X), batch):
                idx = order[s:s + batch]
                yhat, acts = self.forward(X[idx])
                dz = (2.0 / len(idx)) * (yhat - y[idx])[:, None]
                grads_W, grads_b = [None] * len(self.W), [None] * len(self.W)
                for i in reversed(range(len(self.W))):
                    grads_W[i] = acts[i].T @ dz
                    grads_b[i] = dz.sum(0)
                    if i > 0:
                        dz = (dz @ self.W[i].T) * (acts[i] > 0)
                step += 1
                for j, (p, g) in enumerate(zip(params, grads_W + grads_b)):
                    m[j] = b1 * m[j] + (1 - b1) * g
                    v[j] = b2 * v[j] + (1 - b2) * g * g
                    p -= lr * (m[j] / (1 - b1 ** step)) / (np.sqrt(v[j] / (1 - b2 ** step)) + eps)
                    if j < len(self.W):
                        p -= lr * weight_decay * p        # keeps weights small: less memorising
            val = float(((self.forward(Xv)[0] - yv) ** 2).mean())
            history.append(val)
            if val < best - 1e-5:
                best, bad = val, 0
                best_state = ([w.copy() for w in self.W], [c.copy() for c in self.b])
            else:
                bad += 1
            log(f"    epoch {ep + 1:2d}  validation loss {val:.4f}{'  <- best' if bad == 0 else ''}")
            if bad >= patience:
                break
        self.W, self.b = best_state
        return history

    def quantized(self):
        """int8 weights with one scale per layer (what the board stores)."""
        q = []
        for W in self.W:
            scale = float(np.abs(W).max() / 127) or 1.0
            q.append((np.clip(np.round(W / scale), -127, 127).astype(np.int8), scale))
        return q


def fit_linear(X, y, ridge=1e-3):
    A = np.hstack([X, np.ones((len(X), 1))])
    coef = np.linalg.solve(A.T @ A + ridge * np.eye(A.shape[1]), A.T @ y)
    return lambda Z: np.hstack([Z, np.ones((len(Z), 1))]) @ coef


# ------------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser(description="Train/test the GPS error models and export the board network.")
    ap.add_argument("files", nargs="*", help="CSV files (default: all data/gps_*.csv)")
    ap.add_argument("--out", default="results")
    ap.add_argument("--hidden", default="16,8", help="hidden layer sizes, e.g. 16,8")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--no-show", action="store_true", help="don't open the figure window")
    ap.add_argument("--hist-window", type=int, default=120,
                    help="minutes of standing still the history network averages over")
    args = ap.parse_args()

    files = []
    for a in args.files:
        files += sorted(glob.glob(a)) if any(ch in a for ch in "*?[") else [a]
    files = files or sorted(glob.glob(os.path.join("data", "gps_*.csv")))
    if not files:
        sys.exit("No CSV files found. Log data with tools/logger.py first.")
    os.makedirs(args.out, exist_ok=True)
    t_start = time.time()

    df = load(files)
    fix = df[(df["fix_q"] >= 1) & df["lat"].notna() & df["lon"].notna() & (df["moved"] != 1)].copy()
    fix = fix[df.loc[fix.index, "gps_utc"].notna()].sort_values("t").reset_index(drop=True)
    if len(fix) < 2000:
        sys.exit(f"Only {len(fix)} usable rows. Log for at least a few hours (ideally 3-5 days) first.")
    split_i = int(0.8 * len(fix))
    train_end = fix["t"].iloc[split_i]
    e = add_time_features(add_offsets(fix, train_end))
    is_train = (e["t"] < train_end).to_numpy()
    hours = (e["t"].iloc[-1] - e["t"].iloc[0]).total_seconds() / 3600
    print(f"Read {len(df):,} rows from {len(files)} file(s); {len(e):,} usable positions over {hours:.1f} h.")
    print(f"Train: {e['t'].iloc[0]:%Y-%m-%d %H:%M} -> {train_end:%Y-%m-%d %H:%M} UTC ({is_train.sum():,} rows)")
    print(f"Test:  {train_end:%Y-%m-%d %H:%M} -> {e['t'].iloc[-1]:%Y-%m-%d %H:%M} UTC ({(~is_train).sum():,} rows)")
    metrics = {"data": {"files": [os.path.basename(f) for f in files], "rows": int(len(df)),
                        "usable_rows": int(len(e)), "hours": round(hours, 2),
                        "train_rows": int(is_train.sum()), "test_rows": int((~is_train).sum()),
                        "train_end_utc": train_end.isoformat()}}

    # ------------------------------------------------------------ 1-2. ML
    print("\n== Machine learning: predict the current GPS error from what the board knows ==")
    feats = []
    for c in CANDIDATES:
        col = e.loc[is_train, c] if c in e else pd.Series(dtype=float)
        if col.notna().mean() >= 0.5 and col.std() > 1e-9:
            feats.append(c)
    dropped = [c for c in CANDIDATES if c not in feats]
    print(f"Inputs ({len(feats)}): {', '.join(feats)}")
    if dropped:
        print(f"Not used (missing or constant): {', '.join(dropped)}")
    X_all = e[feats].to_numpy(float)
    x_mean = np.nanmean(X_all[is_train], 0)
    x_std = np.nanstd(X_all[is_train], 0)
    x_std[x_std < 1e-9] = 1.0
    Xn = (X_all - x_mean) / x_std
    Xn[~np.isfinite(Xn)] = 0.0                       # missing -> training average (as on the board)
    y_all = e["horiz_err_m"].to_numpy(float)
    y_mean, y_std = float(y_all[is_train].mean()), float(y_all[is_train].std())
    yn = (y_all - y_mean) / y_std

    tr_idx = np.where(is_train)[0]
    n_val = max(200, len(tr_idx) // 8)               # last part of the training period = validation
    fit_idx, val_idx = tr_idx[:-n_val], tr_idx[-n_val:]
    te_idx = np.where(~is_train)[0]
    y_te = y_all[te_idx]

    results = {}
    results["Always the training average"] = regression_metrics(y_te, np.full(len(te_idx), y_mean))
    hcol = feats.index("hdop") if "hdop" in feats else None
    if hcol is not None:
        lin_h = fit_linear(Xn[fit_idx][:, [hcol]], y_all[fit_idx])
        results["Linear on HDOP only"] = regression_metrics(y_te, lin_h(Xn[te_idx][:, [hcol]]))
    lin = fit_linear(Xn[fit_idx], y_all[fit_idx])
    results["Linear on all inputs"] = regression_metrics(y_te, lin(Xn[te_idx]))

    hidden = [int(h) for h in args.hidden.split(",") if h.strip()]
    sizes = [len(feats)] + hidden + [1]
    print(f"Training network {' -> '.join(map(str, sizes))} ...")
    net = TinyMLP(sizes, seed=0)
    net.fit(Xn[fit_idx], yn[fit_idx], Xn[val_idx], yn[val_idx], epochs=args.epochs)
    p_float = np.maximum(net.forward(Xn[te_idx])[0] * y_std + y_mean, 0)
    results["Network, all inputs (float)"] = regression_metrics(y_te, p_float)

    weather = [c for c in ("temp_c", "press_pa", "hum_pct") if c in feats]
    if weather:
        keep = [i for i, c in enumerate(feats) if c not in weather]
        print(f"Training the same network without the weather inputs ({', '.join(weather)}) for comparison ...")
        net_nw = TinyMLP([len(keep)] + hidden + [1], seed=0)
        net_nw.fit(Xn[fit_idx][:, keep], yn[fit_idx], Xn[val_idx][:, keep], yn[val_idx], epochs=args.epochs,
                   log=lambda s: None)
        p_nw = np.maximum(net_nw.forward(Xn[te_idx][:, keep])[0] * y_std + y_mean, 0)
        results["Network, no weather (float)"] = regression_metrics(y_te, p_nw)

    # The board gets whichever network did better on the VALIDATION slice (never chosen on the test set)
    cols = list(range(len(feats)))
    board_net, board_desc = net, "with all inputs"
    if weather:
        val_all = float(((net.forward(Xn[val_idx])[0] - yn[val_idx]) ** 2).mean())
        val_nw = float(((net_nw.forward(Xn[val_idx][:, keep])[0] - yn[val_idx]) ** 2).mean())
        if val_nw < val_all:
            cols, board_net, board_desc = keep, net_nw, "without weather inputs"
    board_feats = [feats[i] for i in cols]
    q = board_net.quantized()
    Wq = [w.astype(float) * s for w, s in q]
    p_int8 = np.maximum(board_net.forward(Xn[te_idx][:, cols], W=Wq)[0] * y_std + y_mean, 0)
    results["Network (int8, on the board)"] = regression_metrics(y_te, p_int8)

    n_w = sum(w.size for w in board_net.W)
    n_b = sum(b.size for b in board_net.b)
    print(f"\n  {'Predictor (test period)':<32}{'MAE':>8}{'RMSE':>8}{'R2':>8}")
    for name, r in results.items():
        print(f"  {name:<32}{r['MAE_m']:>7.2f}m{r['RMSE_m']:>7.2f}m{r['R2']:>8.2f}")
    print(f"\n  For the board: the network {board_desc}" + (" (better on the validation slice)" if weather else ""))

    model = {"version": 1, "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
             "target": "horizontal GPS error (m)", "features": board_feats,
             "x_mean": [round(float(x_mean[i]), 6) for i in cols], "x_std": [round(float(x_std[i]), 6) for i in cols],
             "y_mean": round(y_mean, 6), "y_std": round(y_std, 6),
             "layers": [{"w": w.T.astype(int).tolist(), "scale": s, "b": [round(float(v), 6) for v in b],
                         "act": "relu" if i < len(q) - 1 else "linear"}
                        for i, ((w, s), b) in enumerate(zip(q, board_net.b))],
             "test_MAE_m": round(results["Network (int8, on the board)"]["MAE_m"], 3)}
    model_path = os.path.join(args.out, "model.json")
    with open(model_path, "w") as f:
        json.dump(model, f, separators=(",", ":"))
    kb = os.path.getsize(model_path) / 1024
    sizes = [len(board_feats)] + hidden + [1]
    print(f"  Network size: {n_w} weights as int8 + {n_b} biases = {n_w + 4 * n_b} bytes of parameters")
    print(f"  Saved {model_path} ({kb:.1f} KB) -> copy it onto the board as model.json")
    metrics["ml"] = {"inputs": board_feats, "board_network": board_desc, "layers": sizes, "weights": n_w,
                     "biases": n_b, "param_bytes_int8": n_w + 4 * n_b, "model_json_kb": round(kb, 2),
                     "test": results}

    # ------------------------------------------------------------ regular grids
    full = pd.date_range(e["t"].iloc[0].floor("min"), e["t"].iloc[-1].ceil("min"), freq="60s")
    sec = e.set_index("t")[["east_m", "north_m"]]
    sec.index = sec.index.round("s")
    sec = sec[~sec.index.duplicated()]
    minute = sec.resample("60s").mean().reindex(full).interpolate(limit=10, limit_area="inside")

    # ------------------------------------------------------------ 3. FFT
    print("\n== FFT: repeating cycles in the error ==")
    fft_res = None
    if hours >= 12:
        sig = minute.fillna(0.0).to_numpy()
        sig = sig - sig.mean(0)
        win = np.hanning(len(sig))[:, None]
        spec = np.abs(np.fft.rfft(sig * win, axis=0)) ** 2
        power = spec.sum(1)
        freq = np.fft.rfftfreq(len(sig), d=60.0)                 # cycles per second
        keep = (freq > 0) & (1 / np.maximum(freq, 1e-12) >= 600)   # periods >= 10 min
        period_h = 1 / freq[keep] / 3600
        pw = power[keep]
        peaks = [i for i in range(1, len(pw) - 1) if pw[i] >= pw[i - 1] and pw[i] >= pw[i + 1]]
        peaks = sorted(peaks, key=lambda i: pw[i], reverse=True)[:3]
        top = [round(float(period_h[i]), 2) for i in peaks]
        print("  Strongest cycles (hours): " + ", ".join(f"{p:.2f}" for p in top))
        print(f"  (frequency resolution: periods near 24 h are only resolved to +-{24 * 24 / hours:.1f} h"
              f" with {hours:.0f} h of data)")
        fft_res = {"period_h": period_h, "power": pw, "top_periods_h": top}
        metrics["fft"] = {"top_periods_h": top}
    else:
        print("  Skipped: needs at least 12 hours of data.")

    # ------------------------------------------------------------ 4. day-to-day shift
    print("\n== Day-to-day shift: does the error repeat ~4 min earlier each day? ==")
    shift_res = None
    if hours >= 40:
        grid = pd.date_range(e["t"].iloc[0].floor("s"), e["t"].iloc[-1].ceil("s"), freq="1s")
        s1 = sec["east_m"].reindex(grid).interpolate(limit=30, limit_area="inside").to_numpy()
        n1 = sec["north_m"].reindex(grid).interpolate(limit=30, limit_area="inside").to_numpy()
        lags = np.arange(-900, 901, 4)
        corr = []
        for L in lags:
            sh = 86400 + L
            a = np.concatenate([s1[:-sh], n1[:-sh]])
            b = np.concatenate([s1[sh:], n1[sh:]])
            ok = np.isfinite(a) & np.isfinite(b)
            corr.append(np.corrcoef(a[ok], b[ok])[0, 1] if ok.sum() > 1000 else np.nan)
        corr = np.array(corr)
        best = int(lags[np.nanargmax(corr)])
        print(f"  Best match one day later is at a shift of {best / 60:+.1f} min "
              f"(correlation {np.nanmax(corr):.2f}; at exactly 24 h: {corr[lags == 0][0]:.2f}).")
        print(f"  The satellites repeat every sidereal day = 24 h {SIDEREAL_DAY_S - 86400:+.0f} s "
              f"({(SIDEREAL_DAY_S - 86400) / 60:+.1f} min).")
        shift_res = {"lags_min": lags / 60, "corr": corr, "best_min": best / 60}
        metrics["day_shift"] = {"best_shift_min": round(best / 60, 2), "corr_at_best": round(float(np.nanmax(corr)), 3),
                                "corr_at_24h": round(float(corr[lags == 0][0]), 3),
                                "sidereal_expected_min": round((SIDEREAL_DAY_S - 86400) / 60, 2)}
    else:
        print("  Skipped: needs at least 40 hours (two days) of data.")

    # ------------------------------------------------------------ 5. history network
    print(f"\n== History network: the board's own {args.hist_window}-minute average position as extra input ==")
    hist_res = history_network(e, train_end, hidden, args, metrics)

    # ------------------------------------------------------------ figure
    fig_path = os.path.join(args.out, "results.png")
    make_figure(e, te_idx, p_int8, results, fft_res, shift_res, hist_res, metrics, fig_path, not args.no_show)

    with open(os.path.join(args.out, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2, default=float)
    write_summary(os.path.join(args.out, "summary.md"), metrics)
    print(f"\nSaved {fig_path}, summary.md and metrics.json in {args.out}/  ({time.time() - t_start:.0f} s)")


# ------------------------------------------------------------------ history network

HIST_STATS = ["hdop", "snr_mean", "n_strong", "sats_view", "hour_sin", "hour_cos", "sid_sin", "sid_cos"]


def history_features(e, window):
    """Minute features made by the board's own board/forecast.py, so the laptop and the
    board compute exactly the same numbers."""
    board_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "board")
    if board_dir not in sys.path:
        sys.path.insert(0, board_dir)
    import forecast
    h = forecast.History(window)
    rows, mins = [], []
    for r in e[["t", "lat", "lon"] + HIST_STATS].itertuples(index=False):
        st = {c: (None if pd.isna(getattr(r, c)) else float(getattr(r, c))) for c in HIST_STATS}
        f = h.add(int(r.t.timestamp()), int(round(r.lat * 1e7)), int(round(r.lon * 1e7)), st)
        if f is not None:
            rows.append(f)
            mins.append(h.last[0])
    return pd.DataFrame(rows, index=pd.to_datetime(np.array(mins, dtype="int64") * 60, unit="s", utc=True))


def history_network(e, train_end, hidden, args, metrics):
    """A second network for a board that stands still: besides the GPS's live numbers it
    gets where the GPS puts the board now (and in the last 3 minutes) compared with the
    board's own average over the last --hist-window minutes. Target: the error of this
    minute's average position against the true position (the long-run training average)."""
    F = history_features(e, args.hist_window)
    if len(F) < 200:
        print("  Skipped: needs more data (the window must fill first).")
        return None
    truth = e.set_index("t")[["east_m", "north_m"]].resample("1min").mean()
    F["target"] = np.hypot(truth["east_m"], truth["north_m"]).reindex(F.index)
    F = F.dropna()
    feats = [c for c in F.columns if c != "target"]
    tr, te = F[F.index < train_end], F[F.index >= train_end]
    v0 = tr.index[int(len(tr) * 7 / 8)]
    trn, val = tr[tr.index < v0], tr[tr.index >= v0]
    mu, sd = trn[feats].mean(), trn[feats].std().replace(0, 1)

    def Z(d):                                   # same +-3 SD limit as board/tinynet.py
        return ((d[feats] - mu) / sd).clip(-3, 3).to_numpy()

    ym, ys = float(trn["target"].mean()), float(trn["target"].std())
    net = TinyMLP([len(feats)] + hidden + [1], seed=0)
    net.fit(Z(trn), ((trn["target"] - ym) / ys).to_numpy(), Z(val), ((val["target"] - ym) / ys).to_numpy(),
            log=lambda *a: None)
    y = te["target"].to_numpy()
    q = net.quantized()
    Wq = [w.astype(float) * s for w, s in q]
    p_float = np.maximum(net.forward(Z(te))[0] * ys + ym, 0)
    p_int8 = np.maximum(net.forward(Z(te), W=Wq)[0] * ys + ym, 0)
    res = {"Always the training average": regression_metrics(y, np.full_like(y, ym)),
           f"Distance from the {args.hist_window}-min average": regression_metrics(y, te["cur_d"].to_numpy()),
           "History network (float)": regression_metrics(y, p_float),
           "History network (int8, on the board)": regression_metrics(y, p_int8)}
    print(f"  Minutes: {len(trn):,} train, {len(val):,} validation, {len(te):,} test "
          f"(the first {args.hist_window} min only fill the window)")
    print(f"\n  {'Predictor (test minutes)':<40}{'MAE':>8}{'RMSE':>8}{'R2':>8}")
    for k, r in res.items():
        print(f"  {k:<40}{r['MAE_m']:>7.2f}m{r['RMSE_m']:>7.2f}m{r['R2']:>8.2f}")
    model = {"version": 1, "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
             "target": "error of this minute's average position (m)", "window_min": args.hist_window,
             "features": feats,
             "x_mean": [round(float(mu[c]), 6) for c in feats], "x_std": [round(float(sd[c]), 6) for c in feats],
             "y_mean": round(ym, 6), "y_std": round(ys, 6),
             "layers": [{"w": w.T.astype(int).tolist(), "scale": s, "b": [round(float(v), 6) for v in b],
                         "act": "relu" if i < len(q) - 1 else "linear"}
                        for i, ((w, s), b) in enumerate(zip(q, net.b))],
             "test_MAE_m": round(res["History network (int8, on the board)"]["MAE_m"], 3)}
    path = os.path.join(args.out, "model_hist.json")
    with open(path, "w") as f:
        json.dump(model, f, separators=(",", ":"))
    print(f"  Saved {path} ({os.path.getsize(path) / 1024:.1f} KB) -> copy it onto the board as model_hist.json")
    metrics["history"] = {"window_min": args.hist_window, "inputs": feats,
                          "minutes": {"train": len(trn), "validation": len(val), "test": len(te)},
                          "test": res}
    # figure: predicted vs actual, and over time
    import matplotlib
    if args.no_show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.6), dpi=130, gridspec_kw={"width_ratios": [1, 1.6]})
    lim = float(max(np.percentile(y, 99.5), np.percentile(p_int8, 99.5)) * 1.05)
    ax[0].scatter(y, p_int8, s=7, alpha=0.4, color=BLUE, linewidths=0)
    ax[0].plot([0, lim], [0, lim], color=ORANGE, lw=1.2, ls="--")
    ax[0].set_xlim(0, lim)
    ax[0].set_ylim(0, lim)
    ax[0].set_xlabel("actual error of the minute (m)")
    ax[0].set_ylabel("predicted (m)")
    r2 = res["History network (int8, on the board)"]["R2"]
    ax[0].set_title(f"Predicted vs actual (test, R\u00b2 {r2:.2f})", fontsize=11, loc="left")
    ax[1].plot(te.index, y, color=BLUE_LIGHT, lw=1, label="actual")
    ax[1].plot(te.index, p_int8, color=BLUE, lw=1.4, label="history network")
    ax[1].set_ylabel("error (m)")
    ax[1].set_title("Over the test period, per minute", fontsize=11, loc="left")
    ax[1].legend(frameon=False, loc="upper right")
    for a in ax:
        style_axes(a)
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, "history.png"))
    plt.close(fig)
    return y, p_int8, res["History network (int8, on the board)"]["R2"], args.hist_window


# ------------------------------------------------------------------ outputs

def make_figure(e, te_idx, pred, results, fft_res, shift_res, hist_res, metrics, path, show):
    import matplotlib
    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axs = plt.subplots(3, 2, figsize=(13, 13.5), facecolor=SURFACE)
    fig.subplots_adjust(left=0.07, right=0.97, top=0.92, bottom=0.05, hspace=0.42, wspace=0.22)
    for ax in axs.flat:
        style_axes(ax)

    def legend_top(ax):
        leg = ax.legend(loc="lower right", bbox_to_anchor=(1, 1.0), ncol=2, fontsize=8.5, frameon=False,
                        borderaxespad=0.2, handlelength=1.6)
        for t in leg.get_texts():
            t.set_color(INK_2)

    # (a) test period: actual vs predicted, 5-minute medians
    ax = axs[0, 0]
    te = e.iloc[te_idx][["t", "horiz_err_m"]].assign(pred=pred).set_index("t")
    sm = te.resample("5min").median()
    hrs = (sm.index - sm.index[0]).total_seconds() / 3600
    ax.plot(hrs, sm["horiz_err_m"], color=BLUE_LIGHT, linewidth=2, label="actual error")
    ax.plot(hrs, sm["pred"], color=BLUE, linewidth=2, label="network prediction")
    ax.set_xlabel("hours into the test period")
    ax.set_ylabel("horizontal error (m), 5-min median")
    ax.set_ylim(bottom=0)
    ax.set_title("Network vs reality on unseen data", fontsize=11, loc="left")
    legend_top(ax)

    # (b) test MAE per predictor
    ax = axs[0, 1]
    names = list(results.keys())
    vals = [results[n]["MAE_m"] for n in names]
    colors = [BLUE if n.startswith("Network") else GRAY for n in names]
    y = np.arange(len(names))[::-1] * 1.0
    ax.barh(y, vals, color=colors, height=0.42)
    for yi, v, n in zip(y, vals, names):
        ax.text(v, yi, f"  {v:.2f} m", va="center", fontsize=9, color=INK)
        ax.text(0, yi + 0.3, n, va="bottom", ha="left", fontsize=9, color=INK_2)
    ax.set_yticks([])
    ax.set_ylim(-0.5, y.max() + 0.85)
    ax.set_xlim(0, max(vals) * 1.2)
    ax.set_xlabel("mean absolute error on the test period (m) - lower is better")
    ax.grid(axis="y", visible=False)
    ax.set_title("Which predictor is best?", fontsize=11, loc="left")

    # (c) predicted vs actual
    ax = axs[1, 0]
    act = e["horiz_err_m"].to_numpy()[te_idx]
    sel = np.random.default_rng(0).choice(len(act), size=min(20000, len(act)), replace=False)
    ax.scatter(act[sel], pred[sel], s=4, color=BLUE, alpha=0.25, linewidths=0, rasterized=True)
    lim = float(np.quantile(np.concatenate([act, pred]), 0.995)) * 1.05
    ax.plot([0, lim], [0, lim], color=INK_2, linewidth=1.2, linestyle="--")
    ax.annotate("perfect prediction", (lim * 0.97, lim * 0.97), ha="right", va="top", fontsize=8.5,
                color=INK_2, xytext=(-16, 0), textcoords="offset points")
    ax.set_xlim(0, lim)
    ax.set_ylim(0, lim)
    ax.set_aspect("equal")
    ax.set_xlabel("actual error (m)")
    ax.set_ylabel("predicted error (m)")
    r2 = results["Network (int8, on the board)"]["R2"]
    ax.set_title(f"Each test second (R² = {r2:.2f})", fontsize=11, loc="left")

    # (d) FFT
    ax = axs[1, 1]
    if fft_res:
        ax.plot(fft_res["period_h"], fft_res["power"] / fft_res["power"].max(), color=BLUE, linewidth=1.6)
        ax.set_xscale("log")
        ax.set_xticks([0.25, 0.5, 1, 2, 4, 8, 12, 24, 48])
        ax.set_xticklabels(["15m", "30m", "1h", "2h", "4h", "8h", "12h", "24h", "48h"])
        ax.set_xlim(0.2, max(fft_res["period_h"].max(), 30))
        for p in fft_res["top_periods_h"][:2]:
            i = int(np.argmin(np.abs(fft_res["period_h"] - p)))
            ax.annotate(f"{p:.1f} h", (p, fft_res["power"][i] / fft_res["power"].max()), xytext=(0, 5),
                        textcoords="offset points", ha="center", fontsize=9, color=INK_2)
        ax.set_ylabel("relative power")
        ax.set_xlabel("length of the cycle")
        ax.set_title("FFT: which cycles are in the error?", fontsize=11, loc="left")
    else:
        ax.text(0.5, 0.5, "FFT needs 12+ hours of data", ha="center", va="center", color=INK_2,
                transform=ax.transAxes)
        ax.set_axis_off()

    # (e) day-to-day shift
    ax = axs[2, 0]
    if shift_res:
        ax.plot(shift_res["lags_min"], shift_res["corr"], color=BLUE, linewidth=2)
        ax.axvline(0, color=SPINE, linewidth=1)
        sid = (SIDEREAL_DAY_S - 86400) / 60
        ax.axvline(sid, color=INK_2, linewidth=1.2, linestyle="--")
        ax.annotate(f"satellite orbit\nrepeat {sid:+.1f} min", (sid, ax.get_ylim()[0]), xytext=(-6, 6),
                    textcoords="offset points", ha="right", va="bottom", fontsize=8.5, color=INK_2)
        ax.annotate("exactly\n24 h", (0, ax.get_ylim()[0]), xytext=(6, 6), textcoords="offset points",
                    ha="left", va="bottom", fontsize=8.5, color=INK_2)
        ax.set_xlabel("shift added to 24 hours (minutes)")
        ax.set_ylabel("correlation with the next day")
        ax.set_title(f"The error repeats each day, {shift_res['best_min']:+.1f} min earlier",
                     fontsize=11, loc="left")
    else:
        ax.text(0.5, 0.5, "Day-to-day check needs 2+ days of data", ha="center", va="center", color=INK_2,
                transform=ax.transAxes)
        ax.set_axis_off()

    # (f) history network: predicted vs actual (board standing still)
    ax = axs[2, 1]
    if hist_res:
        y, p, r2, w = hist_res
        lim = float(max(np.percentile(y, 99.5), np.percentile(p, 99.5)) * 1.05)
        ax.scatter(y, p, s=7, alpha=0.4, color=BLUE, linewidths=0)
        ax.plot([0, lim], [0, lim], color=ORANGE, linewidth=1.2, linestyle="--", label="perfect prediction")
        ax.set_xlim(0, lim)
        ax.set_ylim(0, lim)
        ax.set_xlabel("actual error of the minute (m)")
        ax.set_ylabel("predicted (m)")
        ax.set_title(f"History network ({w // 60} h average as input): R\u00b2 {r2:.2f}", fontsize=11, loc="left")
        legend_top(ax)
    else:
        ax.text(0.5, 0.5, "History network needs more data", ha="center", va="center", color=INK_2,
                transform=ax.transAxes)
        ax.set_axis_off()

    d = metrics["data"]
    ml = metrics["ml"]
    fig.suptitle("Predicting a stationary GPS's own error", x=0.07, y=0.975, ha="left", fontsize=15,
                 color=INK, fontweight="bold")
    fig.text(0.07, 0.948,
             f"{d['usable_rows']:,} positions over {d['hours']:.0f} h  |  trained on the first 80%, tested on the "
             f"last 20%  |  network {' -> '.join(map(str, ml['layers']))}, {ml['param_bytes_int8']} bytes as int8",
             fontsize=10, color=INK_2)
    fig.savefig(path, dpi=150, facecolor=SURFACE)
    if show:
        plt.show()


def write_summary(path, m):
    d, ml = m["data"], m["ml"]
    L = ["# Results", "",
         f"- Data: {d['usable_rows']:,} usable positions over {d['hours']} h from {len(d['files'])} file(s)",
         f"- Split by time: first 80% for training ({d['train_rows']:,} rows), last 20% for testing "
         f"({d['test_rows']:,} rows), split at {d['train_end_utc']}",
         "- True position = average of the training rows only (no test data used)", "",
         "## Predicting the current error (machine learning)", "",
         f"Inputs: {', '.join(ml['inputs'])}", "",
         f"Network: {' -> '.join(map(str, ml['layers']))}, ReLU, {ml['weights']} weights + {ml['biases']} biases, "
         f"compacted to int8 = {ml['param_bytes_int8']} bytes ({ml['model_json_kb']} KB model.json)", "",
         "| Predictor (test period) | MAE (m) | RMSE (m) | R2 |", "|---|---|---|---|"]
    for k, r in ml["test"].items():
        L.append(f"| {k} | {r['MAE_m']:.2f} | {r['RMSE_m']:.2f} | {r['R2']:.2f} |")
    if "fft" in m:
        L += ["", "## FFT", "", "Strongest cycles in the error (hours): "
              + ", ".join(str(p) for p in m["fft"]["top_periods_h"])]
    if "day_shift" in m:
        s = m["day_shift"]
        L += ["", "## Day-to-day shift", "",
              f"The error pattern one day later matches best at a shift of {s['best_shift_min']:+.2f} min "
              f"(correlation {s['corr_at_best']}, vs {s['corr_at_24h']} at exactly 24 h). "
              f"GPS satellites repeat every sidereal day, {s['sidereal_expected_min']:+.2f} min from 24 h."]
    if "history" in m:
        h = m["history"]
        L += ["", f"## History network (board standing still for {h['window_min']} min)", "",
              f"Extra inputs: where the GPS puts the board this minute and in the last 3 minutes, "
              f"compared with the board's own {h['window_min']}-minute average position. "
              f"Target: the error of each minute's average position. "
              f"{h['minutes']['test']:,} test minutes.", "",
              "| Predictor (test minutes) | MAE (m) | RMSE (m) | R2 |", "|---|---|---|---|"]
        for k, r in h["test"].items():
            L.append(f"| {k} | {r['MAE_m']:.2f} | {r['RMSE_m']:.2f} | {r['R2']:.2f} |")
    with open(path, "w") as f:
        f.write("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
