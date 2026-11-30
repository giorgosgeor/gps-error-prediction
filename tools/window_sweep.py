#!/usr/bin/env python3
"""
window_sweep.py - how long must the board stand still before the history network is useful?

    python tools/window_sweep.py data/gps_recording.csv

Same data, split and training as train.py (first 80% trains, last 20% tests, seed 0, 16 -> 8);
only the length of the board's own average (--hist-window in train.py) changes, from 5 minutes
to 6 hours. For each length it scores the history network (int8, as on the board) and the
plain rule "distance from the average" on the same test minutes.

It also shows why short averages don't work: how far an average over 10 s ... 4 h is from the
true position, next to what averaging would give if the error were random noise.

Writes results/window_sweep.png and results/window_sweep.md.
"""
import argparse
import glob
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import train as T  # noqa: E402
from quick_check import BLUE, BLUE_LIGHT, INK, INK_2, SURFACE, load, style_axes  # noqa: E402

GRAY, ORANGE = "#a3a29c", "#eb6834"
WINDOWS = [5, 10, 15, 20, 30, 60, 90, 120, 180, 240, 360]
AVERAGES = [10 / 60, 0.5, 1, 2, 5, 10, 20, 30, 60, 120, 240]


def score_window(e, train_end, w, hidden):
    """train.py's history network for one window length, without saving anything."""
    F = T.history_features(e, w)
    truth = e.set_index("t")[["east_m", "north_m"]].resample("1min").mean()
    F["target"] = np.hypot(truth["east_m"], truth["north_m"]).reindex(F.index)
    F = F.dropna()
    feats = [c for c in F.columns if c != "target"]
    tr, te = F[F.index < train_end], F[F.index >= train_end]
    v0 = tr.index[int(len(tr) * 7 / 8)]
    trn, val = tr[tr.index < v0], tr[tr.index >= v0]
    mu, sd = trn[feats].mean(), trn[feats].std().replace(0, 1)

    def Z(d):
        return ((d[feats] - mu) / sd).clip(-3, 3).to_numpy()

    ym, ys = float(trn["target"].mean()), float(trn["target"].std())
    net = T.TinyMLP([len(feats)] + hidden + [1], seed=0)
    net.fit(Z(trn), ((trn["target"] - ym) / ys).to_numpy(), Z(val), ((val["target"] - ym) / ys).to_numpy(),
            log=lambda *a: None)
    Wq = [w_.astype(float) * s for w_, s in net.quantized()]
    y = te["target"].to_numpy()
    p = np.maximum(net.forward(Z(te), W=Wq)[0] * ys + ym, 0)
    b, a = np.polyfit(trn["cur_d"], trn["target"], 1)        # the rule with two fitted numbers: a + b x distance
    return {"window_min": w, "test_minutes": int(len(te)),
            "network": T.regression_metrics(y, p),
            "rule": T.regression_metrics(y, te["cur_d"].to_numpy()),
            "rule_fitted": dict(T.regression_metrics(y, np.maximum(a + b * te["cur_d"].to_numpy(), 0)), a=float(a), b=float(b)),
            "average": T.regression_metrics(y, np.full_like(y, ym))}


def averaging_curve(e):
    """RMS distance between the true position and the position averaged over tau minutes
    (back-to-back blocks, at least 80% of each block with a fix)."""
    s = e.set_index("t")[["east_m", "north_m"]]
    s.index = s.index.round("10s")
    s = s[~s.index.duplicated()]
    x = s.reindex(pd.date_range(s.index[0], s.index[-1], freq="10s")).to_numpy()
    out = []
    for tau in AVERAGES:
        n = max(1, int(round(tau * 6)))
        m = len(x) // n
        blk = x[: m * n].reshape(m, n, 2)
        ok = np.isfinite(blk[:, :, 0]).sum(1) >= 0.8 * n
        mean = np.array([np.nanmean(b, 0) for b in blk[ok]])
        d = np.hypot(mean[:, 0], mean[:, 1])
        out.append({"tau_min": tau, "blocks": int(ok.sum()), "rms_m": float(np.sqrt((d ** 2).mean())),
                    "median_m": float(np.median(d))})
    return out


def main():
    ap = argparse.ArgumentParser(description="History network: accuracy against the length of the board's average.")
    ap.add_argument("files", nargs="*", help="CSV files (default: all data/gps_*.csv)")
    ap.add_argument("--out", default=os.path.join(ROOT, "results"))
    ap.add_argument("--hidden", default="16,8")
    ap.add_argument("--no-show", action="store_true")
    args = ap.parse_args()
    files = []
    for a in args.files:
        files += sorted(glob.glob(a)) if any(ch in a for ch in "*?[") else [a]
    files = files or sorted(glob.glob(os.path.join("data", "gps_*.csv")))
    if not files:
        sys.exit("No CSV files found.")
    hidden = [int(h) for h in args.hidden.split(",") if h.strip()]

    df = load(files)                                            # same selection and split as train.py
    fix = df[(df["fix_q"] >= 1) & df["lat"].notna() & df["lon"].notna() & (df["moved"] != 1)].copy()
    fix = fix[df.loc[fix.index, "gps_utc"].notna()].sort_values("t").reset_index(drop=True)
    train_end = fix["t"].iloc[int(0.8 * len(fix))]
    e = T.add_time_features(T.add_offsets(fix, train_end))

    rows = []
    print(f"  {'average over':>13}{'test min':>10}{'network R2':>12}{'MAE':>8}{'rule R2':>10}{'MAE':>8}")
    for w in WINDOWS:
        r = score_window(e, train_end, w, hidden)
        rows.append(r)
        print(f"  {w:>9} min{r['test_minutes']:>10}{r['network']['R2']:>12.2f}{r['network']['MAE_m']:>7.2f}m"
              f"{r['rule']['R2']:>10.2f}{r['rule']['MAE_m']:>7.2f}m")
    avg = averaging_curve(e)
    single = avg[0]["rms_m"]
    print("\n  Averaging the position: RMS distance from the true position")
    for a in avg:
        print(f"  {a['tau_min']:>7.2f} min: {a['rms_m']:.2f} m   (if the error were random: "
              f"{single / np.sqrt(a['tau_min'] * 6):.2f} m)")

    os.makedirs(args.out, exist_ok=True)
    write_md(os.path.join(args.out, "window_sweep.md"), rows, avg, single)
    make_figure(rows, avg, single, os.path.join(args.out, "window_sweep.png"), not args.no_show)
    print(f"\nSaved window_sweep.md and window_sweep.png in {args.out}/")


def label(w):
    return f"{w // 60} h" if w % 60 == 0 else (f"{w / 60:.1f} h" if w > 60 else f"{w} min")


def write_md(path, rows, avg, single):
    L = ["# How long must the board stand still?", "",
         "Same data, split and training as `train.py`; only the length of the board's own average changes "
         "(`--hist-window`). History network = int8, as on the board. Rule = distance from that average.", "",
         "| Board's average over | Test minutes | Network MAE (m) | Network R² | Rule MAE (m) | Rule R² | Fitted rule R² |",
         "|---|---|---|---|---|---|---|"]
    for r in rows:
        mark = " (used)" if r["window_min"] == 120 else ""
        L.append(f"| {label(r['window_min'])}{mark} | {r['test_minutes']} | {r['network']['MAE_m']:.2f} | "
                 f"{r['network']['R2']:.2f} | {r['rule']['MAE_m']:.2f} | {r['rule']['R2']:.2f} | "
                 f"{r['rule_fitted']['R2']:.2f} |")
    r5 = rows[0]["rule_fitted"]
    L += ["", f"Always guessing the training average: MAE {rows[0]['average']['MAE_m']:.2f} m. Fitted rule = "
              f"a + b x distance, two numbers fitted on the training minutes (for {label(rows[0]['window_min'])}: "
              f"{r5['a']:.2f} m + {r5['b']:.2f} x distance). With a short average the plain distance is usually too "
              f"small, because the average drifts along with the error. The fit adds about a metre and shrinks large "
              f"distances; the network learns much the same, which is where its lead over the plain rule comes from.",
          "",
          "## Why short averages don't work", "",
          "RMS distance between the true position and the position averaged over each length "
          "(back-to-back blocks over the whole recording):", "",
          "| Averaged over | Blocks | RMS (m) | If the error were random (m) |", "|---|---|---|---|"]
    for a in avg:
        t = a["tau_min"]
        name = "one reading (10 s)" if t < 0.2 else (label(int(t)) if t >= 1 else f"{int(t * 60)} s")
        L.append(f"| {name} | {a['blocks']} | {a['rms_m']:.2f} | {single / np.sqrt(t * 6):.2f} |")
    L += ["", "The error drifts slowly (reflections change over tens of minutes), so a short average drifts with "
              "it. Random noise would shrink with the square root of the number of readings; this error doesn't."]
    with open(path, "w") as f:
        f.write("\n".join(L) + "\n")


def make_figure(rows, avg, single, path, show):
    import matplotlib
    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axs = plt.subplots(1, 2, figsize=(13, 5.2), facecolor=SURFACE)
    fig.subplots_adjust(left=0.06, right=0.98, top=0.80, bottom=0.14, wspace=0.22)
    for ax in axs:
        style_axes(ax)
    ticks = [5, 10, 15, 30, 60, 120, 240, 360]

    ax = axs[0]
    w = [r["window_min"] for r in rows]
    ax.axhline(0, color=GRAY, lw=1)
    ax.plot(w, [r["rule"]["R2"] for r in rows], color=GRAY, lw=2, marker="o", ms=5, label="plain rule: distance from the average")
    ax.plot(w, [r["network"]["R2"] for r in rows], color=BLUE, lw=2.2, marker="o", ms=5, label="history network (int8, board)")
    ax.axvline(120, color=ORANGE, lw=1.2, ls="--")
    ax.annotate("on the board: 2 h", (120, ax.get_ylim()[0]), xytext=(5, 8), textcoords="offset points",
                fontsize=9, color=ORANGE)
    ax.set_xscale("log")
    ax.set_xticks(ticks)
    ax.set_xticklabels([label(t) for t in ticks])
    ax.set_xlabel("how long the board's own average covers (log scale)")
    ax.set_ylabel("R² on the test minutes (1 = perfect)")
    ax.set_title("Longer standing still, better estimate", fontsize=11, loc="left")
    leg = ax.legend(frameon=False, fontsize=9, loc="upper left")
    for t in leg.get_texts():
        t.set_color(INK_2)

    ax = axs[1]
    tau = np.array([a["tau_min"] for a in avg])
    ax.plot(tau, [a["rms_m"] for a in avg], color=BLUE, lw=2.2, marker="o", ms=5, label="measured")
    ax.plot(tau, single / np.sqrt(tau * 6), color=GRAY, lw=1.6, ls="--", label="if the error were random noise")
    ax.set_xscale("log")
    ax.set_yscale("log")
    t2 = [10 / 60, 1, 5, 30, 120, 240]
    ax.set_xticks(t2)
    ax.set_xticklabels(["10 s", "1 min", "5 min", "30 min", "2 h", "4 h"])
    ax.set_yticks([0.1, 0.2, 0.5, 1, 2, 3])
    ax.set_yticklabels(["0.1", "0.2", "0.5", "1", "2", "3"])
    ax.set_xlabel("position averaged over (log scale)")
    ax.set_ylabel("distance from the true position, RMS (m)")
    ax.set_title("Why: averaging helps far less than for random noise", fontsize=11, loc="left")
    for a in avg:
        if a["tau_min"] in (1, 5, 120):
            ax.annotate(f"{a['rms_m']:.1f} m", (a["tau_min"], a["rms_m"]), xytext=(0, 8), textcoords="offset points",
                        ha="center", fontsize=9, color=INK)
    leg = ax.legend(frameon=False, fontsize=9, loc="lower left")
    for t in leg.get_texts():
        t.set_color(INK_2)

    fig.suptitle("How long must the board stand still?", x=0.06, y=0.965, ha="left", fontsize=15, color=INK,
                 fontweight="bold")
    fig.text(0.06, 0.885, "Left: the history network and the plain rule with averages from 5 min to 6 h (same split "
             "and training as train.py).  Right: the error drifts slowly, so short averages drift with it.",
             fontsize=9.5, color=INK_2)
    fig.savefig(path, dpi=150, facecolor=SURFACE)
    if show:
        plt.show()


if __name__ == "__main__":
    main()
