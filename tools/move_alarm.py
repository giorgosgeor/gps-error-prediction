#!/usr/bin/env python3
"""
move_alarm.py - "someone moved me!": can the board tell a real move from its own GPS wander?

    python tools/move_alarm.py data/gps_recording.csv

The board knows how far its GPS normally wanders, so it should notice when it is really moved
(an anti-theft or tamper alarm). The recording has no real moves, so FAKE ones are added
(synthetic test data): at a random moment in the test period, every later position is shifted
by D metres in a random direction. Everything else is the real recording.

The alarm uses only what the board already computes every minute in board/forecast.py: how far
this minute's average position is from its own 2-hour average (cur_d). It goes off when that
distance stays above a threshold for P minutes in a row. Each threshold comes from the training
period alone (no moves there), set just above the highest value it reached, so it would never
have gone off there. GPS wander comes and goes within minutes, a real move stays: the longer the
alarm waits, the lower its threshold can be and the smaller the moves it catches.

Writes results/move_alarm.png (plus move_alarm_example.png, the example alone for a slide, and
move_alarm_report.png, a compact version for a report page) and results/move_alarm.md.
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
from quick_check import INK, INK_2, SPINE, SURFACE, TIME_RAMP, load, style_axes  # noqa: E402

ORANGE = "#eb6834"
WINDOW = 120                   # the board's 2-hour average (minutes), as in model_hist.json
WAITS = [1, 5, 10]             # minutes in a row above the threshold before the alarm goes off
MOVES = list(range(2, 21))     # fake moves (m)
TRIALS = 300                   # fake moves per size and wait
CATCH_WITHIN = 30              # minutes after the move


def fast_alarm(e, train_end):
    """A fast alarm for big moves (someone carrying the board off): every single fix is checked against
    the average of the previous 2 hours of fixes, with a limit just above anything wander reached in the
    training period."""
    s = e.set_index("t")[["east_m", "north_m"]]
    ref = s.rolling("2h", min_periods=int(0.8 * 720)).mean().shift(1)       # 720 fixes in 2 h (every 10 s)
    d = np.hypot(s["east_m"] - ref["east_m"], s["north_m"] - ref["north_m"])
    tr = d.index < train_end
    thr = 1.05 * float(d[tr].max())
    speeds = {"walking (5 km/h)": 1.4, "cycling (15 km/h)": 4.0, "driving (36 km/h)": 10.0}
    return {"limit_m": thr, "training_max_m": float(d[tr].max()), "test_max_m": float(d[~tr].max()),
            "false_alarm_fixes_test": int((d[~tr] > thr).sum()),
            "seconds_to_limit": {k: thr / v for k, v in speeds.items()}}


def offset_from_average(E, N):
    """Each minute: distance (m) of its average position from the average of the previous
    120 minutes (needs 96 of them, like forecast.History) - the board's cur_d."""
    be = pd.Series(E).rolling(WINDOW, min_periods=int(WINDOW * 0.8)).mean().shift(1).to_numpy()
    bn = pd.Series(N).rolling(WINDOW, min_periods=int(WINDOW * 0.8)).mean().shift(1).to_numpy()
    return np.hypot(E - be, N - bn)


def held_for(d, wait):
    """Lowest offset over the last `wait` minutes: above the threshold = above it the whole time."""
    return pd.Series(d).rolling(wait, min_periods=wait).min().to_numpy()


def fake_move(E, N, t0, D, angle):
    E2, N2 = E.copy(), N.copy()
    E2[t0:] += D * np.cos(angle)
    N2[t0:] += D * np.sin(angle)
    return E2, N2


def main():
    ap = argparse.ArgumentParser(description="Move alarm tested with fake moves added to a real recording.")
    ap.add_argument("files", nargs="*", help="CSV files (default: all data/gps_*.csv)")
    ap.add_argument("--out", default=os.path.join(ROOT, "results"))
    ap.add_argument("--no-show", action="store_true")
    args = ap.parse_args()
    files = []
    for a in args.files:
        files += sorted(glob.glob(a)) if any(ch in a for ch in "*?[") else [a]
    files = files or sorted(glob.glob(os.path.join("data", "gps_*.csv")))
    if not files:
        sys.exit("No CSV files found.")

    df = load(files)                                            # same selection and split as train.py
    fix = df[(df["fix_q"] >= 1) & df["lat"].notna() & df["lon"].notna() & (df["moved"] != 1)].copy()
    fix = fix[df.loc[fix.index, "gps_utc"].notna()].sort_values("t").reset_index(drop=True)
    train_end = fix["t"].iloc[int(0.8 * len(fix))]
    e = T.add_offsets(fix, train_end)
    m = e.set_index("t")[["east_m", "north_m"]].resample("1min").mean()
    m = m.reindex(pd.date_range(m.index[0], m.index[-1], freq="1min"))
    E, N = m["east_m"].to_numpy(), m["north_m"].to_numpy()
    is_train = m.index < train_end

    # check: this is the board's own number (forecast.py via train.py's history features)
    F = T.history_features(T.add_time_features(e), WINDOW)
    d_all = pd.Series(offset_from_average(E, N), index=m.index)
    common = F.index.intersection(d_all.dropna().index)
    diff = float(np.abs(F.loc[common, "cur_d"].to_numpy() - d_all.loc[common].to_numpy()).max())
    print(f"Offset from the 2-hour average matches the board's forecast.py (cur_d) to {diff:.4f} m "
          f"on {len(common):,} minutes.")

    d = d_all.to_numpy()
    first_test = int(np.argmax(~is_train))
    designs = []
    for wait in WAITS:
        h = held_for(d, wait)
        thr = 1.05 * float(np.nanmax(h[is_train]))
        false_min = int(np.nansum(h[~is_train] > thr))
        test_days = (~is_train).sum() / 1440
        designs.append({"wait_min": wait, "threshold_m": thr, "false_alarm_minutes_test": false_min,
                        "test_days": round(float(test_days), 2)})
        print(f"Alarm after {wait:2d} min above {thr:5.2f} m: never went off in the training period; "
              f"clean test period ({test_days:.1f} days): {false_min} minutes over the threshold")

    rng = np.random.default_rng(0)
    lo_t0, hi_t0 = first_test + 10, len(E) - CATCH_WITHIN - 1
    for dsg in designs:
        wait, thr = dsg["wait_min"], dsg["threshold_m"]
        rate, delay = [], []
        for D in MOVES:
            hits = []
            for _ in range(TRIALS):
                t0 = int(rng.integers(lo_t0, hi_t0))
                a, b = t0 - WINDOW - wait - 5, t0 + CATCH_WITHIN + 1
                E2, N2 = fake_move(E[a:b], N[a:b], t0 - a, D, rng.uniform(0, 2 * np.pi))
                h = held_for(offset_from_average(E2, N2), wait)[t0 - a:]
                over = np.where(h > thr)[0]
                if len(over) and over[0] < CATCH_WITHIN:
                    hits.append(over[0] + 1)
            rate.append(len(hits) / TRIALS)
            delay.append(float(np.median(hits)) if hits else float("nan"))
        dsg["caught"] = dict(zip(MOVES, rate))
        dsg["median_delay_min"] = dict(zip(MOVES, delay))
        d90 = next((D for D, r in zip(MOVES, rate) if r >= 0.9), None)
        dsg["smallest_move_caught_90pct_m"] = d90
        print(f"  wait {wait:2d} min: catches 90% of moves from {d90} m; "
              + ", ".join(f"{D} m {100 * r:.0f}%" for D, r in zip(MOVES, rate) if D in (4, 6, 8, 10, 12, 15, 20)))

    fast = fast_alarm(e, train_end)
    print(f"Fast alarm on every fix: limit {fast['limit_m']:.1f} m (wander reached {fast['training_max_m']:.1f} m in "
          f"training, {fast['test_max_m']:.1f} m in the test period; false alarms there: "
          f"{fast['false_alarm_fixes_test']}). Time to pass it: "
          + ", ".join(f"{k} {v:.0f} s" for k, v in fast["seconds_to_limit"].items()))

    os.makedirs(args.out, exist_ok=True)
    example = example_move(m, d, designs[-1], first_test)
    write_md(os.path.join(args.out, "move_alarm.md"), designs, diff, fast)
    make_figure(m, designs, example, os.path.join(args.out, "move_alarm_report.png"), False, compact=True)
    make_figure(m, designs, example, os.path.join(args.out, "move_alarm.png"), not args.no_show)
    print(f"\nSaved move_alarm.md and move_alarm.png in {args.out}/  (the moves are fake; the GPS data is real)")


def example_move(m, d, dsg, first_test):
    """One fake 8 m move in the test period, for the figure: the first moment at least 5 hours into the
    test period whose previous 20 minutes stayed under the threshold, so the picture is easy to read."""
    E, N = m["east_m"].to_numpy(), m["north_m"].to_numpy()
    t0 = first_test + 300
    while t0 < len(d) - 60 and not np.nanmax(d[t0 - 20:t0]) < dsg["threshold_m"]:
        t0 += 1
    E2, N2 = fake_move(E, N, t0, 8.0, np.radians(30))
    d2 = offset_from_average(E2, N2)
    h = held_for(d2, dsg["wait_min"])
    over = np.where(h[t0:] > dsg["threshold_m"])[0]
    alarm = t0 + int(over[0]) if len(over) else None
    return {"t": m.index, "d": d2, "t0": t0, "alarm": alarm, "D": 8.0}


def write_md(path, designs, diff, fast):
    L = ["# \"Someone moved me!\" - the move alarm, tested with fake moves", "",
         "The GPS data is the real 71-hour recording; the moves are FAKE (synthetic test data): at a random "
         "moment in the test period every later position is shifted by the move, in a random direction. "
         f"{TRIALS} fake moves per size. The alarm uses the board's own number from forecast.py: how far this "
         "minute's average position is from the board's 2-hour average (it matches forecast.py's cur_d to "
         f"{diff:.4f} m). It goes off when that stays above a threshold for some minutes in a row; each threshold "
         "comes from the training period only, just above the highest value it reached there.", "",
         "| Alarm goes off after | Threshold (m) | Smallest move caught 90% of the time | False alarms, clean test |",
         "|---|---|---|---|"]
    for dsg in designs:
        L.append(f"| {dsg['wait_min']} min above the threshold | {dsg['threshold_m']:.1f} | "
                 f"{dsg['smallest_move_caught_90pct_m']} m | {dsg['false_alarm_minutes_test']} minutes in "
                 f"{dsg['test_days']} days |")
    L += ["", f"Share of fake moves caught within {CATCH_WITHIN} min, and the median time to the alarm:", "",
          "| Move (m) | " + " | ".join(f"after {dsg['wait_min']} min" for dsg in designs) + " |",
          "|---|" + "---|" * len(designs)]
    for D in MOVES:
        cells = []
        for dsg in designs:
            r, t = dsg["caught"][D], dsg["median_delay_min"][D]
            cells.append(f"{100 * r:.0f}%" + (f" ({t:.0f} min)" if r > 0 else ""))
        L.append(f"| {D} | " + " | ".join(cells) + " |")
    L += ["", "## Fast alarm for big moves (someone carrying it off)", "",
          f"Every single fix checked against the average of the previous 2 hours: wander never took a fix further "
          f"than {fast['training_max_m']:.1f} m in the training period ({fast['test_max_m']:.1f} m in the test "
          f"period), so the limit is {fast['limit_m']:.1f} m, with {fast['false_alarm_fixes_test']} false alarms in "
          f"the test period. Time for a move to pass it: "
          + ", ".join(f"{k} {v:.0f} s" for k, v in fast["seconds_to_limit"].items())
          + ". The board computes a fix every second (it saves one every 10 s), so the alarm follows within "
            "about a second. The limit comes from 10-s fixes; checking every second could need a slightly higher one."]
    L += ["", "GPS wander comes and goes within minutes; a real move stays. So an alarm that waits longer can use "
              "a lower threshold and catch smaller moves, at the cost of a later alarm. On the board this needs no "
              "new model: forecast.History already computes cur_d every minute."]
    with open(path, "w") as f:
        f.write("\n".join(L) + "\n")


def draw_example(ax, ex, dsg, compact=False):
    """The fake move, minute by minute: distance from the 2-hour average, threshold, alarm."""
    a, b = ex["t0"] - 150, ex["t0"] + 45
    x = (np.arange(a, b) - ex["t0"])
    ax.plot(x, ex["d"][a:b], color=TIME_RAMP[2], lw=1.8)
    ax.axhline(dsg["threshold_m"], color=INK_2, lw=1.2, ls="--")
    note = (f"dashed: threshold {dsg['threshold_m']:.1f} m, never {dsg['wait_min']} min\nin a row above it in training"
            if compact else f"dashed line: threshold {dsg['threshold_m']:.1f} m - in training, the distance never\n"
            f"stayed above it for {dsg['wait_min']} minutes in a row")
    ax.text(0.01, 0.97, note, transform=ax.transAxes, ha="left", va="top", fontsize=8.5, color=INK_2)
    ax.axvline(0, color=ORANGE, lw=1.4)
    ax.annotate(f"fake {ex['D']:.0f} m move", (0, 0), xytext=(6, 6), textcoords="offset points",
                ha="left", va="bottom", fontsize=9, color=ORANGE)
    if ex["alarm"] is not None:
        xa = ex["alarm"] - ex["t0"]
        ax.axvspan(xa - dsg["wait_min"] + 1, xa, color=ORANGE, alpha=0.12, lw=0)
        ax.plot([xa], [ex["d"][ex["alarm"]]], marker="o", ms=9, color=ORANGE, mec=SURFACE, mew=2)
        ax.annotate(f"alarm after {xa + 1} min", (xa, ex["d"][ex["alarm"]]), xytext=(-10, 8) if compact else (8, 6),
                    textcoords="offset points", ha="right" if compact else "left", fontsize=9, color=INK,
                    bbox=dict(boxstyle="round,pad=0.2", fc=SURFACE, ec="none", alpha=0.9))
    ax.set_xlabel("minutes from the fake move")
    ax.set_ylabel("distance from the 2-hour average (m)")
    ax.set_ylim(bottom=0)
    ax.set_title("Wander comes and goes; a real move stays", fontsize=11, loc="left")


def make_figure(m, designs, ex, path, show, compact=False):
    import matplotlib
    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axs = plt.subplots(1, 2, figsize=(8.2, 3.4) if compact else (13, 5.4), facecolor=SURFACE,
                            gridspec_kw={"width_ratios": [1.25, 1]})
    if compact:
        fig.subplots_adjust(left=0.075, right=0.985, top=0.9, bottom=0.15, wspace=0.24)
    else:
        fig.subplots_adjust(left=0.06, right=0.97, top=0.80, bottom=0.13, wspace=0.2)
    for ax in axs:
        style_axes(ax)

    draw_example(axs[0], ex, designs[-1], compact)

    ax = axs[1]
    ramp = [TIME_RAMP[0], TIME_RAMP[1], TIME_RAMP[3]]
    for dsg, col in zip(designs, ramp):
        y = [100 * dsg["caught"][D] for D in MOVES]
        ax.plot(MOVES, y, color=col, lw=2, marker="o", ms=4.5, label=f"alarm after {dsg['wait_min']} min")
        if compact:                                     # small figure: the legend names the lines
            continue
        level, side = {1: (45, "left"), 5: (78, "left")}.get(dsg["wait_min"], (45, "right"))
        xl = float(np.interp(level, y, MOVES))                      # the curves only rise
        ax.annotate(f"after {dsg['wait_min']} min", (xl, level), xytext=(7 if side == "left" else -7, 0),
                    textcoords="offset points", ha=side, va="center", fontsize=9, color=INK)
    ax.set_xlabel("size of the fake move (m)")
    ax.set_ylabel(f"fake moves caught within {CATCH_WITHIN} min (%)")
    ax.set_ylim(-3, 103)
    ax.set_xlim(MOVES[0] - 0.5, MOVES[-1] + 0.5)
    ax.set_xticks(range(MOVES[0], MOVES[-1] + 1, 2))
    ax.set_title("Waiting longer catches smaller moves", fontsize=11, loc="left")
    leg = ax.legend(frameon=False, fontsize=9, loc="lower right")
    for t in leg.get_texts():
        t.set_color(INK_2)

    if compact:                                    # for the report: its caption says the rest
        fig.savefig(path, dpi=200, facecolor=SURFACE)
        plt.close(fig)
        return
    fig.suptitle("“Someone moved me!” A move alarm from the board's own 2-hour average", x=0.06, y=0.965,
                 ha="left", fontsize=15, color=INK, fontweight="bold")
    fig.text(0.06, 0.885, f"Real 71-hour recording with FAKE moves added in the test period ({TRIALS} per size, random "
             "direction). Thresholds set on the training period, where they never went off.", fontsize=9.5, color=INK_2)
    fig.savefig(path, dpi=150, facecolor=SURFACE)
    one, ax1 = plt.subplots(figsize=(6.67, 4.12), facecolor=SURFACE)        # the example alone, for a slide
    one.subplots_adjust(left=0.1, right=0.97, top=0.9, bottom=0.13)
    style_axes(ax1)
    draw_example(ax1, ex, designs[-1])
    one.savefig(path.replace(".png", "_example.png"), dpi=150, facecolor=SURFACE)
    plt.close(one)
    if show:
        plt.show()


if __name__ == "__main__":
    main()
