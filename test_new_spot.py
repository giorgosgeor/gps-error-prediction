#!/usr/bin/env python3
"""
test_new_spot.py - the final test: does the history network work at a spot it was never trained on?

    python tools/test_new_spot.py data/gps_20261130.csv data/gps_20261201.csv --start 2026-11-30T11:05
    python tools/test_new_spot.py "data/gps_2026113*.csv" "data/gps_202612*.csv" --start 2026-11-30T11:05 \
        --spot "north-facing window, 2nd floor"

Move the board to a new spot, leave it untouched (12 h at least, 24 h or more is better), copy
the board's data/gps_YYYYMMDD.csv files into data/ and run this. Nothing is retrained: the saved
rows are replayed through the board's own code (board/forecast.py and board/tinynet.py with
results/model_hist.json), so the estimates are the ones the board computed for its screen.

--start (UTC) leaves out everything before the board reached the new spot. If you forget it and
the files also hold rows from somewhere else, the script warns you where the position jumped.

The true position at the new spot is the average of all its fixes. Everything goes into
results/new_spot/:
    summary.md     the table for slide 12 and the report, and the text for every [__]
    metrics.json   the same numbers for code
    new_spot.png   the figure
"""
import argparse
import datetime as dt
import glob
import json
import math
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "board"))
from quick_check import (BLUE, BLUE_LIGHT, EARTH_R, INK, INK_2, SURFACE, TIME_RAMP,  # noqa: E402
                         load, style_axes)
import forecast  # noqa: E402  (the board's own files)
import gps  # noqa: E402
import tinynet  # noqa: E402

ORANGE, GRAY = "#eb6834", "#a3a29c"
SIDEREAL_DAY_S = 86164.0905


def utc(s):
    """'2026-11-30T11:05' or '2026-11-30 11:05' (always UTC) -> pandas Timestamp."""
    t = pd.Timestamp(s)
    return t.tz_localize("UTC") if t.tzinfo is None else t.tz_convert("UTC")


def metrics(y, p):
    err = p - y
    ss = float(((y - y.mean()) ** 2).sum())
    return {"MAE_m": float(np.abs(err).mean()), "RMSE_m": float(np.sqrt((err ** 2).mean())),
            "R2": float(1 - (err ** 2).sum() / ss) if ss > 0 else float("nan")}


def r2_interval(y, p, block=60, n=2000, seed=0):
    """95% interval for R2 from a block bootstrap: neighbouring minutes are alike, so whole
    hours are resampled, not single minutes."""
    nb = len(y) // block
    if nb < 5:
        return None
    rng = np.random.default_rng(seed)
    idx = np.arange(nb * block).reshape(nb, block)
    out = []
    for _ in range(n):
        k = idx[rng.integers(0, nb, nb)].ravel()
        ss = ((y[k] - y[k].mean()) ** 2).sum()
        out.append(1 - ((p[k] - y[k]) ** 2).sum() / ss)
    return [float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))]


def find_moves(fix):
    """Warn about jumps in the 5-minute median position (the board was moved) and long gaps."""
    k = math.pi / 180 * EARTH_R
    lat0 = fix["lat"].median()
    p = fix.set_index("t")[["lat", "lon"]].resample("5min").median().dropna()
    e = (p["lon"] - fix["lon"].median()) * k * math.cos(math.radians(lat0))
    n = (p["lat"] - lat0) * k
    jump = np.hypot(e.diff(), n.diff())
    moves = [(t, float(j)) for t, j in jump.items() if j > 15]
    gaps = fix["t"].diff()
    long_gaps = [(fix["t"].iloc[i - 1], fix["t"].iloc[i]) for i in np.where(gaps > pd.Timedelta(minutes=30))[0]]
    return moves, long_gaps


def replay(rows, model, restart_gap_s, move_m=None, move_min=2):
    """Feeds the saved rows to the board's own History + TinyNet, exactly as main.py does live:
    only rows at whole 10 s of GPS time, a fresh 2-hour count after each restart, and (like the
    board with MOVE_RESTART_M set) after each substantial move the GPS confirms."""
    def fresh():
        return forecast.History(model.window_min or 120, move_m=move_m, move_min=move_min)
    hist = fresh()
    out, restarts, last_unix = [], 0, None
    for r in rows.itertuples(index=False):
        unix = int(r.t.timestamp())
        if unix % 10:
            continue
        if last_unix is not None and unix - last_unix >= restart_gap_s:
            hist = fresh()                                        # the board restarted (or lost its fix)
            restarts += 1
        last_unix = unix
        st = {}
        for c in ("hdop", "snr_mean", "n_strong", "sats_view"):
            v = getattr(r, c)
            st[c] = None if pd.isna(v) else float(v)
        st.update(gps.time_features(unix))
        moved = hist.moved
        f = hist.add(unix, int(round(r.lat * 1e7)), int(round(r.lon * 1e7)), st)
        if hist.moved is not None and hist.moved is not moved:
            restarts += 1
            print(f"  The board moved about {hist.moved[1]:.0f} m at {pd.Timestamp(hist.moved[0] * 60, unit='s')} UTC: "
                  f"the 2-hour count starts again there.")
        if f is not None:
            out.append((hist.last[0], model.predict(f), f["cur_d"]))
    return pd.DataFrame(out, columns=["minute", "pred", "cur_d"]), restarts


def first_network(fix, model_path):
    """The first network's estimate of each row's error: the board's own saved pred_err_m values if
    it had model.json on it, otherwise model.json replayed through the board's tinynet.py."""
    if not os.path.exists(model_path):
        return None
    net1 = tinynet.TinyNet(model_path)
    if "pred_err_m" in fix and fix["pred_err_m"].notna().mean() > 0.5:
        ok = fix["pred_err_m"].notna().to_numpy()
        y, p = fix["horiz_err_m"].to_numpy()[ok], fix["pred_err_m"].to_numpy()[ok]
        src = "the board's own saved estimates (pred_err_m)"
    else:
        p = []
        for r in fix.itertuples(index=False):
            feats = {c: (None if pd.isna(getattr(r, c)) else float(getattr(r, c)))
                     for c in net1.features if c in fix.columns}
            feats.update(gps.time_features(int(r.t.timestamp())))
            p.append(net1.predict(feats))
        y, p = fix["horiz_err_m"].to_numpy(), np.array(p)
        src = "model.json replayed through the board's tinynet.py"
    return {"source": src, "rows": int(len(y)), "network": metrics(y, p),
            "window_average": metrics(y, np.full_like(y, net1.y_mean))}


def day_shift(fix):
    """Same check as train.py: correlation of the error with itself one day later."""
    sec = fix.set_index("t")[["east_m", "north_m"]]
    sec.index = sec.index.round("s")
    sec = sec[~sec.index.duplicated()]
    grid = pd.date_range(sec.index[0], sec.index[-1], freq="1s")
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
    return {"best_shift_min": round(best / 60, 2), "corr_at_best": round(float(np.nanmax(corr)), 3),
            "corr_at_24h": round(float(corr[lags == 0][0]), 3),
            "sidereal_expected_min": round((SIDEREAL_DAY_S - 86400) / 60, 2)}


def main():
    ap = argparse.ArgumentParser(description="Final test of the history network at a new spot (no retraining).")
    ap.add_argument("files", nargs="+", help="the board's CSV files from the new spot")
    ap.add_argument("--start", help="UTC time the board was in place, e.g. 2026-11-30T11:05")
    ap.add_argument("--end", help="UTC time it was moved away (default: end of the files)")
    ap.add_argument("--spot", default="", help="a few words about the spot, for the summary")
    ap.add_argument("--model", default=os.path.join(ROOT, "results", "model_hist.json"))
    ap.add_argument("--first-model", default=os.path.join(ROOT, "results", "model.json"))
    ap.add_argument("--window-metrics", default=os.path.join(ROOT, "results", "metrics.json"),
                    help="the window's results, for the comparison row")
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "new_spot"))
    ap.add_argument("--restart-gap", type=int, default=120,
                    help="seconds without rows that count as a restart (the board's 2-hour count starts again)")
    ap.add_argument("--move-restart-m", type=float, default=15.0,
                    help="like MOVE_RESTART_M in board/config.py: a move this big (2 minutes in a row) starts "
                         "the count again; 0 = never")
    ap.add_argument("--no-show", action="store_true")
    args = ap.parse_args()

    files = []
    for a in args.files:
        files += sorted(glob.glob(a)) if any(ch in a for ch in "*?[") else [a]
    missing = [f for f in files if not os.path.exists(f)]
    if not files or missing:
        sys.exit("File(s) not found: " + ", ".join(missing or args.files))
    model = tinynet.TinyNet(args.model)
    window = model.window_min or 120

    df = load(files)
    fix = df[(df["fix_q"] >= 1) & df["lat"].notna() & df["lon"].notna() & df["has_gps_time"]].copy()
    all_rows = df[df["has_gps_time"]]
    if args.start:
        fix = fix[fix["t"] >= utc(args.start)]
        all_rows = all_rows[all_rows["t"] >= utc(args.start)]
    if args.end:
        fix = fix[fix["t"] <= utc(args.end)]
        all_rows = all_rows[all_rows["t"] <= utc(args.end)]
    fix = fix.sort_values("t").reset_index(drop=True)
    if len(fix) < 3 * 360:
        sys.exit(f"Only {len(fix)} rows with a fix: the history network needs {window} min to start, "
                 f"so record for 12 h or more.")
    hours = (fix["t"].iloc[-1] - fix["t"].iloc[0]).total_seconds() / 3600

    moves, gaps = find_moves(fix)
    for t, j in moves:
        print(f"WARNING: the position jumped {j:.0f} m around {t:%Y-%m-%d %H:%M} UTC: the board was probably moved. "
              f"If the new spot starts there, run again with --start {t + pd.Timedelta(minutes=10):%Y-%m-%dT%H:%M}")
    for a, b in gaps:
        print(f"Note: no fixes from {a:%Y-%m-%d %H:%M} to {b:%H:%M} UTC.")

    # the true position = the average of all fixes at the new spot (same formulas as train.py)
    lat0, lon0, alt0 = fix["lat"].mean(), fix["lon"].mean(), fix["alt_m"].mean()
    k = math.pi / 180 * EARTH_R
    fix["east_m"] = (fix["lon"] - lon0) * k * math.cos(math.radians(lat0))
    fix["north_m"] = (fix["lat"] - lat0) * k
    fix["horiz_err_m"] = np.hypot(fix["east_m"], fix["north_m"])
    wander = {"cep50_m": float(fix["horiz_err_m"].median()), "r95_m": float(fix["horiz_err_m"].quantile(0.95)),
              "east_std_m": float(fix["east_m"].std()), "north_std_m": float(fix["north_m"].std()),
              "alt_std_m": float((fix["alt_m"] - alt0).std()), "hdop_median": float(fix["hdop"].median()),
              "sats_used_median": float(fix["sats_used"].median()),
              "fix_share": float(len(fix) / max(1, len(all_rows)))}

    print(f"Read {len(df):,} rows from {len(files)} file(s). At the new spot: {len(fix):,} fixes over {hours:.1f} h, "
          f"{fix['t'].iloc[0]:%Y-%m-%d %H:%M} -> {fix['t'].iloc[-1]:%Y-%m-%d %H:%M} UTC.")
    print(f"Wander: half the fixes within {wander['cep50_m']:.1f} m, 95% within {wander['r95_m']:.1f} m "
          f"(median HDOP {wander['hdop_median']:.2f}).")

    # ---- the history network, replayed with the board's own code
    rep, restarts = replay(fix, model, args.restart_gap, args.move_restart_m or None)
    if len(rep) < 60:
        sys.exit(f"Only {len(rep)} minutes with an estimate: the board needs {window} min of standing still first.")
    rep["t"] = pd.to_datetime(rep["minute"] * 60, unit="s", utc=True)
    unix = (fix["t"] - pd.Timestamp("1970-01-01", tz="UTC")) // pd.Timedelta(seconds=1)
    tenth = fix[unix % 10 == 0]                                             # the rows the board used
    truth = tenth.set_index("t")[["east_m", "north_m"]].resample("1min").mean()
    rep["actual"] = np.hypot(truth["east_m"], truth["north_m"]).reindex(rep["t"]).to_numpy()
    rep = rep.dropna(subset=["actual"])
    y = rep["actual"].to_numpy()
    res = {f"Always the window's average error ({model.y_mean:.2f} m)": metrics(y, np.full_like(y, model.y_mean)),
           f"Distance from the {window // 60 if window % 60 == 0 else window}-"
           f"{'hour' if window % 60 == 0 else 'min'} average": metrics(y, rep["cur_d"].to_numpy()),
           "History network, int8 (on the board)": metrics(y, rep["pred"].to_numpy())}
    names = list(res)
    ci = {"network": r2_interval(y, rep["pred"].to_numpy()), "rule": r2_interval(y, rep["cur_d"].to_numpy())}

    window_res = None
    if os.path.exists(args.window_metrics):
        with open(args.window_metrics) as f:
            wm = json.load(f)
        window_res = wm.get("history", {}).get("test", {}).get("History network (int8, on the board)")

    print(f"\nHistory network ({os.path.basename(args.model)}, trained at the window, not retrained): "
          f"{len(rep):,} minutes with an estimate; restarts found: {restarts}")
    print(f"  {'Predictor (second position)':<46}{'MAE':>8}{'RMSE':>8}{'R2':>8}")
    for n_ in names:
        r = res[n_]
        print(f"  {n_:<46}{r['MAE_m']:>7.2f}m{r['RMSE_m']:>7.2f}m{r['R2']:>8.2f}")
    if window_res:
        print(f"  {'At the window, for comparison':<46}{window_res['MAE_m']:>7.2f}m{window_res['RMSE_m']:>7.2f}m"
              f"{window_res['R2']:>8.2f}")
    if ci["network"]:
        print(f"  95% interval for R2 (1-hour blocks): network {ci['network'][0]:.2f} to {ci['network'][1]:.2f}, "
              f"distance rule {ci['rule'][0]:.2f} to {ci['rule'][1]:.2f}")

    # ---- the first network: the board saved its own live estimate in pred_err_m
    first = first_network(fix, args.first_model)
    if first:
        print(f"\nFirst network at the new spot ({first['source']}): MAE {first['network']['MAE_m']:.2f} m, "
              f"R2 {first['network']['R2']:.2f} (always the window's average: MAE "
              f"{first['window_average']['MAE_m']:.2f} m, R2 {first['window_average']['R2']:.2f})")

    shift = None
    if hours >= 40:
        shift = day_shift(fix)
        print(f"\nDaily repeat at the new spot: best match one day later at {shift['best_shift_min']:+.2f} min "
              f"(correlation {shift['corr_at_best']}, vs {shift['corr_at_24h']} at exactly 24 h).")
    else:
        print(f"\nDaily repeat: needs 40 h at the spot (have {hours:.0f} h), skipped.")

    os.makedirs(args.out, exist_ok=True)
    out = {"spot": args.spot, "files": [os.path.basename(f) for f in files],
           "start_utc": fix["t"].iloc[0].isoformat(), "end_utc": fix["t"].iloc[-1].isoformat(),
           "hours": round(hours, 2), "fixes": int(len(fix)), "wander": wander,
           "true_position": "average of all fixes at the spot",
           "model": os.path.basename(args.model), "window_min": window, "minutes_with_estimate": int(len(rep)),
           "restarts": restarts, "test": res, "r2_95ci": ci, "window_for_comparison": window_res,
           "first_network": first, "day_shift": shift}
    with open(os.path.join(args.out, "metrics.json"), "w") as f:
        json.dump(out, f, indent=2)
    write_summary(os.path.join(args.out, "summary.md"), out, names)
    make_figure(fix, rep, out, names, os.path.join(args.out, "new_spot.png"), not args.no_show)
    print(f"\nSaved summary.md, metrics.json and new_spot.png in {args.out}/")


def write_summary(path, m, names):
    t0, t1 = pd.Timestamp(m["start_utc"]), pd.Timestamp(m["end_utc"])
    when = (f"{t0.day} {t0:%b} {t0:%H:%M}-{t1:%H:%M} UTC" if t0.date() == t1.date()
            else f"{t0.day} {t0:%b} {t0:%H:%M} to {t1.day} {t1:%b} {t1:%H:%M} UTC")
    spot = m["spot"] or "[describe the spot]"
    net = m["test"]["History network, int8 (on the board)"]
    rule = m["test"][names[1]]
    w = m["window_for_comparison"]
    ci = m["r2_95ci"]["network"]
    wd = m["wander"]
    L = ["# Final test: a new spot, no retraining", "",
         f"- Spot: {spot}",
         f"- Standing still: {m['hours']:.1f} h, {when} ({m['fixes']:,} fixes, {100 * wd['fix_share']:.1f}% of rows "
         f"with a fix)",
         f"- True position: the average of all fixes at this spot",
         f"- Model: {m['model']} as trained at the window ({m['window_min']}-min average), replayed through the "
         f"board's own forecast.py and tinynet.py",
         f"- Minutes with an estimate: {m['minutes_with_estimate']:,}"
         + (f" (restarts found: {m['restarts']}; each restarts the {m['window_min']}-min count)" if m["restarts"]
            else ""),
         f"- Wander here: half the fixes within {wd['cep50_m']:.1f} m (CEP50), 95% within {wd['r95_m']:.1f} m; "
         f"east-west spread {wd['east_std_m']:.1f} m, north-south {wd['north_std_m']:.1f} m; median HDOP "
         f"{wd['hdop_median']:.2f}", "",
         "| Predictor (second position) | MAE (m) | RMSE (m) | R² |", "|---|---|---|---|"]
    for n_ in names:
        r = m["test"][n_]
        L.append(f"| {n_} | {r['MAE_m']:.2f} | {r['RMSE_m']:.2f} | {r['R2']:.2f} |")
    if w:
        L.append(f"| At the window, for comparison | {w['MAE_m']:.2f} | {w['RMSE_m']:.2f} | {w['R2']:.2f} |")
    if ci:
        rc = m["r2_95ci"]["rule"]
        L += ["", f"95% intervals for R² (1-hour blocks resampled): network {ci[0]:.2f} to {ci[1]:.2f}; "
                  f"distance rule {rc[0]:.2f} to {rc[1]:.2f}."]
    f1 = m["first_network"]
    if f1:
        L += ["", f"First network at this spot ({f1['source']}): MAE {f1['network']['MAE_m']:.2f} m, "
                  f"R² {f1['network']['R2']:.2f}; always the window's average: MAE "
                  f"{f1['window_average']['MAE_m']:.2f} m, R² {f1['window_average']['R2']:.2f}."]
    if m["day_shift"]:
        s = m["day_shift"]
        L += ["", f"Daily repeat at this spot: best match one day later at {s['best_shift_min']:+.2f} min "
                  f"(correlation {s['corr_at_best']}, vs {s['corr_at_24h']} at exactly 24 h)."]
    pct = round(100 * net["R2"])
    L += ["", "## Text for the [__] gaps", "",
          f"- Abstract and conclusion: \"reaches R² = {net['R2']:.2f} at a different position without retraining\"",
          f"- Section 4: \"The board was then moved to a second spot, {spot}, and left untouched for "
          f"{m['hours']:.0f} h on {when}. ... ({m['minutes_with_estimate']:,} minutes with an estimate).\"",
          f"- Limitations: \"the history network one more spot for {m['hours']:.0f} h\"",
          f"- Slide 12 footer: \"Spot: {spot} · {m['hours']:.0f} h standing still on {when} · the same "
          f"model_hist.json as at the window\"",
          f"- Slide 12 notes: \"At the new spot the network explained {pct}% of the error, against "
          f"{round(100 * w['R2']) if w else 63}% at the window, with an average miss of {net['MAE_m']:.2f} metres "
          f"per minute.\" (the plain distance rule: {round(100 * rule['R2'])}%)",
          f"- Slide 16: \"(R² 0.63; {net['R2']:.2f} at a new spot)\"; notes: \"and {pct}% at a spot it was never "
          f"trained on\""]
    with open(path, "w") as f:
        f.write("\n".join(L) + "\n")


def make_figure(fix, rep, m, names, path, show):
    import matplotlib
    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    fig, axs = plt.subplots(2, 2, figsize=(12.5, 9.6), facecolor=SURFACE,
                            gridspec_kw={"width_ratios": [1, 1.45]})
    fig.subplots_adjust(left=0.07, right=0.97, top=0.88, bottom=0.07, hspace=0.36, wspace=0.24)
    for ax in axs.flat:
        style_axes(ax)

    ax = axs[0, 0]
    pts = fix.sample(min(len(fix), 30000), random_state=0) if len(fix) > 30000 else fix
    hrs = (pts["t"] - fix["t"].iloc[0]).dt.total_seconds() / 3600
    cmap = LinearSegmentedColormap.from_list("time", TIME_RAMP)
    sc = ax.scatter(pts["east_m"], pts["north_m"], c=hrs, cmap=cmap, s=4, linewidths=0, alpha=0.8, rasterized=True)
    wd = m["wander"]
    for r, label, ls in ((wd["cep50_m"], "50% inside", "--"), (wd["r95_m"], "95% inside", ":")):
        ax.add_patch(plt.Circle((0, 0), r, fill=False, color=INK_2, linewidth=1.3, linestyle=ls))
        ax.annotate(f"{label} {r:.1f} m", (0, r), xytext=(0, 4), textcoords="offset points", ha="center",
                    va="bottom", fontsize=8.5, color=INK_2,
                    bbox=dict(boxstyle="round,pad=0.15", fc=SURFACE, ec="none", alpha=0.85))
    lim = max(wd["r95_m"] * 1.35, 1.0)
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_aspect("equal")
    ax.set_xlabel("east (m)")
    ax.set_ylabel("north (m)")
    ax.set_title("Reported positions at the new spot", fontsize=11, loc="left")
    cb = fig.colorbar(sc, ax=ax, fraction=0.046, pad=0.03)
    cb.set_label("hours at the spot", color=INK_2, fontsize=9)
    cb.ax.tick_params(colors=INK_2, labelsize=8)

    ax = axs[0, 1]
    full = rep.set_index("t")[["actual", "pred"]]
    full = full.reindex(pd.date_range(full.index[0], full.index[-1], freq="1min"))   # gaps stay gaps
    ax.plot(full.index, full["actual"], color=BLUE_LIGHT, lw=1, label="actual error of the minute")
    ax.plot(full.index, full["pred"], color=BLUE, lw=1.3, label="history network (board)")
    ax.set_ylabel("error (m)")
    ax.set_ylim(0, float(np.nanpercentile(full.to_numpy(), 99.9)) * 1.25)
    ax.set_title("Each minute, once the 2-hour count is full", fontsize=11, loc="left")
    leg = ax.legend(frameon=True, fontsize=8.5, loc="upper right", ncol=2, facecolor=SURFACE, edgecolor="none",
                    framealpha=0.9)
    for t in leg.get_texts():
        t.set_color(INK_2)
    import matplotlib.dates as mdates
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b\n%H:%M"))

    ax = axs[1, 0]
    y, p = rep["actual"].to_numpy(), rep["pred"].to_numpy()
    lim = float(max(np.percentile(y, 99.5), np.percentile(p, 99.5)) * 1.05)
    ax.scatter(y, p, s=7, alpha=0.4, color=BLUE, linewidths=0)
    ax.plot([0, lim], [0, lim], color=ORANGE, lw=1.2, ls="--")
    ax.set_xlim(0, lim)
    ax.set_ylim(0, lim)
    ax.set_aspect("equal")
    ax.set_xlabel("actual error of the minute (m)")
    ax.set_ylabel("predicted (m)")
    r2 = m["test"]["History network, int8 (on the board)"]["R2"]
    ax.set_title(f"Predicted vs actual (R² {r2:.2f})", fontsize=11, loc="left")

    ax = axs[1, 1]
    rows = [(n_, m["test"][n_]["MAE_m"], BLUE if n_.startswith("History") else GRAY) for n_ in names]
    if m["window_for_comparison"]:
        rows.append(("At the window (trained there), for comparison", m["window_for_comparison"]["MAE_m"],
                     BLUE_LIGHT))
    yy = np.arange(len(rows))[::-1] * 1.0
    ax.barh(yy, [r[1] for r in rows], color=[r[2] for r in rows], height=0.42)
    for yi, (n_, v, _) in zip(yy, rows):
        ax.text(v, yi, f"  {v:.2f} m", va="center", fontsize=9, color=INK)
        ax.text(0, yi + 0.3, n_, va="bottom", ha="left", fontsize=9, color=INK_2)
    ax.set_yticks([])
    ax.set_ylim(-0.5, yy.max() + 0.85)
    ax.set_xlim(0, max(r[1] for r in rows) * 1.25)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("mean absolute error per minute (m) - lower is better")
    ax.set_title("Same model, new spot", fontsize=11, loc="left")

    fig.suptitle("Final test: the history network at a spot it was never trained on", x=0.07, y=0.975, ha="left",
                 fontsize=15, color=INK, fontweight="bold")
    fig.text(0.07, 0.932, f"{m['spot'] or 'new spot'}  |  {m['hours']:.1f} h standing still  |  "
             f"{m['minutes_with_estimate']:,} minutes with an estimate  |  model trained at the window, not retrained",
             fontsize=10, color=INK_2)
    fig.savefig(path, dpi=150, facecolor=SURFACE)
    if show:
        plt.show()


if __name__ == "__main__":
    main()
