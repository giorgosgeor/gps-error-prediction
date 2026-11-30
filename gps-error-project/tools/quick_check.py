#!/usr/bin/env python3
"""
quick_check.py - check that the GPS position really wanders, and make the
first figure for your report.

    pip install pandas matplotlib
    python tools/quick_check.py                         # newest CSV in data/
    python tools/quick_check.py data/gps_20261115_150000.csv
    python tools/quick_check.py data/gps_*.csv          # several runs together

Run it after 30-60 minutes of logging. If it says the position wanders, the
project works and you can leave the board logging for 3-5 days.

The board never moves, so its true position is the average of all readings.
Every reading's distance from that average is the GPS error.
"""
import argparse
import glob
import math
import os
import sys

try:
    import numpy as np
    import pandas as pd
except ImportError:
    sys.exit("Missing libraries. Install them with:  pip install pandas matplotlib")

EARTH_R = 6371008.8  # metres

# Colors (light chart palette)
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_2 = "#52514e"
GRID = "#e6e5e0"
SPINE = "#bdbcb6"
BLUE = "#2a78d6"
BLUE_LIGHT = "#86b6ef"
TIME_RAMP = ["#86b6ef", "#3987e5", "#1c5cab", "#0d366b"]


def find_files(args_files):
    files = []
    for a in args_files:
        files += sorted(glob.glob(a)) if any(ch in a for ch in "*?[") else [a]
    if not files:
        cands = sorted(glob.glob(os.path.join("data", "gps_*.csv")), key=os.path.getmtime)
        if not cands:
            sys.exit("No CSV given and none found in data/. Run tools/logger.py, or copy the board's "
                 "data/gps_*.csv files into data/ first.")
        files = [cands[-1]]
    for f in files:
        if not os.path.exists(f):
            sys.exit(f"File not found: {f}")
    return files


def load(files):
    """Reads files from logger.py (laptop, one row per second) and from the board's own
    storage (data/gps_YYYYMMDD.csv, one row every 10 s, no pc_utc column) alike."""
    frames = []
    for i, f in enumerate(files):
        df = pd.read_csv(f)
        df["file"] = i
        frames.append(df)
    df = pd.concat(frames, ignore_index=True)
    if "pc_utc" in df:
        df["pc_utc"] = pd.to_datetime(df["pc_utc"], utc=True, format="ISO8601", errors="coerce")
    else:
        df["pc_utc"] = pd.Series(pd.NaT, index=df.index, dtype="datetime64[ns, UTC]")
    # time of each reading: the GPS's own UTC clock, or the laptop clock if the GPS had none yet
    gps_t = pd.to_datetime(df["gps_utc"], utc=True, format="ISO8601", errors="coerce")
    df["t"] = gps_t.fillna(df["pc_utc"])
    df["has_gps_time"] = gps_t.notna()
    df = df[df["t"].notna()].sort_values(["t", "file"])
    # the same second can be in two files (laptop log + board copy): keep it once
    df = df[~(df["has_gps_time"] & df["t"].duplicated())]
    # columns that only older files have (motion sensor, resting position): fill if missing
    if "moved" not in df:
        df["moved"] = np.nan
    if "session" not in df:
        df["session"] = 0
    return df.reset_index(drop=True)


def add_errors(fix):
    """East/north/up error in metres from the mean position of each session."""
    parts = []
    for _, g in fix.groupby("session", dropna=False):
        g = g.copy()
        lat0, lon0 = g["lat"].mean(), g["lon"].mean()
        k = math.pi / 180 * EARTH_R
        g["east_m"] = (g["lon"] - lon0) * k * math.cos(math.radians(lat0))
        g["north_m"] = (g["lat"] - lat0) * k
        g["up_m"] = g["alt_m"] - g["alt_m"].mean()
        parts.append(g)
    out = pd.concat(parts).sort_values("t")
    out["horiz_err_m"] = np.hypot(out["east_m"], out["north_m"])
    return out


def style_axes(ax):
    ax.set_facecolor(SURFACE)
    ax.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(SPINE)
    ax.tick_params(colors=INK_2, labelsize=9)
    ax.xaxis.label.set_color(INK_2)
    ax.yaxis.label.set_color(INK_2)
    ax.title.set_color(INK)


def make_figure(e, stats, out_png, show):
    import matplotlib
    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    hours = (e["t"] - e["t"].iloc[0]).dt.total_seconds() / 3600
    pts = e.assign(hours=hours)
    if len(pts) > 60000:                                    # keep plotting fast on multi-day logs
        pts = pts.sample(60000, random_state=0).sort_values("t")

    fig, axs = plt.subplots(2, 2, figsize=(12, 9.2), facecolor=SURFACE)
    fig.subplots_adjust(left=0.07, right=0.97, top=0.88, bottom=0.07, hspace=0.32, wspace=0.22)
    for ax in axs.flat:
        style_axes(ax)

    # 1. scatter of positions
    ax = axs[0, 0]
    cmap = LinearSegmentedColormap.from_list("time", TIME_RAMP)
    sc = ax.scatter(pts["east_m"], pts["north_m"], c=pts["hours"], cmap=cmap, s=4, linewidths=0,
                    alpha=0.8, rasterized=True)
    for r, label, ls in ((stats["cep50"], "50% inside", "--"), (stats["r95"], "95% inside", ":")):
        ax.add_patch(plt.Circle((0, 0), r, fill=False, color=INK_2, linewidth=1.4, linestyle=ls))
        ax.annotate(f"{label} {r:.1f} m", (0, r), xytext=(0, 4), textcoords="offset points",
                    ha="center", va="bottom", fontsize=9, color=INK_2,
                    bbox=dict(boxstyle="round,pad=0.15", fc=SURFACE, ec="none", alpha=0.85))
    ax.plot(0, 0, marker="+", color=INK, markersize=12, markeredgewidth=1.6)
    lim = max(stats["r95"] * 1.35, np.abs(pts[["east_m", "north_m"]]).quantile(0.995).max() * 1.05, 0.5)
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_aspect("equal")
    ax.set_xlabel("east (m)")
    ax.set_ylabel("north (m)")
    ax.set_title("Reported positions of a board that never moved", fontsize=11, loc="left")
    cb = fig.colorbar(sc, ax=ax, fraction=0.046, pad=0.03)
    cb.set_label("hours since start", color=INK_2, fontsize=9)
    cb.ax.tick_params(colors=INK_2, labelsize=8)
    cb.outline.set_edgecolor(SPINE)

    # 2. horizontal error over time
    ax = axs[0, 1]
    he = e.set_index("t")["horiz_err_m"]
    med = he.rolling("60s").median()
    ax.plot(hours, he.values, color=BLUE_LIGHT, linewidth=0.7, label="each second", rasterized=True)
    ax.plot(hours, med.values, color=BLUE, linewidth=2, label="1-minute median")
    ax.set_xlabel("hours since start")
    ax.set_ylabel("distance from true position (m)")
    ax.set_ylim(bottom=0)
    ax.set_title("Horizontal error over time", fontsize=11, loc="left")
    leg = ax.legend(loc="lower right", bbox_to_anchor=(1, 1.0), ncol=2, fontsize=8.5, frameon=False,
                    borderaxespad=0.2, handlelength=1.6)
    for t in leg.get_texts():
        t.set_color(INK_2)

    # 3. altitude error over time
    ax = axs[1, 0]
    up = e.set_index("t")["up_m"]
    ax.axhline(0, color=SPINE, linewidth=1)
    ax.plot(hours, up.values, color=BLUE_LIGHT, linewidth=0.7, label="each second", rasterized=True)
    ax.plot(hours, up.rolling("60s").median().values, color=BLUE, linewidth=2, label="1-minute median")
    ax.set_xlabel("hours since start")
    ax.set_ylabel("altitude minus its average (m)")
    ax.set_title("Altitude error over time", fontsize=11, loc="left")
    leg = ax.legend(loc="lower right", bbox_to_anchor=(1, 1.0), ncol=2, fontsize=8.5, frameon=False,
                    borderaxespad=0.2, handlelength=1.6)
    for t in leg.get_texts():
        t.set_color(INK_2)

    # 4. error vs HDOP
    ax = axs[1, 1]
    h = pts.dropna(subset=["hdop"])
    ax.scatter(h["hdop"], h["horiz_err_m"], s=4, color=BLUE_LIGHT, alpha=0.5, linewidths=0, rasterized=True)
    hh = e.dropna(subset=["hdop"])
    if hh["hdop"].nunique() >= 4 and len(hh) >= 120:
        bins = pd.qcut(hh["hdop"], q=min(8, hh["hdop"].nunique()), duplicates="drop")
        grp = hh.groupby(bins, observed=True).agg(x=("hdop", "median"), y=("horiz_err_m", "median"),
                                                  n=("hdop", "size"))
        grp = grp[grp["n"] >= 30]
        ax.plot(grp["x"], grp["y"], color=BLUE, linewidth=2, marker="o", markersize=6,
                markeredgecolor=SURFACE, markeredgewidth=1.5)
        if len(grp):
            last = grp.iloc[-1]
            ax.annotate("median per HDOP group", (last["x"], last["y"]), xytext=(6, 6),
                        textcoords="offset points", fontsize=8.5, color=INK_2)
    ax.set_xlabel("HDOP (reported by the GPS - lower = better satellite geometry)")
    ax.set_ylabel("distance from true position (m)")
    ax.set_ylim(bottom=0)
    ax.set_title("Does the GPS's own quality number predict its error?", fontsize=11, loc="left")

    fig.suptitle("Stationary GPS check", x=0.07, y=0.975, ha="left", fontsize=15, color=INK,
                 fontweight="bold")
    fig.text(0.07, 0.928,
             f"{stats['n_fix']:,} positions over {stats['duration_h']:.1f} h  |  half of them within "
             f"{stats['cep50']:.1f} m, 95% within {stats['r95']:.1f} m  |  altitude spread (std) "
             f"{stats['alt_std']:.1f} m  |  avg {stats['sats']:.1f} satellites",
             fontsize=10, color=INK_2)
    fig.savefig(out_png, dpi=150, facecolor=SURFACE)
    print(f"\nFigure saved: {out_png}")
    if show:
        plt.show()


def main():
    ap = argparse.ArgumentParser(description="Check a stationary GPS log and plot it.")
    ap.add_argument("files", nargs="*", help="CSV file(s) from logger.py (default: newest in data/)")
    ap.add_argument("--no-show", action="store_true", help="save the figure without opening a window")
    args = ap.parse_args()

    files = find_files(args.files)
    df = load(files)
    print(f"Read {len(df):,} rows from {len(files)} file(s): {', '.join(os.path.basename(f) for f in files)}")

    has_fix = (df["fix_q"] >= 1) & df["lat"].notna() & df["lon"].notna()
    moved = df["moved"] == 1
    fix = df[has_fix & ~moved]
    n_moved = int((has_fix & moved).sum())
    if fix.empty:
        print("\nNo rows with a GPS fix yet.")
        print("  - Give it 1-15 minutes after power-up, with the GPS antenna at a window.")
        print("  - Check the board's messages in the logger window for 'GPS fix acquired'.")
        sys.exit(1)

    e = add_errors(fix)
    span = e["t"].iloc[-1] - e["t"].iloc[0]
    stats = {
        "n_fix": len(e),
        "duration_h": span.total_seconds() / 3600,
        "cep50": float(e["horiz_err_m"].median()),
        "r95": float(e["horiz_err_m"].quantile(0.95)),
        "max": float(e["horiz_err_m"].max()),
        "alt_std": float(e["up_m"].std()),
        "sats": float(e["sats_used"].mean()),
        "unique": int(e[["lat", "lon"]].drop_duplicates().shape[0]),
    }

    print(f"\nLogged for {stats['duration_h']:.2f} h. Rows with a fix: {len(e):,} "
          f"of {len(df):,} ({100 * has_fix.mean():.0f}%)")
    if n_moved:
        print(f"Skipped {n_moved:,} rows marked as moved.")
    n_sessions = e.groupby("session").ngroups
    if n_sessions > 1:
        print(f"The board settled in {n_sessions} different positions; each one gets its own average.")
    print(f"\n  Satellites used (average)       {stats['sats']:.1f}")
    print(f"  HDOP (median)                   {e['hdop'].median():.2f}")
    print(f"  Different positions reported    {stats['unique']:,}")
    print(f"  East-west spread (std)          {e['east_m'].std():.2f} m")
    print(f"  North-south spread (std)        {e['north_m'].std():.2f} m")
    print(f"  Half the readings within        {stats['cep50']:.2f} m   (CEP50)")
    print(f"  95% of readings within          {stats['r95']:.2f} m   (R95)")
    print(f"  Furthest reading                {stats['max']:.2f} m")
    print(f"  Altitude spread (std)           {stats['alt_std']:.2f} m")

    print()
    if stats["unique"] <= 3 or e["horiz_err_m"].std() < 0.05:
        print("WARNING: the position is NOT changing. Either the GPS has 'static hold' turned on")
        print("  (it freezes the position when it thinks it is not moving), or something is")
        print("  rounding the numbers. Send me a few CSV rows and I'll help you sort it out.")
    else:
        print("OK: the GPS position wanders even though the board never moved. The project works!")
    if stats["duration_h"] < 0.5:
        print("Note: that's under 30 minutes of data. Log longer for a meaningful picture,")
        print("      and 3-5 days in total for training the models.")

    out_png = os.path.splitext(files[0])[0] + "_quick_check.png"
    make_figure(e, stats, out_png, show=not args.no_show)


if __name__ == "__main__":
    main()
