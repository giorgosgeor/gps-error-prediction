#!/usr/bin/env python3
"""
timelapse.py - a video of the GPS wander: the whole recording in about 15 seconds, for the slides.

    python tools/timelapse.py data/gps_recording.csv
    python tools/timelapse.py data/gps_recording.csv --seconds 30 --light     # light background
    python tools/timelapse.py data/gps_recording.csv --for-slide             # wide, no title: sits under a slide title

The board never moved, yet its reported position dances around the true position (the average).
The video shows the latest fixes as a fading trail, the current error as a line from the true
position, and a counter of how far the GPS says the board has "walked" (the sum of the steps
between consecutive fixes, which depends on how often they are taken: every 10 s here).

Needs ffmpeg (https://ffmpeg.org). Writes results/timelapse.mp4 (H.264, plays in PowerPoint)
and results/timelapse_last_frame.png (with --for-slide: timelapse_slide.mp4 and timelapse_slide_last_frame.png).
"""
import argparse
import glob
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from quick_check import EARTH_R, load  # noqa: E402

DARK = {"bg": "#14202B", "ink": "#F5F4EF", "muted": "#C9D3DC", "faint": "#3A4A59", "accent": "#E8743B",
        "trail": "#86B6EF", "cloud": "#5D7FA3"}
LIGHT = {"bg": "#F5F4EF", "ink": "#14202B", "muted": "#56626D", "faint": "#D9D5CA", "accent": "#C8551E",
         "trail": "#2A78D6", "cloud": "#9DB9DA"}


def main():
    ap = argparse.ArgumentParser(description="Time-lapse video of a stationary GPS's wander.")
    ap.add_argument("files", nargs="*", help="CSV files (default: all data/gps_*.csv)")
    ap.add_argument("--seconds", type=float, default=12, help="length of the video (the hold at the end is extra)")
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--trail-min", type=float, default=120, help="minutes of fixes in the fading trail")
    ap.add_argument("--light", action="store_true", help="light background (default: dark, like the title slides)")
    ap.add_argument("--for-slide", action="store_true",
                    help="1650x700, larger text and no title, to fill a slide under its own title")
    ap.add_argument("--out", default=os.path.join(ROOT, "results"))
    args = ap.parse_args()
    files = []
    for a in args.files:
        files += sorted(glob.glob(a)) if any(ch in a for ch in "*?[") else [a]
    files = files or sorted(glob.glob(os.path.join("data", "gps_*.csv")))
    if not files:
        sys.exit("No CSV files found.")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.animation import FFMpegWriter
    from matplotlib.collections import LineCollection
    if not FFMpegWriter.isAvailable():
        sys.exit("ffmpeg not found: install it from https://ffmpeg.org and run again.")
    C = LIGHT if args.light else DARK
    from matplotlib import font_manager
    have = {f.name for f in font_manager.fontManager.ttflist}
    plt.rcParams["font.family"] = next((f for f in ("Arial", "Liberation Sans", "Helvetica") if f in have), "DejaVu Sans")

    df = load(files)
    fix = df[(df["fix_q"] >= 1) & df["lat"].notna() & df["lon"].notna()].sort_values("t").reset_index(drop=True)
    lat0, lon0 = fix["lat"].mean(), fix["lon"].mean()          # the true position: the average of all fixes
    k = math.pi / 180 * EARTH_R
    E = ((fix["lon"] - lon0) * k * math.cos(math.radians(lat0))).to_numpy()
    N = ((fix["lat"] - lat0) * k).to_numpy()
    T = fix["t"]
    t_s = ((T - T.iloc[0]).dt.total_seconds()).to_numpy()
    step = np.hypot(np.diff(E), np.diff(N))
    step[np.diff(t_s) > 15] = 0                                   # no steps across gaps in the recording
    walked = np.concatenate([[0], np.cumsum(step)])
    err = np.hypot(E, N)
    cep50, r95 = float(np.median(err)), float(np.quantile(err, 0.95))
    hours = t_s[-1] / 3600
    hdop = fix["hdop"].to_numpy()

    frames = int(args.seconds * args.fps)
    hold = int(2.5 * args.fps)
    ends = np.searchsorted(t_s, np.linspace(t_s[0], t_s[-1], frames), side="right")
    trail_s = args.trail_min * 60

    if args.for_slide:     # wide, big text, no title (the slide has one)
        fig = plt.figure(figsize=(16.5, 7.0), dpi=100, facecolor=C["bg"])
        ax = fig.add_axes([0.0, 0.02, 0.42, 0.96], facecolor=C["bg"])
        X, fs = 0.47, {"sub": 22, "label": 20, "big": 66, "zero": 44, "now": 20, "foot": 13, "plot": 13}
        rows = {"sub": 0.88, "clock": 0.79, "walk_l": 0.64, "walk": 0.49, "real_l": 0.38, "real": 0.27, "now": 0.15,
                "foot": 0.05}
    else:
        fig = plt.figure(figsize=(12.8, 7.2), dpi=100, facecolor=C["bg"])
        ax = fig.add_axes([0.05, 0.07, 0.48, 0.80], facecolor=C["bg"])
        X, fs = 0.58, {"sub": 16, "label": 15, "big": 48, "zero": 34, "now": 15, "foot": 10, "plot": 10}
        rows = {"title": 0.85, "sub": 0.79, "clock": 0.68, "walk_l": 0.55, "walk": 0.44, "real_l": 0.33, "real": 0.24,
                "now": 0.13, "foot": 0.06}
    lim = 9.0
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_aspect("equal")
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_xticks([])
    ax.set_yticks([])
    for r, label in ((cep50, "half the fixes inside"), (r95, "95% inside")):
        ax.add_patch(plt.Circle((0, 0), r, fill=False, color=C["muted"], lw=1, ls=(0, (4, 4)), alpha=0.6))
        ax.text(r * math.cos(math.radians(50)), r * math.sin(math.radians(50)), f" {label} {r:.1f} m",
                color=C["muted"], fontsize=fs["plot"], ha="left", va="bottom", alpha=0.9)
    ax.plot([lim - 5.5, lim - 0.5], [-lim + 0.5, -lim + 0.5], color=C["muted"], lw=1.5)    # 5 m scale bar
    ax.text(lim - 3.0, -lim + 0.75, "5 m", color=C["muted"], fontsize=fs["plot"], ha="center")
    cloud = ax.scatter([], [], s=2, color=C["cloud"], alpha=0.25, linewidths=0)
    trail = LineCollection([], linewidths=1.2)
    ax.add_collection(trail)
    errline, = ax.plot([], [], color=C["accent"], lw=2, zorder=6)                     # above the labels
    dot, = ax.plot([], [], "o", ms=11, color=C["accent"], mec=C["bg"], mew=2, zorder=7)
    ax.plot([0], [0], "+", ms=18, mew=2.5, color=C["ink"])
    ax.text(0.35, -0.55, "true position\n(it never moved)", color=C["ink"], fontsize=fs["plot"], ha="left", va="top",
            zorder=5, bbox=dict(boxstyle="round,pad=0.2", fc=C["bg"], ec="none", alpha=0.75))

    if "title" in rows:
        fig.text(X, rows["title"], "A GPS board that never moved", color=C["ink"], fontsize=24, fontweight="bold")
    fig.text(X, rows["sub"], f"{hours:.0f} hours at a window, in {args.seconds:.0f} seconds", color=C["muted"],
             fontsize=fs["sub"])
    clock = fig.text(X, rows["clock"], "", color=C["muted"], fontsize=fs["label"])
    fig.text(X, rows["walk_l"], "Distance the GPS says it walked", color=C["muted"], fontsize=fs["label"])
    km = fig.text(X, rows["walk"], "", color=C["accent"], fontsize=fs["big"], fontweight="bold")
    fig.text(X, rows["real_l"], "Distance it really moved", color=C["muted"], fontsize=fs["label"])
    fig.text(X, rows["real"], "0 m", color=C["ink"], fontsize=fs["zero"], fontweight="bold")
    now = fig.text(X, rows["now"], "", color=C["muted"], fontsize=fs["now"])
    fig.text(X, rows["foot"], "Fixes every 10 s; trail = last %d min; orange line = the error right now" % args.trail_min,
             color=C["muted"], fontsize=fs["foot"], alpha=0.8)

    def draw(i):
        j = ends[min(i, frames - 1)] - 1
        cloud.set_offsets(np.column_stack([E[: j + 1], N[: j + 1]]))
        a = np.searchsorted(t_s, t_s[j] - trail_s)
        if j - a >= 1:
            pts = np.column_stack([E[a: j + 1], N[a: j + 1]])
            segs = np.stack([pts[:-1], pts[1:]], axis=1)
            age = np.linspace(0.05, 1, len(segs)) ** 1.5
            rgb = matplotlib.colors.to_rgb(C["trail"])
            trail.set_segments(segs)
            trail.set_color([(*rgb, al) for al in age])
        errline.set_data([0, E[j]], [0, N[j]])
        dot.set_data([E[j]], [N[j]])
        t = T.iloc[j]
        clock.set_text(f"{t:%a %d %b, %H:%M} UTC  ·  hour {t_s[j] / 3600:.0f} of {hours:.0f}")
        km.set_text(f"{walked[j] / 1000:.1f} km")
        now.set_text(f"Error now: {err[j]:.1f} m   \u00b7   the GPS only says HDOP {hdop[j]:.2f}"
                     if np.isfinite(hdop[j]) else f"Error now: {err[j]:.1f} m")

    os.makedirs(args.out, exist_ok=True)
    stem = "timelapse_slide" if args.for_slide else "timelapse"
    path = os.path.join(args.out, stem + ".mp4")
    writer = FFMpegWriter(fps=args.fps, codec="libx264", bitrate=-1,
                          extra_args=["-preset", "veryfast", "-crf", "23", "-pix_fmt", "yuv420p", "-movflags",
                                      "+faststart"])
    with writer.saving(fig, path, dpi=100):
        for i in range(frames + hold):
            draw(i)
            writer.grab_frame(facecolor=C["bg"])
            if i % (5 * args.fps) == 0:
                print(f"  {i / args.fps:4.0f} s of {(frames + hold) / args.fps:.0f} s", end="\r")
    fig.savefig(os.path.join(args.out, stem + "_last_frame.png"), facecolor=C["bg"])
    print(f"\nSaved {path} ({os.path.getsize(path) / 1e6:.1f} MB) and {stem}_last_frame.png: "
          f"the GPS 'walked' {walked[-1] / 1000:.1f} km in {hours:.0f} h.")


if __name__ == "__main__":
    main()
