# A GPS that predicts its own errors

A GPS that never moves still reports a position that wanders by a few metres.
Because the board is stationary, its true position is the long-run average, so
every reading's distance from that average is a measured error, with no manual
labelling. This project logs that error with a **LilyGO T-Beam Supreme**
(ESP32-S3, L76K GPS), then uses FFT and machine learning to explain and predict
it. Two small neural networks, compacted to 8-bit integers, run live on the board.

Everything is Python: **MicroPython** on the board, normal Python on the laptop.
Pin numbers and setup steps follow the course slides (*LILYGO T-Beam SUPREME -
Micropython*).

```
board/              MicroPython files that go onto the board
  main.py             logging loop + live network predictions
  config.py           pins and settings (already set for the T-Beam Supreme)
  pmu.py              switches on the GPS and sensor power (AXP2101 power chip)
  gps.py              GPS (NMEA) parser
  sensors.py          optional sensor drivers (switched off in config.py)
  storage.py          saves the data on the board itself (no laptop needed)
  screen.py           status page on the board's OLED screen
  tinynet.py          runs the compacted networks (model.json, model_hist.json)
  forecast.py         the board's own 2-hour average position, for the history network
tools/              Python for the laptop
  logger.py           saves the board's output to data/*.csv
  quick_check.py      checks the data and makes the first figure
  train.py            80/20 split, ML, FFT; exports model.json and model_hist.json
  window_sweep.py     how long the board must stand still: history network with 5 min ... 6 h averages
  test_new_spot.py    final test: the history network at a new spot, without retraining
  move_alarm.py       "someone moved me!": a move alarm, tested with FAKE moves added to the recording
  timelapse.py        video of the wander (the whole recording in 12 s) for the slides; needs ffmpeg
data/               gps_recording.csv: the 71-hour recording (location hidden)
results/            created by train.py: model.json, model_hist.json, results.png, history.png, summary.md
                    window_sweep.py adds window_sweep.png/.md; test_new_spot.py fills results/new_spot/;
                    move_alarm.py adds move_alarm.png/.md; timelapse.py adds timelapse.mp4
```

```
 T-Beam on a phone charger (MicroPython)          Laptop (Python)
 GPS -->             main.py --> /data on the board ==copy==> data/*.csv
                        |  (or live over USB with logger.py)        |
                     OLED status                                train.py
        +------- model.json + model_hist.json  <--------------------+
   tinynet.py predicts the GPS error live (pred_err_m column)
```

## 1. Put MicroPython on the board

This replaces the firmware that is on the board now. The course slides show how
to go back to the factory firmware later if you need to.

1. Install [Thonny](https://thonny.org) on the laptop and plug in the board.
2. In Thonny: **Run > Configure interpreter**, choose **MicroPython (ESP32)** and
   the board's port.
3. Click **Install or update MicroPython (esptool)** and set:
   - Target port: the board
   - tick **Erase all flash before installing**
   - MicroPython family: **ESP32-S3**
   - variant: **Espressif • ESP32-S3**
   - version: the newest
4. Click **Install**. If it can't connect, unplug the board, hold **BOOT** while
   plugging it back in, release BOOT, re-select the port and click Install again.
5. Press **RST** on the board. Thonny's Shell should show `MicroPython v1.…` and `>>>`.

Use this normal MicroPython, not the course's `micropython_microlite.bin`: that
one adds TensorFlow Lite, which this project doesn't need because its network
runs in plain MicroPython (`tinynet.py`).

## 2. Copy the board code onto it

1. `board/config.py` is already set for the T-Beam Supreme: GPS on IO9/IO8,
   screen on I2C IO17/IO18, power chip on IO42/IO41.
2. In Thonny's **Files** panel, open the project's `board/` folder, select all
   eight files and choose **Upload to /**.
3. Press **RST** (or Ctrl+D in the Shell). You should see something like:

```
# ===== Stationary GPS logger v2.6 (MicroPython, T-Beam Supreme) =====
# Power chip: AXP2101 - power on, sensors switched off for 1 s for a clean start
# I2C devices found: 0x1C 0x3C 0x51 0x77
#   0x1C magnetometer (QMC6310), 0x3C OLED screen, 0x51 real-time clock, 0x77 BME280
# SD card slot: empty
# Model: no model.json on the board yet - logging only.
# GPS: receiving data at 9600 baud on pin 9
# GPS fix acquired with 8 satellites - logging positions now
D,40735,2026-11-15T13:24:40.00Z,1,3,45.5000062,9.2000025,124.50,...
```

The GPS needs its antenna connected and a view of the sky; the first fix can take
1-15 minutes. `main.py` starts by itself whenever the board gets power.

## 3. Collect the data

### Option A: the board on a phone charger, no laptop (recommended)

The board saves its own data, so the laptop can go with you.

1. Put the board where it will stay for the next 3-5 days: by a window (south-facing
   is best in Cyprus) or outside, antenna up, taped down so it can't move.
2. Plug it into a phone charger. It starts logging by itself and saves one row every
   10 s to `data/gps_YYYYMMDD.csv` on the board (one file per day, UTC), about 1 MB a
   day. At start-up it prints how many days of room it has.
3. The screen shows the status for the first 10 minutes, then turns off to avoid
   burn-in. **Press BOOT** to see it again for a minute:

```
GPS FIX 7 sats      <- or "NO FIX 3 sats" while it searches
HDOP 1.02           <- plus "~2.3m" once model.json is on the board
34 in view          <- satellites the receiver can see
SNR 25 dB-Hz        <- average signal strength of the satellites
saved 1234          <- rows saved since it was last powered on
2h avg ~1.8m        <- history network, after ~2 h standing still
                       (before that: "2h avg 37/96 min", minutes collected; without
                       model_hist.json: "free 5.4d", days of room left)
up 3h12m
21:29:51 UTC
```

**Copying the files to the laptop** (as often as you like, e.g. every day or two):

1. Unplug the USB cable at the **charger** end and plug it into the laptop. Try not
   to move the board: its true position is the average of all its fixes.
2. Open Thonny, click **Stop**, and in the Files panel open `data` under
   *MicroPython device*.
3. Select the `gps_….csv` files, right-click and choose **Download to …**, and save
   them into the project's `data/` folder.
4. Plug the cable back into the charger: logging carries on and adds to today's file.

Only delete files on the board (right-click > **Delete**) once they are safely on
the laptop and the screen says it is running low on room. The board stops saving by
itself before its storage is completely full ("STORAGE FULL" on the screen).

If the board ever crashes, it writes the error to `data/errors.txt` and restarts
itself after 10 seconds. Every start-up is noted in `data/boots.txt` with the time
and the reason (power-on, RST button, crash restart...), so you can see afterwards
whether it ran without interruption. The messages from the latest start-up (power
chip, sensors found, storage room) are in `data/startup.txt`: double-click it in
Thonny's Files panel to read it, even if the Shell missed them. If it loses power, it starts again by itself when power
comes back, and loses at most the last minute of data.

### Option B: live over USB to the laptop

```
pip install -r requirements.txt
python tools/logger.py
```

If several serial ports are listed, run again with `--port COM5` (Windows),
`--port /dev/ttyACM0` (Linux) or `--port /dev/cu.usbmodem…` (Mac). When it
connects it restarts `main.py` on the board (like Ctrl+D in Thonny) so the log
starts with the board's checks. It saves three files in `data/`:

| file | what it is |
|---|---|
| `gps_<date>_<time>.csv`  | one row per second: what you analyse and train on |
| `gps_<date>_<time>.nmea` | the raw GPS sentences, as a backup |
| `gps_<date>_<time>.log`  | the board's status messages |

Either way, after the first 30-60 minutes run `python tools/quick_check.py` on the
data. If it says **"OK: the GPS position wanders"**, the project works.
`quick_check.py` and `train.py` read both kinds of files, and if the same second is
in both, they use it once.

If you use Option B, leave it logging for **3-5 days**:

- **Stop the laptop from sleeping**, or logging stops.
  Windows: Settings > System > Power > Sleep: Never (when plugged in).
  Mac: `caffeinate -i python tools/logger.py`. Linux: `systemd-inhibit python tools/logger.py`.
- Tape the board down by the window and don't move it: its true position is the
  average of all its fixes.
- If the USB cable drops out, the logger reconnects and keeps writing to the same files.

## 4. Train the models

```
python tools/train.py
```

It reads every `data/gps_*.csv` and writes to `results/`:

| output | what it is |
|---|---|
| `model.json` | the compacted network for the board (about 2 KB) |
| `model_hist.json` | the history network for the board (about 3 KB) |
| `history.png` | the history network: predicted vs actual, and over time |
| `results.png` | six figures: network vs reality, predictors, predicted vs actual, FFT, daily repeat, history network |
| `summary.md` | the result tables, ready to paste into the report |
| `metrics.json` | the same numbers for code |

What it does:

1. **Splits by time**: the first 80% trains, the last 20% tests. Never a random
   split: neighbouring seconds are almost identical, so a random split would leak
   test data into training. The true position is the average of the training
   rows only.
2. **Machine learning**: a tiny neural network (inputs -> 16 -> 8 -> 1) predicts how
   far off the GPS is right now, from what any GPS user can see: satellites used,
   signal strength, HDOP/PDOP/VDOP, reported speed, time of day and position in
   the sidereal day. It is compared with simple baselines. The weights are
   compacted to 8-bit integers (int8) with one scale per layer, so the whole
   network is 444 bytes.
3. **FFT**: finds the repeating cycles in the error (expect about 24 h and its
   halves: the satellite geometry repeats daily).
4. **Day-to-day shift**: GPS satellites repeat their positions every *sidereal*
   day (23 h 56 min), so the error pattern should repeat about 3.9 minutes
   earlier each day. Needs at least 2 days of data.
5. **History network**: for a board that stands still. Besides the live numbers it
   gets, per minute, where the GPS puts the board now and in the last 3 minutes
   compared with the board's own 2-hour average position (`--hist-window`). The
   features come from `board/forecast.py`, the same code the board runs, so laptop
   and board compute identical inputs. Compared with "always the average" and
   "distance from the 2-hour average".

Sections that need more data say so and are skipped.

## 5. Run the network on the board

1. Open Thonny, click **Stop**, and upload `results/model.json` and
   `results/model_hist.json` to the board (same way as before, to `/`).
2. Reset the board. It now prints something like
   `# Model: model.json loaded - 13 inputs, 369 parameters (weights as int8)`
   and every CSV row gets a `pred_err_m` value: the network's live estimate of
   how many metres off the GPS is. Inputs are limited to +-3 standard deviations of
   the training data, so unfamiliar conditions (a fresh fix with few satellites,
   much stronger signals outdoors) can't push the estimate to extremes. It appears
   only while the GPS has a fix.
3. The history network needs the board to stand still: after about 2 hours (96 of
   the last 120 minutes with a fix) line 6 of the screen changes from
   `2h avg 37/96 min` to `2h avg ~1.8m`, re-estimated every minute. Unplugging the
   board starts the count again, and so does a substantial move that the GPS confirms:
   each minute at least 15 m from the board's average, 2 minutes in a row
   (`MOVE_RESTART_M`, `MOVE_RESTART_MIN` in `config.py`). In 3 days no minute strayed more
   than 11.9 m by wander alone; with fake moves added, 8 m never restarted it, 15 m did
   within about 6 minutes and 20 m or more within 2. Bumps and nudges never restart it.
4. Close Thonny and start `logger.py` again. Its status line shows the live
   prediction, and the CSV lets you compare predictions with the real error.

## 6. Final test: a new spot, without retraining

The history network only uses where the GPS puts the board compared with the board's own
average, so it should work at a spot it was never trained on. To check:

1. Move the board to a different spot (another window or a balcony, a different view of the
   sky), with `model.json` and `model_hist.json` on it, and leave it untouched for 12 h or more
   (24 h covers a full day; 40 h or more also repeats the day-to-day check). Note the time.
2. Copy the board's `data/gps_YYYYMMDD.csv` files into `data/` as usual.
3. Run, with the time (UTC) the board was in place:

```
python tools/test_new_spot.py data/gps_20261130.csv data/gps_20261201.csv --start 2026-11-30T11:05 --spot "north window"
```

Nothing is retrained: the saved rows are replayed through the board's own `forecast.py` and
`tinynet.py`, so the estimates are the ones the board showed on its screen (on the window
recording this replay gives exactly train.py's numbers). The true position is the average of
all fixes at the new spot. It writes `results/new_spot/summary.md` (the table and the text for
the report), `metrics.json` and `new_spot.png`. If the files also hold rows from before the
move, it warns where the position jumped. Each restart of the board starts the 2-hour count again,
and the replay does the same.

## Results (71-hour recording, 26-29 November 2026)

The board sat untouched at an indoor window for 71.1 h (25,607 rows, 99.9% with a fix).
Full numbers: `results/summary.md` and `results/metrics.json`; figure: `results/results.png`.

- **Wander:** half the fixes within 2.0 m of the true position (CEP50), 95% within 5.3 m.
  Added up fix by fix (every 10 s), the GPS says the board "walked" 16.2 km in 71 h without
  moving (its own speed reading: median 0.23 km/h). Video: `results/timelapse.mp4`.
- **Network (on the board):** test R² = 0.01, MAE 1.16 m, no better than HDOP alone
  (R² = 0.02). At one spot these totals barely change: the GPS reported 12 satellites in use
  in 99% of rows (12 is the most the NMEA GGA sentence can show, while a median of 22 had a
  signal) and HDOP stayed near 1.0, so they carry almost no information about the error.
  Seven network sizes (`results/size_sweep.md`) all land near R² = 0.
- **Daily repeat:** the error matches the next day's best at a shift of -4.07 min
  (correlation 0.23 vs 0.11 at exactly 24 h): the GPS satellites' daily repeat.
- **History network (board standing still, 2-hour average as input):** test R² = 0.63,
  MAE 0.71 m per minute (853 test minutes), against R² 0.00 for always guessing the
  average and 0.65 for simply taking the distance from the 2-hour average. Knowing its
  own recent average is what makes the error predictable; the network matches that
  simple rule rather than beating it.
- **How long it must stand still** (`results/window_sweep.md`): with a 5-minute average the
  history network scores R² = 0.17, with 30 min 0.41, 1 h 0.55, 2 h 0.63, 6 h 0.71. The error
  drifts slowly, so short averages drift with it: averaging 5 minutes only brings it from
  2.8 m to 2.1 m (RMS), and it takes about 2 hours to reach 1 m. With short averages the
  network clearly beats the plain distance (0.17 vs -0.10 at 5 min); from about 1 hour on,
  the plain distance is as good.
- **"Someone moved me!"** (`results/move_alarm.md`, synthetic test): the recording has no real
  moves, so fake ones were added to its test period (300 per size, random direction). An alarm
  on the board's own number - the distance of each minute from its 2-hour average - with a
  threshold set on the training period: going off after 1 minute above 12.5 m it catches 90% of
  moves from 13 m; after 10 minutes above 4.2 m, 90% of moves from 7 m. No false alarms in the
  3 days. GPS wander comes and goes within minutes, a real move stays.

**About the data file:** `data/gps_recording.csv` is the recording with every position
shifted by one constant, so the average sits at 35.000 N, 33.000 E. This hides where the
board was without changing any error (all errors are offsets from the average). Train on it
with `python tools/train.py data/gps_recording.csv`.

## How it was tested

There was no board available while writing this, so the code was tested in a
simulator: the MicroPython files ran unmodified under normal Python against a
model of the T-Beam Supreme. It had a simulated GPS stream (including corrupted
sentences, outages and other baud rates) that only talks once the power chip
has switched its rail on, plus a simulated AXP2101 power chip. It also covered
swapped GPS pins and a missing power chip. On-board saving was tested across a
restart: the board went on adding to the same file with no second header, and
`quick_check.py` read the copied files. The real board then recorded for 71 h.

- The network on the simulated board gave the same predictions as the laptop to
  within 0.024 m on 1,721 rows.
- `test_new_spot.py` replays rows through the board's own `forecast.py` and `tinynet.py`. On the
  window recording it reproduces train.py's history-network results exactly (853 test minutes,
  MAE 0.71 m, R² 0.63; identical prediction for every minute).

On real hardware, if anything looks wrong on the first boot, the `#` lines in
Thonny's shell say what was found.

Note for the report: MicroPython on the ESP32-S3 uses 32-bit floats, which would
round a latitude to about 0.4 m. That's why `gps.py` keeps positions as exact
integers (degrees x 10,000,000) and never turns them into floats.

## Troubleshooting

| what you see | what to do |
|---|---|
| `GPS: no data at any baud rate` | It then retries with the pins swapped by itself. If it stays silent, check the `Power chip:` line and send me all the `#` lines. |
| GPS talks but never gets a fix | Check the GPS antenna is screwed on, and move the board right against the window or outside. |
| Install fails with "Wrong boot mode" or stays on "Connecting…" | Hold **BOOT** while plugging the board in, release it, re-select the port and click Install again. |
| quick_check says the position is NOT changing | The GPS may have "static hold" on. Send me a few CSV rows. |
| `Can't open COM5 ... Access denied` | Close Thonny or any other serial program. |
| Thonny: `Connection lost -- ClearCommError failed` | The board's USB port disappeared: the board restarted or the cable moved. Click **Stop** to reconnect (re-select the port in the bottom-right corner if needed). The `# Started after:` line says why it restarted. |
| Nothing prints after reset | Make sure the file on the board is called `main.py`, and that Thonny isn't stopping it. |

## The CSV columns

Files from `logger.py` have all the columns below, one row per second. Files the
board saves itself (`data/gps_YYYYMMDD.csv`) have a smaller set, one row every 10 s:
`gps_utc, fix_q, lat, lon, alt_m, speed_kmh, sats_used, sats_view, sats_tracked,
snr_mean, n_strong, hdop, pdop, vdop, temp_c, press_pa, hum_pct, acc_std_mg, moved,
session, pred_err_m`. The columns from `temp_c` to `moved` stay empty: this project
doesn't use them. The published `data/gps_recording.csv` keeps only the GPS columns.

| column | meaning |
|---|---|
| `pc_utc` | laptop time when the row arrived (UTC) |
| `ms` | milliseconds since the board started |
| `gps_utc` | the GPS's own time for this position (UTC) |
| `fix_q` | 0 = no fix, 1 = GPS fix, 2 = DGPS/SBAS-corrected fix |
| `fix_type` | 1 = none, 2 = 2D, 3 = 3D |
| `lat`, `lon` | reported position in degrees (7 decimals = about 1 cm) |
| `alt_m` | altitude above sea level (m) |
| `geoid_m` | geoid height used by the GPS (m) |
| `speed_kmh` | reported speed; the board is still, so any speed is error too |
| `sats_used` | satellites used in the position |
| `sats_view` | satellites the GPS says are above the horizon |
| `sats_tracked` | satellites with a signal |
| `snr_mean`, `snr_max` | signal strength of tracked satellites (dB-Hz) |
| `n_strong` | satellites with signal strength 35 dB-Hz or more |
| `hdop`, `pdop`, `vdop` | dilution of precision: how well spread the satellites are (lower = better) |
| `temp_c`, `press_pa`, `hum_pct` | weather-sensor columns, kept for compatibility; empty (switched off) |
| `acc_g`, `acc_std_mg`, `gyro_max_dps`, `tilt_deg`, `moved` | unused columns, kept for compatibility; always empty |
| `session` | resting-position number; always 0 here |
| `nmea_ok`, `nmea_bad` | GPS sentences received correctly / corrupted this second |
| `pred_err_m` | the on-board network's estimate of the current error (empty without model.json) |
