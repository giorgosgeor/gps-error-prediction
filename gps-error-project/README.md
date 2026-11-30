# A GPS that predicts its own errors

A GPS that never moves still reports a position that wanders by a few metres.
Because the board is stationary, its true position is the long-run average, so
every reading's distance from that average is a measured error, with no manual
labelling. This project logs that error with a **LilyGO T-Beam Supreme**
(ESP32-S3, L76K GPS), then uses machine learning,
FFT and ARIMA to explain and predict it. A small neural network, compacted to
8-bit integers, runs live on the board itself.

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
  tinynet.py          runs the compacted network from model.json
tools/              Python for the laptop
  logger.py           saves the board's output to data/*.csv
  quick_check.py      checks the data and makes the first figure
  train.py            80/20 split, ML, FFT, ARIMA; exports model.json
  synthetic_check.py  planted-error sanity check (synthetic data, clearly labelled)
data/               gps_recording.csv: the 71-hour recording (location hidden)
results/            created by train.py: model.json, results.png, summary.md
```

```
 T-Beam on a phone charger (MicroPython)          Laptop (Python)
 GPS -->             main.py --> /data on the board ==copy==> data/*.csv
                        |  (or live over USB with logger.py)        |
                     OLED status                                train.py
        +------------- model.json  <--------------------------------+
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
free 5.4d           <- days of room left on the board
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
| `results.png` | six performance figures for the report |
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
5. **ARIMA**: forecasts the east/north error 1, 5, 15 and 30 minutes ahead and
   compares with "same as last minute", "no correction", and "same time
   yesterday (sidereal)".

Sections that need more data say so and are skipped.

## 5. Run the network on the board

1. Open Thonny, click **Stop**, and upload `results/model.json` to the board (same
   way as before, to `/`).
2. Reset the board. It now prints something like
   `# Model: model.json loaded - 13 inputs, 369 parameters (weights as int8)`
   and every CSV row gets a `pred_err_m` value: the network's live estimate of
   how many metres off the GPS is. Inputs are limited to +-3 standard deviations of
   the training data, so unfamiliar conditions (a fresh fix with few satellites,
   much stronger signals outdoors) can't push the estimate to extremes. It appears
   only while the GPS has a fix.
3. Close Thonny and start `logger.py` again. Its status line shows the live
   prediction, and the CSV lets you compare predictions with the real error.

## Results (71-hour recording, 26-29 November 2026)

The board sat untouched at an indoor window for 71.1 h (25,607 rows, 99.9% with a fix).
Full numbers: `results/summary.md` and `results/metrics.json`; figure: `results/results.png`.

- **Wander:** half the fixes within 2.0 m of the true position (CEP50), 95% within 5.3 m.
- **Network (on the board):** test R² = 0.01, MAE 1.16 m, no better than HDOP alone
  (R² = 0.02). At one spot the receiver used 12 satellites almost all the time and HDOP
  stayed near 1.0, so these totals carry almost no information about the error.
  Seven network sizes (`results/size_sweep.md`) all land near R² = 0.
- **Daily repeat:** the error matches the next day's best at a shift of -4.07 min
  (correlation 0.23 vs 0.11 at exactly 24 h): the GPS satellites' daily repeat.
- **ARIMA(3,0,0):** forecasts the error 1 min ahead 32% better than no correction and
  9% better than the last minute's error, and beats every baseline up to 15 min.
- **Synthetic sanity check** (`tools/synthetic_check.py`, `results/synthetic/`): with the
  real inputs and a *planted, made-up* error that depends on them, the same int8 network
  reaches R² = 0.69 of a possible 0.70. The method works; the real inputs lack the signal.

**About the data file:** `data/gps_recording.csv` is the recording with every position
shifted by one constant, so the average sits at 35.000 N, 33.000 E. This hides where the
board was without changing any error (all errors are offsets from the average). Train on it
with `python tools/train.py data/gps_recording.csv`.

## How it was tested

There was no board available while writing this, so the code was tested in a
simulator: the MicroPython files ran unmodified under normal Python against a
model of the T-Beam Supreme. It had a fake GPS stream (including corrupted
sentences, outages and other baud rates) that only talks once the power chip
has switched its rail on, plus a fake AXP2101 power chip. It also covered
swapped GPS pins and a missing power chip. On-board saving was tested across a
restart: the board went on adding to the same file with no second header, and
`quick_check.py` read the copied files. The real board then recorded for 71 h.

- The network on the simulated board gave the same predictions as the laptop to
  within 0.024 m on 1,721 rows.
- `train.py` was run on 5 days of synthetic data with a built-in sidereal
  pattern, and found it (shift of -4.2 min vs the true -3.9 min).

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
session, pred_err_m`. The weather and motion columns stay empty (those sensors are
switched off). The published `data/gps_recording.csv` keeps only the GPS columns.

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
| `acc_g`, `acc_std_mg`, `gyro_max_dps`, `tilt_deg`, `moved` | motion-sensor columns, kept for compatibility; empty (the sensor is switched off) |
| `session` | resting-position number; always 0 here |
| `nmea_ok`, `nmea_bad` | GPS sentences received correctly / corrupted this second |
| `pred_err_m` | the on-board network's estimate of the current error (empty without model.json) |
