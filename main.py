# main.py - stationary GPS logger with an on-board neural network
# MicroPython on the LilyGO T-Beam Supreme (ESP32-S3): L76K GPS, BME280,
# QMI8658 motion sensor, AXP2101 power chip. Pins are in config.py.
#
# Put the board where the GPS can see the sky and don't move it. It runs on its
# own from any USB power (a phone charger is fine):
#   - every 10 s it saves a row to data/gps_YYYYMMDD.csv on the board (storage.py)
#   - the OLED shows its status (screen.py); press BOOT to wake the screen
#   - once per second it also prints a full row over USB, for tools/logger.py
# When a trained model.json is on the board, every row also carries the
# network's prediction of how far off the GPS is right now (pred_err_m).
#
# Lines it prints:
#   # ...   status messages
#   H,...   column names (repeated every 60 rows)
#   D,...   one data row per GPS position
#   $...    raw GPS sentences (logger.py saves them to a .nmea backup file)

import time
import machine
from machine import I2C, Pin, UART

import config as C
import gps
import pmu
import sensors
import storage

BAUDS = (9600, 38400, 115200, 57600, 4800, 19200)
HEADER = ("H,ms,gps_utc,fix_q,fix_type,lat,lon,alt_m,geoid_m,speed_kmh,"
          "sats_used,sats_view,sats_tracked,snr_mean,snr_max,n_strong,hdop,pdop,vdop,"
          "temp_c,press_pa,hum_pct,acc_g,acc_std_mg,gyro_max_dps,tilt_deg,moved,session,"
          "nmea_ok,nmea_bad,pred_err_m")
FMT = {1: "%.1f", 2: "%.2f", 3: "%.3f", 4: "%.4f"}


_boot_lines = None                     # collects the start-up messages for data/startup.txt


def out(s):
    print(s)
    if _boot_lines is not None and s.startswith("#"):
        _boot_lines.append(s)


def f_(v, dec):
    return "" if v is None else FMT[dec] % v


def i_(v):
    return "" if v is None else "%d" % v


def reset_cause_name():
    """Why the board last started (so unattended restarts can be spotted later)."""
    try:
        c = machine.reset_cause()
    except Exception:
        return "unknown"
    for name, label in (("PWRON_RESET", "power-on (plugged in, the RST button, or a power dip)"),
                        ("HARD_RESET", "a hardware reset"),
                        ("WDT_RESET", "a watchdog (the board froze)"),
                        ("DEEPSLEEP_RESET", "deep sleep"),
                        ("SOFT_RESET", "a software restart or a firmware crash")):
        if getattr(machine, name, None) == c:
            return label
    return "reset code %s" % c


class Logger:
    def __init__(self):
        self._t = time.ticks_ms()
        self._up = 0
        self.p = gps.Parser()
        self.p.on_new_second = self.emit
        self.buf = b""
        self.baud_idx = 0
        self.swapped = False           # GPS RX/TX pins swapped (tried if nothing arrives)
        self.talking = False
        self.rows = 0
        self.rows_since_header = 0
        self.last_fix_q = None
        self.ever_fix = False
        self.warned_no_fix = False
        # movement state
        self.ref_g = None
        self.prev_g = None
        self.in_motion = False
        self.still_secs = 0
        self.session = 0
        self.saved_ref = None          # resting orientation remembered from before a restart
        self.store = None
        self.screen = None
        self.screen_until = 0
        self.last_screen = -10000
        self.rows_since_save = 0
        self.last_flush = 0
        self.snap = {}                 # latest values for the screen
        self.p_last_utc = ""

    def now(self):
        """Milliseconds since start (does not wrap like ticks_ms)."""
        t = time.ticks_ms()
        self._up += time.ticks_diff(t, self._t)
        self._t = t
        return self._up

    # ---------------------------------------------------------------- start
    def start(self):
        global _boot_lines
        _boot_lines = []
        out("")
        out("# ===== Stationary GPS logger v2.6 (MicroPython, T-Beam Supreme) =====")
        self.cause = reset_cause_name()
        self.boot_logged = False
        out("# Started after: %s" % self.cause)
        self.gps_was_off = False
        if C.PMU_ENABLE:
            try:
                pmu_i2c = I2C(C.PMU_I2C_ID, scl=Pin(C.PMU_SCL_PIN), sda=Pin(C.PMU_SDA_PIN), freq=100000)
                self.gps_was_off = pmu.power_on(pmu_i2c, out, (
                    C.IMU_SCK_PIN, C.IMU_MOSI_PIN, C.IMU_MISO_PIN, C.IMU_CS_PIN, C.SD_CS_PIN,
                    C.I2C_SDA_PIN, C.I2C_SCL_PIN))
            except Exception as e:
                out("# Power chip: skipped (%s)" % e)
        if C.GPS_WAKEUP_PIN is not None:
            Pin(C.GPS_WAKEUP_PIN, Pin.OUT, value=1)     # keep the L76K awake
        time.sleep_ms(200)                              # let freshly powered sensors start

        self.i2c = I2C(C.I2C_ID, scl=Pin(C.I2C_SCL_PIN), sda=Pin(C.I2C_SDA_PIN), freq=C.I2C_FREQ)
        found = self.i2c.scan()
        out("# I2C devices found:" + ("".join(" 0x%02X" % a for a in found) if found
                                      else " none  <- check SDA/SCL pins and sensor power"))
        names = {0x1C: "magnetometer (QMC6310)", 0x3C: "OLED screen", 0x51: "real-time clock",
                 0x76: "BME280", 0x77: "BME280"}
        known = [("0x%02X %s" % (a, names[a])) for a in found if a in names]
        if known:
            out("#   " + ", ".join(known))
        self.bme = sensors.BME(self.i2c, out, getattr(C, "BME_ENABLE", True))
        spi_cfg = None
        if C.IMU_CS_PIN is not None:
            spi_cfg = {"id": C.IMU_SPI_ID, "sck": C.IMU_SCK_PIN, "mosi": C.IMU_MOSI_PIN,
                       "miso": C.IMU_MISO_PIN, "cs": C.IMU_CS_PIN, "sd_cs": C.SD_CS_PIN}
        self.imu = sensors.IMU(self.i2c, out, spi_cfg, getattr(C, "IMU_ENABLE", True))

        self.net = None
        try:
            from tinynet import TinyNet
            self.net = TinyNet(C.MODEL_FILE)
            out("# Model: %s loaded - %d inputs, %d parameters (weights as int8). Predicting GPS error live."
                % (C.MODEL_FILE, len(self.net.features), self.net.n_weights))
        except OSError:
            out("# Model: no %s on the board yet - logging only. After training, copy results/model.json here."
                % C.MODEL_FILE)
        except Exception as e:
            out("# Model: could not load %s (%s) - logging only" % (C.MODEL_FILE, e))
        self.hnet = None
        self.hist = None
        self.hpred = None
        self.hpred_min = None
        try:
            from tinynet import TinyNet
            import forecast
            self.hnet = TinyNet(getattr(C, "HIST_MODEL_FILE", "model_hist.json"))
            self.hist = forecast.History(self.hnet.window_min or 120,
                                         move_m=getattr(C, "MOVE_RESTART_M", None),
                                         move_min=getattr(C, "MOVE_RESTART_MIN", 2))
            self.hist_moved = None
            out("# History model: loaded - needs %d min of standing still before its first estimate"
                % self.hist.window)
        except OSError:                                 # optional, but say so: easy to forget
            self.hnet = self.hist = None
            out("# History model: no %s on the board - the 2-hour estimate is off (copy it from results/)"
                % getattr(C, "HIST_MODEL_FILE", "model_hist.json"))
        except Exception as e:
            out("# History model: could not load it (%s)" % e)
            self.hnet = self.hist = None

        if C.SAVE_TO_BOARD:
            self.store = storage.Store(out, C.SAVE_EVERY_S, C.MIN_FREE_KB)
            st = storage.load_state()
            self.session = st.get("session", 0)
            self.saved_ref = st.get("ref_g")
        if C.SCREEN and 0x3C in found:
            try:
                from screen import Screen
                self.screen = Screen(self.i2c, 0x3C, C.SCREEN_FLIP)
                self.screen_until = C.SCREEN_ON_MIN * 60000
                self.button = Pin(C.BOOT_BUTTON_PIN, Pin.IN, Pin.PULL_UP)
                self.screen.show(["GPS logger", "starting..."])
            except Exception as e:
                self.screen = None
                out("# Screen: not used (%s)" % e)

        self.gps_open()
        self.last_valid = self.now()
        out("# GPS: listening on pin %d. First fix takes 1-15 min and needs a view of the sky." % C.GPS_RX_PIN)
        if self.gps_was_off:
            out("# GPS: it was just switched on, so give it up to a minute before it starts talking")
        try:                                            # keep the start-up messages on the board
            try:
                storage.os.mkdir(storage.DIR)
            except OSError:
                pass
            with open(storage.DIR + "/startup.txt", "w") as f:
                f.write("\n".join(_boot_lines) + "\n")
            out("# Start-up messages saved in %s/startup.txt" % storage.DIR)
        except OSError:
            pass
        _boot_lines = None
        self.last_byte = self.last_emit = self.last_imu = self.now()
        self.bme.trigger()

    def gps_pins(self):
        if self.swapped:
            return C.GPS_TX_PIN, C.GPS_RX_PIN
        return C.GPS_RX_PIN, C.GPS_TX_PIN

    def gps_open(self):
        rx, tx = self.gps_pins()
        self.uart = UART(C.GPS_UART_ID, baudrate=BAUDS[self.baud_idx], tx=tx, rx=rx, rxbuf=2048)
        self.last_baud_switch = self.now()

    def switch_baud(self):
        self.baud_idx = (self.baud_idx + 1) % len(BAUDS)
        if self.baud_idx == 0:
            self.swapped = not self.swapped
            rx, tx = self.gps_pins()
            out("# GPS: no data at any baud rate. Trying with the pins swapped (RX %d, TX %d). If it stays "
                "silent, the GPS may have no power - send me these # lines." % (rx, tx))
        self.gps_open()
        self.talking = False

    # ----------------------------------------------------------------- loop
    def step(self):
        n = self.uart.any()
        if n:
            data = self.uart.read(n)
            if data:
                self.last_byte = self.now()
                self.buf += data
                self.split_lines()
        now = self.now()

        if self.p.pending and now - self.last_byte > 150:
            self.emit()                                 # end of this second's GPS burst
        elif now - self.last_emit >= 2000:
            self.emit()                                 # GPS silent: still log sensors

        if now - self.last_valid > 3000 and now - self.last_baud_switch > 2500:
            if self.talking:
                out("# GPS went silent, searching again...")
            self.switch_baud()

        if self.imu.ok and now - self.last_imu >= C.IMU_PERIOD_MS:
            self.last_imu += C.IMU_PERIOD_MS
            if now - self.last_imu > 200:
                self.last_imu = now                     # fell behind, catch up
            self.imu.sample()

        if self.store is not None and now - self.last_flush >= 60000:
            self.store.flush()
            self.last_flush = now

        if self.screen is not None:
            if self.button.value() == 0:                # BOOT pressed: wake the screen
                self.screen_until = max(self.screen_until, now + 60000)
                if not self.screen.is_on:
                    self.screen.power(True)
                    self.last_screen = -10000
            if self.screen.is_on and now > self.screen_until:
                self.screen.power(False)
            elif self.screen.is_on and now - self.last_screen >= 2000:
                self.last_screen = now
                try:
                    self.screen.show(self.screen_lines(now))
                except OSError:
                    pass                                # brief I2C glitch: try again next time
                except Exception as e:                  # a screen bug must never stop the logging
                    out("# Screen: error (%r) - screen switched off, logging continues" % e)
                    self.screen = None

    def split_lines(self):
        buf = self.buf
        while True:
            i = buf.find(b"\n")
            if i < 0:
                break
            line = buf[:i]
            buf = buf[i + 1:]
            j = line.rfind(b"$")
            if j < 0:
                continue
            line = line[j:].rstrip(b"\r")
            if 6 < len(line) < 128:
                self.handle(line)
        if len(buf) > 300:                              # junk without line ends (wrong baud)
            buf = buf[-100:]
        self.buf = buf

    def handle(self, raw):
        try:
            line = raw.decode()
        except Exception:
            self.p.bad += 1
            return
        if not gps.checksum_ok(line):
            self.p.bad += 1
            return
        if not self.talking:
            self.talking = True
            out("# GPS: receiving data at %d baud on pin %d" % (BAUDS[self.baud_idx], self.gps_pins()[0]))
        self.last_valid = self.now()
        if C.ECHO_RAW_NMEA:
            out(line)
        self.p.parse(line, self.last_valid)

    # ------------------------------------------------------------ movement
    def movement(self):
        st = self.imu.stats()
        if st is None:
            return None, None, None, None, None
        acc_g, acc_std, gyro_max, g = st
        if self.ref_g is None:
            self.ref_g = g
            self.prev_g = g
            if self.saved_ref is not None:              # restarted: same resting position as before?
                if sensors.angle_deg(g, self.saved_ref) > C.NEW_SESSION_DEG:
                    self.session += 1
                    out("# Board is in a different position than before the restart -> session %d"
                        % self.session)
                else:
                    out("# Board is in the same position as before the restart (session %d)" % self.session)
            self.save_state()
        bump = acc_std > C.BUMP_ACC_STD_MG or gyro_max > C.BUMP_GYRO_DPS
        turning = sensors.angle_deg(g, self.prev_g) > C.TILT_STEP_DEG
        if bump or turning:
            if not self.in_motion:
                out("# Board is being moved or bumped (rows marked moved=1)")
            self.in_motion = True
            self.still_secs = 0
        elif self.in_motion:
            self.still_secs += 1
            if self.still_secs >= C.SETTLE_SECONDS:
                self.in_motion = False
                if sensors.angle_deg(g, self.ref_g) > C.NEW_SESSION_DEG:
                    self.session += 1
                    self.ref_g = g
                    out("# Board settled in a NEW position -> session %d" % self.session)
                    self.save_state()
                else:
                    out("# Board is still again, same position as before")
        tilt = sensors.angle_deg(g, self.ref_g)
        self.prev_g = g
        return acc_g, acc_std, gyro_max, tilt, 1 if self.in_motion else 0

    def save_state(self):
        if self.store is not None:
            storage.save_state({"session": self.session,
                                "ref_g": [round(v, 4) for v in self.ref_g] if self.ref_g else None})

    def history_step(self, p, in_view, snr_mean, strong):
        """Feeds the history model with the same rows tools/train.py used (one every 10 s,
        with a fix). At each new minute it estimates the error of the minute just finished."""
        if self.hist is None or p.fix_q is None or p.fix_q < 1 or p.lat is None:
            return
        sec = p.utc[4:6]
        if not sec.isdigit() or int(sec) % 10 != 0:
            return
        unix = gps.unix_seconds(p.best_date(), p.utc)
        if unix is None:
            return
        st = {"hdop": p.hdop, "snr_mean": snr_mean, "n_strong": strong, "sats_view": in_view}
        st.update(gps.time_features(unix))
        try:
            f = self.hist.add(unix, p.lat, p.lon, st)
            if f is not None:
                self.hpred = self.hnet.predict(f)
                self.hpred_min = self.hist.last[0]
            if self.hist.moved is not None and self.hist.moved != self.hist_moved:
                self.hist_moved = self.hist.moved               # a substantial move: start over
                self.hpred = None
                out("# History model: the board moved about %.0f m -> the %d-minute count starts again"
                    % (self.hist.moved[1], self.hist.window))
        except Exception:
            self.hpred = None

    def history_line(self):
        h = self.hist
        if h is None:
            return None
        w = h.window
        label = ("%dh" % (w // 60)) if w % 60 == 0 else ("%dm" % w)
        if self.hpred is not None and h.cur_min is not None and h.cur_min - self.hpred_min <= 2:
            return "%s avg ~%.1fm" % (label, self.hpred)
        return "%s avg %d/%d min" % (label, h.count(), h.need)

    # -------------------------------------------------------------- screen
    def screen_lines(self, now):
        s = self.snap
        fq, used = s.get("fix_q"), s.get("used")
        if not self.talking:
            l1 = "GPS silent"
        elif fq is not None and fq >= 1:
            l1 = "GPS FIX %s sats" % (used if used is not None else "?")
        else:
            l1 = "NO FIX %s sats" % (s.get("view") if s.get("view") is not None else 0)
        hd = s.get("hdop")
        l2 = "HDOP %.2f" % hd if hd is not None and hd < 50 else "HDOP -"
        if s.get("pred") is not None:
            l2 += " ~%.1fm" % s["pred"]
        t, pr = s.get("temp"), s.get("press")
        if getattr(C, "BME_ENABLE", True):
            l3 = ("%.1fC %.0fhPa" % (t, pr / 100)) if t is not None and pr is not None else "BME -"
        else:
            l3 = "%s in view" % (s.get("view") if s.get("view") is not None else "-")
        if getattr(C, "IMU_ENABLE", True):
            l4 = "IMU " + ("MOVED" if s.get("moved") == 1 else ("ok" if self.imu.ok else "-"))
            l4 += "  ses %d" % self.session
        else:
            snr = s.get("snr")
            l4 = ("SNR %.0f dB-Hz" % snr) if snr is not None else "SNR -"
        st = self.store
        if st is None:
            l5, l6 = "not saving", ""
        elif st.full:
            l5, l6 = "STORAGE FULL", "copy + delete"
        elif st.error:
            l5, l6 = "SAVE ERROR", st.error[:16]
        else:
            l5 = "saved %d" % (st.saved + len(st.buf))
            l6 = "free %.1fd" % st.days_left()
        hl = self.history_line()
        if hl is not None:
            l6 = hl
        up = now // 60000
        l7 = "up %dh%02dm" % (up // 60, up % 60)
        utc = self.p_last_utc
        l8 = ("%s:%s:%s UTC" % (utc[0:2], utc[2:4], utc[4:6])) if len(utc) >= 6 else ""
        return [l1, l2, l3, l4, l5, l6, l7, l8]

    # ----------------------------------------------------------------- row
    def emit(self):
        now = self.now()
        p = self.p
        temp, press, hum = self.bme.read()
        acc_g, acc_std, gyro_max, tilt, moved = self.movement()
        in_view, tracked, snr_mean, snr_max, strong = p.sat_stats(now)

        pred = None
        if self.net is not None and p.fix_q is not None and p.fix_q >= 1:
            feats = {"sats_used": p.sats_used, "sats_view": in_view, "sats_tracked": tracked,
                     "snr_mean": snr_mean, "snr_max": snr_max, "n_strong": strong,
                     "hdop": p.hdop, "pdop": p.pdop, "vdop": p.vdop, "speed_kmh": p.speed_kmh,
                     "temp_c": temp, "press_pa": press, "hum_pct": hum}
            unix = gps.unix_seconds(p.best_date(), p.utc)
            if unix is not None:
                feats.update(gps.time_features(unix))
            try:
                pred = self.net.predict(feats)
            except Exception:
                pred = None
        self.history_step(p, in_view, snr_mean, strong)

        if p.fix_q is not None and p.fix_q >= 1 and (self.last_fix_q is None or self.last_fix_q < 1):
            out("# GPS fix acquired with %s satellites - logging positions now" % i_(p.sats_used))
            self.ever_fix = True
        if p.fix_q == 0 and self.last_fix_q is not None and self.last_fix_q >= 1:
            out("# GPS fix lost, waiting for satellites")
        if p.fix_q is not None:
            self.last_fix_q = p.fix_q
        if not self.ever_fix and not self.warned_no_fix and now > 600000 and self.talking:
            out("# Still no fix after 10 min. Move the GPS antenna closer to the window / outside.")
            self.warned_no_fix = True

        if self.rows == 0 or self.rows_since_header >= C.HEADER_EVERY_ROWS:
            out(HEADER)
            self.rows_since_header = 0
            parts = []
            if getattr(C, "BME_ENABLE", True):
                parts.append("BME %s" % ("on" if self.bme.kind else "missing"))
            if getattr(C, "IMU_ENABLE", True):
                parts.append("IMU %s" % (self.imu.name or "missing"))
            out("# Status: %smodel %s | GPS %s | fix %s, %s satellites"
                % ("".join(x + " | " for x in parts),
                   "loaded" if self.net else "none",
                   ("%d baud" % BAUDS[self.baud_idx]) if self.talking else "silent",
                   i_(p.fix_q) or "-", i_(p.sats_used) or "-"))
            if self.store is not None:
                out("# Storage: %d rows saved on the board since start-up, room for about %.1f more days%s"
                    % (self.store.saved, self.store.days_left(), " - FULL" if self.store.full else ""))
            if pred is not None:
                out("# Network: predicted GPS error right now %.1f m" % pred)
            hl = self.history_line()
            if hl is not None:
                out("# History model: " + (("estimated error of the last minute %.1f m" % self.hpred)
                                            if "~" in hl else ("collecting: %d of %d minutes"
                                                               % (self.hist.count(), self.hist.need))))

        if self.store is not None and not self.boot_logged and p.utc_iso():
            self.boot_logged = True                     # one line per start-up, with the GPS time
            try:
                with open(storage.DIR + "/boots.txt", "a") as f:
                    f.write("%s started after %s\n" % (p.utc_iso(), self.cause))
            except OSError:
                pass

        self.snap = {"fix_q": p.fix_q, "used": p.sats_used, "view": in_view, "hdop": p.hdop,
                     "pred": pred, "temp": temp, "press": press, "moved": moved, "snr": snr_mean}
        self.p_last_utc = p.utc

        if self.store is not None:
            sec = p.utc[4:6]
            self.rows_since_save += 1
            due = (int(sec) % C.SAVE_EVERY_S == 0) if sec.isdigit() else (self.rows_since_save >= C.SAVE_EVERY_S)
            if due:
                self.rows_since_save = 0
                self.store.add(p.best_date(), ",".join((
                    p.utc_iso(), i_(p.fix_q), gps.fmt_e7(p.lat), gps.fmt_e7(p.lon), f_(p.alt, 2),
                    f_(p.speed_kmh, 2), i_(p.sats_used), i_(in_view), i_(tracked), f_(snr_mean, 1),
                    i_(strong), f_(p.hdop, 2), f_(p.pdop, 2), f_(p.vdop, 2),
                    f_(temp, 2), f_(press, 1), f_(hum, 2), f_(acc_std, 2), i_(moved), "%d" % self.session,
                    f_(pred, 2))))

        out(",".join((
            "D", "%d" % now, p.utc_iso(), i_(p.fix_q), i_(p.fix_type),
            gps.fmt_e7(p.lat), gps.fmt_e7(p.lon), f_(p.alt, 2), f_(p.geoid, 2), f_(p.speed_kmh, 2),
            i_(p.sats_used), i_(in_view), i_(tracked), f_(snr_mean, 1), i_(snr_max), i_(strong),
            f_(p.hdop, 2), f_(p.pdop, 2), f_(p.vdop, 2),
            f_(temp, 2), f_(press, 1), f_(hum, 2),
            f_(acc_g, 4), f_(acc_std, 2), f_(gyro_max, 3), f_(tilt, 2), i_(moved), "%d" % self.session,
            "%d" % p.ok, "%d" % p.bad, f_(pred, 2))))

        self.rows += 1
        self.rows_since_header += 1
        self.last_emit = now
        p.reset()
        self.imu.reset_stats()
        self.bme.trigger()


def run(stop_after_ms=None):
    log = Logger()
    try:
        log.start()
        while stop_after_ms is None or log.now() < stop_after_ms:
            log.step()
            time.sleep_ms(5)
    except Exception as e:
        # Running unattended: note the error on the board, then restart and carry on.
        # (Thonny's Stop button raises KeyboardInterrupt, which is not caught here.)
        msg = "%s %r" % (log.p.utc_iso() or ("uptime %d s" % (log.now() // 1000)), e)
        out("# ERROR: %s - restarting in 10 s" % msg)
        try:
            if log.store is not None:
                log.store.flush()
            with open("data/errors.txt", "a") as f:
                f.write(msg + "\n")
        except Exception:
            pass
        time.sleep_ms(10000)
        machine.reset()
    if log.store is not None:
        log.store.flush()


if __name__ == "__main__":
    run()
