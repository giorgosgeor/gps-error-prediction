# storage.py - saves rows on the board's own flash, so no laptop is needed
#
# One file per UTC day: data/gps_YYYYMMDD.csv. Rows are kept in memory and
# written once a minute (fewer flash writes). If the power is cut, at most the
# last minute is lost. Saving stops before the storage is completely full.
#
# data/state.json remembers the "session" (resting position) across restarts.

import json
import os

DIR = "data"
COLUMNS = ("gps_utc,fix_q,lat,lon,alt_m,speed_kmh,sats_used,sats_view,sats_tracked,snr_mean,"
           "n_strong,hdop,pdop,vdop,temp_c,press_pa,hum_pct,acc_std_mg,moved,session,pred_err_m")
STATE = DIR + "/state.json"


def _exists(path):
    try:
        os.stat(path)
        return True
    except OSError:
        return False


def free_kb():
    try:
        st = os.statvfs("/")
        return st[0] * st[3] // 1024
    except (OSError, AttributeError):
        return -1


class Store:
    def __init__(self, log, every_s, min_free_kb):
        self.log = log
        self.every_s = every_s
        self.min_free_kb = min_free_kb
        self.buf = []                  # [(filename, line), ...]
        self.saved = 0                 # rows written since start-up
        self.bytes_per_row = 115       # updated from real data
        self.full = False
        self.error = None
        self.files = []
        if not _exists(DIR):
            try:
                os.mkdir(DIR)
            except OSError as e:
                self.error = str(e)
        kb = free_kb()
        try:
            self.files = sorted(f for f in os.listdir(DIR) if f.startswith("gps_"))
        except OSError:
            pass
        log("# Storage: saving one row every %d s to /%s on the board. %s KB free = room for about %.1f days."
            % (every_s, DIR, kb, self.days_left(kb)))
        if self.files:
            log("# Storage: already on the board: %s" % ", ".join(self.files))

    def days_left(self, kb=None):
        kb = free_kb() if kb is None else kb
        per_day = self.bytes_per_row * 86400 / self.every_s / 1024
        return max(0.0, (kb - self.min_free_kb) / per_day)

    def add(self, date, line):
        """date: 'ddmmyy' from the GPS ('' if unknown). line: the CSV row without newline."""
        if self.full:
            return
        name = ("gps_20%s%s%s.csv" % (date[4:6], date[2:4], date[0:2])) if len(date) == 6 else "gps_nodate.csv"
        self.buf.append((name, line))

    def flush(self):
        if not self.buf or self.full:
            return
        kb = free_kb()
        if 0 <= kb < self.min_free_kb:
            self.full = True
            self.buf = []
            self.log("# Storage: FULL (%d KB left). Saving stopped - copy the files to the laptop and delete them." % kb)
            return
        groups = {}
        for name, line in self.buf:
            groups.setdefault(name, []).append(line)
        try:
            for name, lines in groups.items():
                path = DIR + "/" + name
                new = not _exists(path)
                with open(path, "a") as f:
                    if new:
                        f.write(COLUMNS + "\n")
                    n = 0
                    for line in lines:
                        n += f.write(line + "\n")
                if new:
                    self.files.append(name)
                    self.log("# Storage: started a new file %s/%s" % (DIR, name))
                self.saved += len(lines)
                self.bytes_per_row = 0.9 * self.bytes_per_row + 0.1 * (n / len(lines))
            self.error = None
        except OSError as e:
            self.error = str(e)
            self.log("# Storage: could not write (%s)" % e)
        self.buf = []


def load_state():
    try:
        with open(STATE) as f:
            return json.load(f)
    except (OSError, ValueError):
        return {}


def save_state(state):
    try:
        with open(STATE, "w") as f:
            json.dump(state, f)
    except OSError:
        pass
