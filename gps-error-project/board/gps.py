# gps.py - NMEA parser for the stationary GPS logger (MicroPython)
#
# Latitude/longitude are kept as exact integers (degrees x 10,000,000).
# MicroPython on the ESP32 uses 32-bit floats, which would round a latitude
# to about 0.4 m - too coarse when the errors we measure are a few metres.

import math

SIDEREAL_DAY_E4 = 861640905   # one sidereal day = 86164.0905 s (x 10,000)
TWO_PI = 2 * math.pi


def checksum_ok(line):
    """line: str like '$GPGGA,...*4F' (no CR/LF)."""
    star = line.rfind("*")
    if star < 1 or len(line) - star != 3 or line[0] != "$":
        return False
    c = 0
    for ch in line[1:star]:
        c ^= ord(ch)
    try:
        return int(line[star + 1:], 16) == c
    except ValueError:
        return False


def latlon_e7(v, hemi):
    """'3510.12345', 'N' -> degrees x 1e7 as an int, using integer maths only."""
    if not v or not hemi:
        return None
    dot = v.find(".")
    whole = v if dot < 0 else v[:dot]
    frac = "" if dot < 0 else v[dot + 1:]
    if len(whole) < 3:
        return None
    try:
        deg = int(whole[:-2])
        min_e6 = int(whole[-2:]) * 1000000 + int((frac + "000000")[:6])
    except ValueError:
        return None
    val = deg * 10000000 + (min_e6 + 3) // 6        # minutes / 60 -> degrees
    return -val if hemi in ("S", "W") else val


def fmt_e7(v):
    if v is None:
        return ""
    sign = "-" if v < 0 else ""
    v = abs(v)
    return "%s%d.%07d" % (sign, v // 10000000, v % 10000000)


def _f(s):
    try:
        return float(s) if s else None
    except ValueError:
        return None


def _i(s):
    try:
        return int(s) if s else None
    except ValueError:
        return None


# ---- time features (tools/train.py computes exactly the same) ----

def days_from_civil(y, m, d):
    """Days since 1970-01-01 (proleptic Gregorian)."""
    if m <= 2:
        y -= 1
    era = y // 400
    yoe = y - era * 400
    mp = m - 3 if m > 2 else m + 9
    doy = (153 * mp + 2) // 5 + d - 1
    doe = yoe * 365 + yoe // 4 - yoe // 100 + doy
    return era * 146097 + doe - 719468


def unix_seconds(date, utc):
    """'ddmmyy', 'hhmmss.ss' -> whole seconds since 1970 (UTC), or None."""
    if len(date) != 6 or len(utc) < 6:
        return None
    try:
        d, m, y = int(date[0:2]), int(date[2:4]), 2000 + int(date[4:6])
        hh, mi, ss = int(utc[0:2]), int(utc[2:4]), int(utc[4:6])
    except ValueError:
        return None
    return days_from_civil(y, m, d) * 86400 + hh * 3600 + mi * 60 + ss


def time_features(unix):
    """Time of day, and position in the sidereal day (satellite geometry repeats every sidereal day)."""
    a = TWO_PI * (unix % 86400) / 86400
    b = TWO_PI * ((unix * 10000) % SIDEREAL_DAY_E4) / SIDEREAL_DAY_E4
    return {"hour_sin": math.sin(a), "hour_cos": math.cos(a),
            "sid_sin": math.sin(b), "sid_cos": math.cos(b)}


class Parser:
    """Collects everything the GPS says about one position (one 'epoch')."""

    def __init__(self):
        self.on_new_second = None      # called when a new second starts mid-burst
        self.last_date = ""
        self.views = {}                # (talker, signal) -> [in_view, [snr...], updated_ms]
        self.reset()

    def reset(self):
        self.utc = ""
        self.date = ""
        self.fix_q = self.fix_type = self.sats_used = None
        self.lat = self.lon = None     # degrees x 1e7
        self.alt = self.geoid = self.speed_kmh = None
        self.hdop = self.pdop = self.vdop = None
        self.ok = 0
        self.bad = 0
        self.pending = False

    def best_date(self):
        return self.date or self.last_date

    def utc_iso(self):
        d, t = self.best_date(), self.utc
        if len(d) != 6 or len(t) < 6:
            return ""
        return "20%s-%s-%sT%s:%s:%sZ" % (d[4:6], d[2:4], d[0:2], t[0:2], t[2:4], t[4:13])

    def _time(self, t):
        if not t:
            return
        if self.utc and self.utc != t and self.pending and self.on_new_second:
            self.on_new_second()       # finishes the previous second, which calls reset()
        self.utc = t

    def parse(self, line, now_ms):
        """line: checksum-verified sentence like '$GPGGA,...*4F'."""
        f = line[1:line.rfind("*")].split(",")
        n = len(f)
        if len(f[0]) == 5:
            kind = f[0][2:]
            if kind == "GGA" and n >= 12:
                self._time(f[1])
                self.lat = latlon_e7(f[2], f[3])
                self.lon = latlon_e7(f[4], f[5])
                self.fix_q = _i(f[6])
                self.sats_used = _i(f[7])
                self.hdop = _f(f[8])
                self.alt = _f(f[9])
                self.geoid = _f(f[11])
            elif kind == "RMC" and n >= 10:
                self._time(f[1])
                kn = _f(f[7])
                if kn is not None:
                    self.speed_kmh = kn * 1.852
                if len(f[9]) == 6:
                    self.date = f[9]
                    self.last_date = f[9]
                if self.lat is None:
                    self.lat = latlon_e7(f[3], f[4])
                    self.lon = latlon_e7(f[5], f[6])
            elif kind == "GSA" and n >= 18:
                ft = _i(f[2])
                if ft is not None and (self.fix_type is None or ft > self.fix_type):
                    self.fix_type = ft
                if self.pdop is None:
                    self.pdop = _f(f[15])
                if self.hdop is None:
                    self.hdop = _f(f[16])
                if self.vdop is None:
                    self.vdop = _f(f[17])
            elif kind == "GSV" and n >= 4:
                self._gsv(f, n, now_ms)
        self.ok += 1
        self.pending = True

    def _gsv(self, f, n, now_ms):
        # A satellite list arrives as a group of messages (1 of 3, 2 of 3, 3 of 3).
        # It is built separately and only replaces the old list once the whole
        # group arrived in order, so a corrupted message can't double-count satellites.
        sig = f[n - 1][:1] if (n - 4) % 4 == 1 and f[n - 1] else "0"   # NMEA 4.1 signal id
        key = f[0][:2] + sig
        v = self.views.get(key)        # [in_view, snr list, updated_ms, building, next msg no.]
        if v is None:
            if len(self.views) >= 8:
                return
            v = [0, [], -100000, [], 0]
            self.views[key] = v
        total, num = _i(f[1]), _i(f[2])
        if num == 1:
            v[3] = []
            v[4] = 1
        if num is None or num != v[4]:
            v[4] = 0                   # out of order: ignore the rest of this group
            return
        for i in range((n - 4) // 4):
            g = 4 + i * 4
            if f[g] and len(v[3]) < 24:
                v[3].append(_i(f[g + 3]) or 0)
        v[4] = num + 1
        if num == total:               # group complete
            v[0] = _i(f[3]) or 0
            v[1] = v[3]
            v[2] = now_ms

    def sat_stats(self, now_ms):
        """(in_view, tracked, snr_mean, snr_max, n_strong), None where unknown."""
        any_view = False
        in_view = tracked = total = snr_max = strong = 0
        for v in self.views.values():
            if now_ms - v[2] > 10000:
                continue               # stale list
            any_view = True
            in_view += v[0]
            for s in v[1]:
                if s > 0:
                    tracked += 1
                    total += s
                    if s > snr_max:
                        snr_max = s
                    if s >= 35:
                        strong += 1
        if not any_view:
            return None, None, None, None, None
        return in_view, tracked, (total / tracked if tracked else None), snr_max, strong
