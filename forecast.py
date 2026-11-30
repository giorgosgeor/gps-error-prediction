# forecast.py - the "history" estimate: uses the board's own recent average position
#
# A board that stands still can compare where the GPS puts it now with where it has
# been on average over the last WINDOW minutes. The second network (model_hist.json,
# made by tools/train.py) turns that, plus the GPS's live numbers, into an estimate of
# the current error. It needs WINDOW minutes of standing still before it can start.
#
# Everything works on 1-minute averages of the rows the board saves (one every 10 s),
# exactly like tools/train.py, so the board sees the same numbers the network was
# trained on. Positions stay in degrees x 1e7 (integers) until they are turned into
# metres relative to the first fix, which keeps 32-bit floats precise.
#
# Moving the board makes its average meaningless, so the count can start again by itself,
# but only after a substantial move that the GPS confirms: a minute's position at least
# move_m metres from the average for move_min minutes in a row. In the 71-hour recording
# no minute ever came within 3 m of 15 m by wander alone, so bumps, a nudge or a few metres
# never restart it. The motion sensor plays no part in this.

import math

EARTH_R = 6371008.8
K = math.pi / 180 * EARTH_R / 1e7       # metres per (degree x 1e7)
STATS = ("hdop", "snr_mean", "n_strong", "sats_view", "hour_sin", "hour_cos", "sid_sin", "sid_cos")
LAGS = 3


class History:
    def __init__(self, window_min=120, min_share=0.8, move_m=None, move_min=2, move_from=10):
        self.window = window_min
        self.need = int(window_min * min_share)     # minutes with data needed in the window
        self.move_m = move_m                        # restart after a move this big (m); None = never
        self.move_min = move_min                    # ...seen in this many finished minutes in a row
        self.move_from = move_from                  # minutes of data needed before moves are checked
        self.moved = None                           # (minute, metres) of the last restart, for the log
        self._restart()

    def _restart(self):
        self.anchor = None                          # (lat_e7, lon_e7, cos(lat)) of the first fix
        self.minutes = {}                           # minute number -> (east_m, north_m)
        self.stats = None                           # (minute, stats) of the last finished minute
        self.cur_min = None
        self.acc = None                             # running sums for the minute being collected
        self.last = None                            # (minute, features) of the last finished minute
        self.far = 0                                # finished minutes in a row beyond move_m

    def add(self, unix, lat_e7, lon_e7, stats):
        """One saved row (every 10 s, with a fix). stats: dict with the STATS names.
        Returns the features of a minute that has just finished, or None."""
        if unix is None or lat_e7 is None or lon_e7 is None:
            return None
        minute = unix // 60
        done = None
        if self.cur_min is not None and minute != self.cur_min:
            done = self._finish()                   # may start the count again after a big move
        if self.anchor is None:
            self.anchor = (lat_e7, lon_e7, math.cos(math.radians(lat_e7 / 1e7)))
        a_lat, a_lon, c = self.anchor
        east = (lon_e7 - a_lon) * K * c
        north = (lat_e7 - a_lat) * K
        if self.acc is None or minute != self.cur_min:
            self.cur_min = minute
            self.acc = {"n": 0, "e": 0.0, "nn": 0.0}
            for s in STATS:
                self.acc[s] = 0.0
                self.acc[s + "#"] = 0
        a = self.acc
        a["n"] += 1
        a["e"] += east
        a["nn"] += north
        for s in STATS:
            v = stats.get(s)
            if v is not None:
                a[s] += v
                a[s + "#"] += 1
        return done

    def _finish(self):
        a, m = self.acc, self.cur_min
        st = {}
        for s in STATS:
            st[s] = a[s] / a[s + "#"] if a[s + "#"] else None
        self.minutes[m] = (a["e"] / a["n"], a["nn"] / a["n"])
        if self.move_m is not None:
            d = self.distance(m, self.move_from)
            self.far = self.far + 1 if (d is not None and d > self.move_m) else 0
            if self.far >= self.move_min:            # a substantial move: this average is useless now
                self.moved = (m, d)
                self._restart()
                return None
        self.stats = (m, st)
        for old in [k for k in self.minutes if k < m - self.window - LAGS]:
            del self.minutes[old]
        f = self.features(m)
        self.last = (m, f)
        return f

    def distance(self, m, need):
        """Metres between minute m and the average of the minutes before it in the window,
        or None with fewer than `need` of them."""
        se = sn = 0.0
        n = 0
        for k in range(m - self.window, m):
            v = self.minutes.get(k)
            if v is not None:
                se += v[0]
                sn += v[1]
                n += 1
        if n < need:
            return None
        e, nn = self.minutes[m]
        return math.sqrt((e - se / n) ** 2 + (nn - sn / n) ** 2)

    def count(self, m=None):
        """Minutes with data in the window before minute m (for the screen)."""
        if m is None:
            m = self.cur_min if self.cur_min is not None else 0
        return sum(1 for k in self.minutes if m - self.window <= k < m)

    def features(self, m):
        """Features of finished minute m, or None while the window is not full enough."""
        if m not in self.minutes:
            return None
        se = sn = 0.0
        n = 0
        for k in range(m - self.window, m):
            v = self.minutes.get(k)
            if v is not None:
                se += v[0]
                sn += v[1]
                n += 1
        if n < self.need:
            return None
        re, rn = se / n, sn / n
        e, nn = self.minutes[m]
        if self.stats is None or self.stats[0] != m:
            return None
        st = self.stats[1]
        f = {"cur_e": e - re, "cur_n": nn - rn}
        f["cur_d"] = math.sqrt(f["cur_e"] ** 2 + f["cur_n"] ** 2)
        for k in range(1, LAGS + 1):
            v = self.minutes.get(m - k)
            if v is None:
                return None
            de, dn = v[0] - re, v[1] - rn
            f["e%d" % k], f["n%d" % k], f["d%d" % k] = de, dn, math.sqrt(de * de + dn * dn)
        for s in STATS:
            if st[s] is None:
                return None
            f[s] = st[s]
        return f
