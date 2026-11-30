# sensors.py - BME280 / BMP280 / BME680, and the QMI8658 or MPU-6050-family IMU (MicroPython)
# No external libraries: the chips are read directly over I2C.

import math
import time


def _u16(b, i):
    return b[i] | (b[i + 1] << 8)


def _s16(b, i):
    v = _u16(b, i)
    return v - 65536 if v > 32767 else v


def _s8(v):
    return v - 256 if v > 127 else v


def _s16be(b, i):
    v = (b[i] << 8) | b[i + 1]
    return v - 65536 if v > 32767 else v


class BME:
    """Finds a BME280, BMP280 or BME680 at 0x76/0x77 and reads it."""
    NONE, BMP280, BME280, BME680 = 0, 1, 2, 3

    def __init__(self, i2c, log, enabled=True):
        self.i2c = i2c
        self.kind = BME.NONE
        self.addr = None
        if not enabled:
            return                                      # switched off in config.py
        for a in (0x76, 0x77):
            try:
                cid = i2c.readfrom_mem(a, 0xD0, 1)[0]
            except OSError:
                continue
            if cid == 0x60:
                self.kind = BME.BME280
            elif cid in (0x56, 0x57, 0x58):
                self.kind = BME.BMP280
            elif cid == 0x61:
                self.kind = BME.BME680
            else:
                log("# Device at 0x%02X has chip id 0x%02X, not a BME/BMP" % (a, cid))
                continue
            self.addr = a
            break
        if self.kind == BME.NONE:
            log("# BME: not found at 0x76 or 0x77. Weather columns will be empty (GPS data is still fine).")
            return
        try:
            self._w(0xE0, 0xB6)                       # soft reset
            time.sleep_ms(20)
            if self.kind == BME.BME680:
                self._setup680()
            else:
                self._setup280()
        except OSError:
            log("# BME: found but could not read its calibration. Weather columns will be empty.")
            self.kind = BME.NONE
            return
        name = {BME.BME280: "BME280 (temperature, pressure, humidity)",
                BME.BMP280: "BMP280 (temperature, pressure - this chip has no humidity)",
                BME.BME680: "BME680 (temperature, pressure, humidity)"}[self.kind]
        log("# BME: %s at 0x%02X" % (name, self.addr))

    def _w(self, reg, val):
        self.i2c.writeto_mem(self.addr, reg, bytes([val]))

    def _r(self, reg, n):
        return self.i2c.readfrom_mem(self.addr, reg, n)

    # ---- BME280 / BMP280 ----
    def _setup280(self):
        for _ in range(50):                            # wait for calibration copy
            if not (self._r(0xF3, 1)[0] & 0x01):
                break
            time.sleep_ms(2)
        c = self._r(0x88, 24)
        self.T = (_u16(c, 0), _s16(c, 2), _s16(c, 4))
        self.P = (_u16(c, 6),) + tuple(_s16(c, i) for i in range(8, 24, 2))
        if self.kind == BME.BME280:
            h1 = self._r(0xA1, 1)[0]
            h = self._r(0xE1, 7)
            self.H = (h1, _s16(h, 0), h[2],
                      _s8(h[3]) * 16 | (h[4] & 0x0F),
                      _s8(h[5]) * 16 | (h[4] >> 4),
                      _s8(h[6]))
            self._w(0xF2, 0x01)                        # humidity x1
        self._w(0xF5, (0x04 << 5) | (0x02 << 2))       # standby 500 ms, IIR filter 4
        self._w(0xF4, (0x02 << 5) | (0x05 << 2) | 0x03)  # temp x2, pressure x16, normal mode

    def _read280(self):
        d = self._r(0xF7, 8 if self.kind == BME.BME280 else 6)
        adc_p = (d[0] << 12) | (d[1] << 4) | (d[2] >> 4)
        adc_t = (d[3] << 12) | (d[4] << 4) | (d[5] >> 4)
        if adc_t == 0x80000:
            return None, None, None
        T1, T2, T3 = self.T
        v1 = (adc_t / 16384.0 - T1 / 1024.0) * T2
        v2 = adc_t / 131072.0 - T1 / 8192.0
        v2 = v2 * v2 * T3
        t_fine = int(v1 + v2)
        temp = (v1 + v2) / 5120.0
        press = None
        if adc_p != 0x80000:
            P1, P2, P3, P4, P5, P6, P7, P8, P9 = self.P
            a = t_fine / 2.0 - 64000.0
            b = a * a * P6 / 32768.0
            b = b + a * P5 * 2.0
            b = b / 4.0 + P4 * 65536.0
            a = (P3 * a * a / 524288.0 + P2 * a) / 524288.0
            a = (1.0 + a / 32768.0) * P1
            if a != 0:
                p = 1048576.0 - adc_p
                p = (p - b / 4096.0) * 6250.0 / a
                a = P9 * p * p / 2147483648.0
                b = p * P8 / 32768.0
                press = p + (a + b + P7) / 16.0
        hum = None
        if self.kind == BME.BME280:
            adc_h = (d[6] << 8) | d[7]
            if adc_h != 0x8000:
                H1, H2, H3, H4, H5, H6 = self.H
                h = t_fine - 76800.0
                h = (adc_h - (H4 * 64.0 + H5 / 16384.0 * h)) * \
                    (H2 / 65536.0 * (1.0 + H6 / 67108864.0 * h * (1.0 + H3 / 67108864.0 * h)))
                h = h * (1.0 - H1 * h / 524288.0)
                hum = min(100.0, max(0.0, h))
        return temp, press, hum

    # ---- BME680 ----
    def _setup680(self):
        a = self._r(0x89, 25)                          # a[i] = register 0x89 + i
        b = self._r(0xE1, 16)                          # b[i] = register 0xE1 + i
        self.T = (_u16(b, 8), _s16(a, 1), _s8(a[3]))
        self.P = (_u16(a, 5), _s16(a, 7), _s8(a[9]), _s16(a, 11), _s16(a, 13),
                  _s8(a[16]), _s8(a[15]), _s16(a, 19), _s16(a, 21), a[23])
        self.H = ((b[2] << 4) | (b[1] & 0x0F), (b[0] << 4) | (b[1] >> 4),
                  _s8(b[3]), _s8(b[4]), _s8(b[5]), b[6], _s8(b[7]))
        self._w(0x71, 0x00)                            # gas heater off (not needed here)
        self._w(0x75, 0x02 << 2)                       # IIR filter 3
        self._w(0x72, 0x01)                            # humidity x1

    def _read680(self):
        d = self._r(0x1D, 10)
        if not (d[0] & 0x80):
            return None, None, None                    # no new data
        adc_p = (d[2] << 12) | (d[3] << 4) | (d[4] >> 4)
        adc_t = (d[5] << 12) | (d[6] << 4) | (d[7] >> 4)
        adc_h = (d[8] << 8) | d[9]
        T1, T2, T3 = self.T
        v1 = (adc_t / 16384.0 - T1 / 1024.0) * T2
        v2 = adc_t / 131072.0 - T1 / 8192.0
        v2 = v2 * v2 * (T3 * 16.0)
        t_fine = v1 + v2
        temp = t_fine / 5120.0
        P1, P2, P3, P4, P5, P6, P7, P8, P9, P10 = self.P
        a = t_fine / 2.0 - 64000.0
        b = a * a * (P6 / 131072.0)
        b = b + a * P5 * 2.0
        b = b / 4.0 + P4 * 65536.0
        a = ((P3 * a * a) / 16384.0 + P2 * a) / 524288.0
        a = (1.0 + a / 32768.0) * P1
        press = None
        if a != 0:
            p = 1048576.0 - adc_p
            p = ((p - b / 4096.0) * 6250.0) / a
            a = (P9 * p * p) / 2147483648.0
            b = p * (P8 / 32768.0)
            c = (p / 256.0) * (p / 256.0) * (p / 256.0) * (P10 / 131072.0)
            press = p + (a + b + c + P7 * 128.0) / 16.0
        H1, H2, H3, H4, H5, H6, H7 = self.H
        tc = temp
        h1 = adc_h - (H1 * 16.0 + (H3 / 2.0) * tc)
        h2 = h1 * ((H2 / 262144.0) * (1.0 + (H4 / 16384.0) * tc + (H5 / 1048576.0) * tc * tc))
        h = h2 + (H6 / 16384.0 + (H7 / 2097152.0) * tc) * h2 * h2
        return temp, press, min(100.0, max(0.0, h))

    def trigger(self):
        """BME680 measures on request; the others measure continuously."""
        if self.kind == BME.BME680:
            try:
                self._w(0x74, (0x02 << 5) | (0x05 << 2) | 0x01)   # temp x2, pressure x16, forced
            except OSError:
                pass

    def read(self):
        """(temperature C, pressure Pa, humidity %) with None for anything missing."""
        try:
            if self.kind == BME.BME680:
                return self._read680()
            if self.kind != BME.NONE:
                return self._read280()
        except OSError:
            pass
        return None, None, None


class QMI8658:
    """QMI8658 6-axis motion sensor on SPI (the T-Beam Supreme's IMU)."""
    ACC_LSB_PER_G = 8192.0          # +-4 g range
    GYR_LSB_PER_DPS = 128.0         # +-256 deg/s range

    def __init__(self, spi, cs):
        self.spi = spi
        self.cs = cs
        self.cs.value(1)
        self.big_endian = False
        self.burst = True
        self.ctrl = []

    def rd(self, reg, n):
        self.cs.value(0)
        try:
            self.spi.write(bytes([0x80 | reg]))     # bit 7 set = read
            return self.spi.read(n, 0x00)
        finally:
            self.cs.value(1)

    def wr(self, reg, val):
        self.cs.value(0)
        try:
            self.spi.write(bytes([reg & 0x7F, val]))
        finally:
            self.cs.value(1)

    def who_am_i(self):
        return self.rd(0x00, 1)[0]

    CONFIG = ((0x02, 0x40),                 # CTRL1: 4-wire SPI, address auto-increment, little-endian
              (0x03, (0b001 << 4) | 0x06),  # CTRL2: accel +-4 g, 125 Hz
              (0x04, (0b100 << 4) | 0x06),  # CTRL3: gyro +-256 deg/s, 125 Hz
              (0x06, 0x11),                 # CTRL5: low-pass filters on (accel + gyro)
              (0x08, 0x03))                 # CTRL7: accel + gyro on

    def setup(self):
        """Reset, configure and check every setting stuck. Returns True if they all did."""
        self.wr(0x60, 0xB0)                       # soft reset
        t0 = time.ticks_ms()
        while time.ticks_diff(time.ticks_ms(), t0) < 1000:
            time.sleep_ms(10)
            if self.rd(0x4D, 1)[0] == 0x80:        # reset finished
                break
        time.sleep_ms(10)
        want = [v for _, v in self.CONFIG]
        back = []
        for _ in range(12):                       # writes made while the chip is still busy are lost
            for reg, val in self.CONFIG:
                self.wr(reg, val)
                time.sleep_ms(2)
            back = [self.rd(reg, 1)[0] for reg, _ in self.CONFIG]
            if back == want:
                break
            time.sleep_ms(150)
        self.ctrl = back
        self.big_endian = bool(back[0] & 0x20)
        self.burst = bool(back[0] & 0x40)
        t0 = time.ticks_ms()
        while time.ticks_diff(time.ticks_ms(), t0) < 500:    # wait for the first sample
            if self.rd(0x2E, 1)[0] & 0x01:
                break
            time.sleep_ms(10)
        return back == want

    def raw(self):
        if self.burst:
            d = self.rd(0x35, 12)                 # AX_L .. GZ_H in one go
        else:
            d = bytes([self.rd(0x35 + i, 1)[0] for i in range(12)])
        v = [(_s16be(d, 2 * i) if self.big_endian else _s16(d, 2 * i)) for i in range(6)]
        acc = [x / self.ACC_LSB_PER_G for x in v[:3]]
        gyr = [x / self.GYR_LSB_PER_DPS for x in v[3:]]
        return acc, gyr

    def diag(self):
        """Register dump for troubleshooting."""
        st = self.rd(0x2E, 1)[0]
        d = [self.rd(0x35 + i, 1)[0] for i in range(12)]
        return "CTRL1/2/3/5/7 %s | STATUS0 %02X | data %s" % (
            " ".join("%02X" % v for v in self.ctrl), st, " ".join("%02X" % v for v in d))


class IMU:
    """Checks the board stays still. Uses the QMI8658 on SPI (T-Beam Supreme), or an
    MPU-6050 / 6500 / 9250 on I2C if there is no QMI8658."""

    def __init__(self, i2c, log, spi_cfg=None, enabled=True):
        self.i2c = i2c
        self.ok = False
        self.name = ""
        self.addr = None
        self.qmi = None
        self.bias = [0.0, 0.0, 0.0]
        self.reset_stats()
        if not enabled:
            return                                      # switched off in config.py
        if spi_cfg:
            self._find_qmi8658(spi_cfg, log)
        if not self.ok and i2c is not None:
            self._find_mpu(i2c, log)
        if not self.ok:
            log("# IMU: no motion sensor found. Movement columns will be empty (GPS data is still fine).")
            return
        log("# IMU: %s found - measuring gyro offset, keep the board still for 2 s..." % self.name)
        s = [0.0, 0.0, 0.0]
        n = 0
        for _ in range(200):
            try:
                _, g = self._raw()
                for i in range(3):
                    s[i] += g[i]
                n += 1
            except OSError:
                pass
            time.sleep_ms(10)
        if n:
            self.bias = [v / n for v in s]
        log("# IMU: %s ready, gyro offset %.2f %.2f %.2f deg/s" % (self.name, self.bias[0], self.bias[1], self.bias[2]))

    def _park_sd_card(self, c, log):
        """The microSD slot shares the motion sensor's SPI wires. A card that has just been
        powered on is in 'SD mode', where it can drive the shared data line. Sending it the
        standard CMD0 with its CS low switches it to SPI mode, where it stays quiet while
        its CS is high. (LilyGO's firmware also starts the SD card first, for this reason.)
        Does nothing harmful if the slot is empty."""
        from machine import SPI, Pin
        sd_cs = Pin(c["sd_cs"], Pin.OUT, value=1)
        try:
            spi = SPI(c["id"], baudrate=200000, polarity=0, phase=0,
                      sck=Pin(c["sck"]), mosi=Pin(c["mosi"]), miso=Pin(c["miso"]))
            spi.write(b"\xff" * 10)                    # at least 74 clocks with CS high
            sd_cs.value(0)
            spi.write(b"\x40\x00\x00\x00\x00\x95")    # CMD0: go idle, in SPI mode
            r = 0xFF
            for _ in range(16):
                r = spi.read(1, 0xFF)[0]
                if r != 0xFF:
                    break
            sd_cs.value(1)
            spi.write(b"\xff")
        except Exception as e:
            sd_cs.value(1)
            log("# SD card slot: could not check (%s)" % e)
            return
        if r == 0x01:
            log("# SD card slot: card found, switched to SPI mode so it keeps off the sensor's wires")
        elif r == 0xFF:
            log("# SD card slot: empty")
        else:
            log("# SD card slot: unclear answer 0x%02X" % r)

    def _find_qmi8658(self, c, log):
        from machine import SPI, Pin
        if c.get("sd_cs") is not None:
            self._park_sd_card(c, log)
        cs = Pin(c["cs"], Pin.OUT, value=1)
        # Try SPI mode 0 and 3 at two speeds, and keep asking for up to 2 s: right after
        # power-on the chip may not answer yet. Every answer is remembered for the log.
        seen = []
        q = None
        t0 = time.ticks_ms()
        while q is None and time.ticks_diff(time.ticks_ms(), t0) < 2000:
            for pol, baud in ((0, 1000000), (1, 1000000), (0, 200000), (1, 200000)):
                try:
                    spi = SPI(c["id"], baudrate=baud, polarity=pol, phase=pol,
                              sck=Pin(c["sck"]), mosi=Pin(c["mosi"]), miso=Pin(c["miso"]))
                    cand = QMI8658(spi, cs)
                    who = cand.who_am_i()
                except Exception as e:
                    log("# IMU: SPI error (%s)" % e)
                    return
                if who not in seen:
                    seen.append(who)
                if who == 0x05:
                    q = cand
                    if pol or baud != 1000000:
                        log("# IMU: QMI8658 answers in SPI mode %d at %d kHz" % (3 if pol else 0, baud // 1000))
                    break
            if q is None:
                time.sleep_ms(100)
        if q is None:
            log("# IMU: no QMI8658 on SPI (CS pin %d, answers seen: %s)"
                % (c["cs"], " ".join("0x%02X" % v for v in seen)))
            # detailed check for troubleshooting: ID (should be 05) and revision, per SPI setting
            parts = []
            for pol, baud in ((0, 1000000), (1, 1000000), (0, 200000), (1, 200000)):
                try:
                    spi = SPI(c["id"], baudrate=baud, polarity=pol, phase=pol,
                              sck=Pin(c["sck"]), mosi=Pin(c["mosi"]), miso=Pin(c["miso"]))
                    t = QMI8658(spi, cs)
                    ids = [t.rd(0x00, 1)[0] for _ in range(3)]
                    rev = t.rd(0x01, 1)[0]
                    parts.append("mode%d/%dk: %s rev %02X" % (3 if pol else 0, baud // 1000,
                                                            " ".join("%02X" % v for v in ids), rev))
                except Exception as e:
                    parts.append("mode%d: %s" % (3 if pol else 0, e))
            # Is anything driving the data-in wire while the sensor is NOT selected?
            try:
                cs(1)
                spi = SPI(c["id"], baudrate=200000, polarity=0, phase=0,
                          sck=Pin(c["sck"]), mosi=Pin(c["mosi"]), miso=Pin(c["miso"]))
                idle = spi.read(2, 0x00)
                parts.append("not selected: %02X %02X" % (idle[0], idle[1]))
                m = Pin(c["miso"], Pin.IN, Pin.PULL_UP)
                time.sleep_ms(2)
                up = m.value()
                m = Pin(c["miso"], Pin.IN, Pin.PULL_DOWN)
                time.sleep_ms(2)
                parts.append("MISO pulled up/down reads %d/%d" % (up, m.value()))
            except Exception as e:
                parts.append("idle check: %s" % e)
            log("# IMU detail: " + " | ".join(parts))
            return
        try:
            settings_ok = q.setup()
            acc, _ = q.raw()
        except OSError as e:
            log("# IMU: QMI8658 found but setup failed (%s)" % e)
            return
        m = math.sqrt(acc[0] ** 2 + acc[1] ** 2 + acc[2] ** 2)
        if m < 0.5 or m > 1.6:
            log("# IMU: QMI8658 reads %.2f g instead of about 1 g - not using it" % m)
            log("# IMU: QMI8658 registers: " + q.diag())
            return
        if not settings_ok:
            log("# IMU: note - some QMI8658 settings did not stick: " + q.diag())
        self.qmi = q
        self._raw = q.raw
        self.name = "QMI8658 (SPI)"
        self.ok = True

    def _find_mpu(self, i2c, log):
        for a in (0x68, 0x69):
            try:
                who = i2c.readfrom_mem(a, 0x75, 1)[0]
            except OSError:
                continue
            self.addr = a
            try:
                for reg, val, wait in ((0x6B, 0x80, 100), (0x6B, 0x01, 50),  # reset, wake up
                                       (0x1A, 0x03, 0),    # low-pass ~44 Hz
                                       (0x19, 9, 0),       # 100 samples/s
                                       (0x1B, 0x00, 0),    # gyro +-250 deg/s
                                       (0x1C, 0x00, 0),    # accel +-2 g
                                       (0x1D, 0x03, 50)):  # accel low-pass (MPU-6500/9250)
                    i2c.writeto_mem(a, reg, bytes([val]))
                    if wait:
                        time.sleep_ms(wait)
                acc, gyr = self._mpu_raw()
            except OSError:
                self.addr = None
                continue
            m = math.sqrt(acc[0] ** 2 + acc[1] ** 2 + acc[2] ** 2)
            if m < 0.5 or m > 1.6:
                log("# Device at 0x%02X (WHO_AM_I 0x%02X) doesn't read like an IMU (%.2f g), skipping" % (a, who, m))
                self.addr = None
                continue
            self._raw = self._mpu_raw
            self.name = "MPU-6050 family at 0x%02X" % a
            self.ok = True
            return

    def _mpu_raw(self):
        d = self.i2c.readfrom_mem(self.addr, 0x3B, 14)
        acc = [_s16be(d, 2 * i) / 16384.0 for i in range(3)]       # +-2 g range
        gyr = [_s16be(d, 8 + 2 * i) / 131.0 for i in range(3)]     # +-250 deg/s range
        return acc, gyr

    def reset_stats(self):
        self.n = 0
        self.sum_dm = 0.0          # sums of (|a| - 1 g): small numbers keep 32-bit floats precise
        self.sum_dm2 = 0.0
        self.sum_a = [0.0, 0.0, 0.0]
        self.gyro_max = 0.0

    def sample(self):
        try:
            acc, gyr = self._raw()
        except OSError:
            return
        dm = math.sqrt(acc[0] ** 2 + acc[1] ** 2 + acc[2] ** 2) - 1.0
        self.n += 1
        self.sum_dm += dm
        self.sum_dm2 += dm * dm
        for i in range(3):
            self.sum_a[i] += acc[i]
        dx, dy, dz = gyr[0] - self.bias[0], gyr[1] - self.bias[1], gyr[2] - self.bias[2]
        w = math.sqrt(dx * dx + dy * dy + dz * dz)
        if w > self.gyro_max:
            self.gyro_max = w
        if w < 3.0:                # slowly follow gyro drift while still
            for i in range(3):
                self.bias[i] += 0.0005 * (gyr[i] - self.bias[i])

    def stats(self):
        """(mean |a| in g, shaking in milli-g, max rotation deg/s, mean gravity vector) or None."""
        if not self.ok or self.n == 0:
            return None
        mean = self.sum_dm / self.n
        var = self.sum_dm2 / self.n - mean * mean
        g = [v / self.n for v in self.sum_a]
        return 1.0 + mean, math.sqrt(var if var > 0 else 0) * 1000.0, self.gyro_max, g


def angle_deg(u, v):
    """Angle between two vectors in degrees."""
    cx = u[1] * v[2] - u[2] * v[1]
    cy = u[2] * v[0] - u[0] * v[2]
    cz = u[0] * v[1] - u[1] * v[0]
    dot = u[0] * v[0] + u[1] * v[1] + u[2] * v[2]
    return math.atan2(math.sqrt(cx * cx + cy * cy + cz * cz), dot) * 57.29578
