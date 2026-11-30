# pmu.py - switches on the T-Beam Supreme's power rails (AXP2101 power chip)
#
# On this board the GPS, LoRa radio, sensors and SD card each get their 3.3 V
# from the AXP2101. After the board has been completely without power, some of
# these rails can be off, and then the GPS stays silent. This turns them on,
# the same way LilyGO's own firmware does:
#   ALDO1  motion sensor, magnetometer, BME280, screen
#   ALDO2  sensors, real-time clock
#   ALDO3  LoRa radio
#   ALDO4  GPS
#   BLDO1  SD card
# Nothing else (like the ESP32's own supply) is touched.

import time

ADDR = 0x34
REG_CHIP_ID = 0x03
CHIP_ID_AXP2101 = 0x4A
REG_LDO_ON = 0x90            # bit 0..5 = ALDO1..4, BLDO1, BLDO2
MV_3V3 = (3300 - 500) // 100  # LDO voltage code: 500 mV + 100 mV per step

RAILS = (("ALDO1", 0, 0x92), ("ALDO2", 1, 0x93), ("ALDO3", 2, 0x94),
         ("ALDO4", 3, 0x95), ("BLDO1", 4, 0x96))


SENSOR_RAILS = 0x01 | 0x02 | 0x10   # ALDO1, ALDO2, BLDO1: sensors, screen, SD card (not the GPS)
OFF_MS = 1000                       # how long the sensor rails stay off


def _release(pins):
    """Stop driving the sensors' wires. A soft restart (Thonny's Stop / Ctrl+D) leaves the
    ESP32's pins as the last program set them, e.g. the motion sensor's CS pin high. A pin
    held high can keep a switched-off chip half powered through it, so it never really resets."""
    from machine import Pin
    for n in pins:
        if n is not None:
            try:
                Pin(n, Pin.IN, None)        # input, no pull-up/down
            except Exception:
                pass


def power_on(i2c, log, release_pins=()):
    """Returns True if the GPS rail was off and has just been switched on.
    Like LilyGO's own firmware, it also switches the sensor rails off first (here for 1 s,
    with the sensors' wires released), so the motion sensor, BME280 and screen always start
    from a clean power-on state (a Ctrl+D restart alone does not reset them). The GPS rail
    is left alone so it keeps its satellites."""
    try:
        if ADDR not in i2c.scan():
            log("# Power chip: not found on its I2C bus (SDA %s / SCL %s). If the GPS stays silent, tell me."
                % _pins())
            return False
        cid = i2c.readfrom_mem(ADDR, REG_CHIP_ID, 1)[0]
        if cid != CHIP_ID_AXP2101:
            log("# Power chip at 0x34 has id 0x%02X, not an AXP2101 - leaving it alone" % cid)
            return False
        on = i2c.readfrom_mem(ADDR, REG_LDO_ON, 1)[0]
        was_off = [name for name, bit, _ in RAILS if not on & (1 << bit)]
        _release(release_pins)
        if on & SENSOR_RAILS:
            i2c.writeto_mem(ADDR, REG_LDO_ON, bytes([on & ~SENSOR_RAILS & 0xFF]))
            time.sleep_ms(OFF_MS)
            on = i2c.readfrom_mem(ADDR, REG_LDO_ON, 1)[0]
        for name, bit, vreg in RAILS:
            v = i2c.readfrom_mem(ADDR, vreg, 1)[0]
            if v & 0x1F != MV_3V3:
                i2c.writeto_mem(ADDR, vreg, bytes([(v & 0xE0) | MV_3V3]))
        mask = 0
        for _, bit, _ in RAILS:
            mask |= 1 << bit
        if on & mask != mask:
            i2c.writeto_mem(ADDR, REG_LDO_ON, bytes([on | mask]))
            time.sleep_ms(100)
        if was_off:
            log("# Power chip: AXP2101 - switched on %s (3.3 V), sensors restarted. GPS is on ALDO4."
                % ", ".join(was_off))
        else:
            log("# Power chip: AXP2101 - power on, sensors switched off for %d s for a clean start"
                % (OFF_MS // 1000))
        return "ALDO4" in was_off
    except OSError as e:
        log("# Power chip: could not talk to it (%s)" % e)
        return False


def _pins():
    import config as C
    return C.PMU_SDA_PIN, C.PMU_SCL_PIN
