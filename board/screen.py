# screen.py - status page on the T-Beam Supreme's OLED (SH1106, I2C address 0x3C)
# Same commands as the course's sh1106.py driver, kept tiny: 8 lines of 16 characters.

import framebuf


class Screen:
    def __init__(self, i2c, addr=0x3C, flip=False):
        self.i2c = i2c
        self.addr = addr
        self.buf = bytearray(128 * 8)
        self.fb = framebuf.FrameBuffer(self.buf, 128, 64, framebuf.MONO_VLSB)
        self.is_on = False
        self._cmd(0xA0 | (1 if flip else 0))    # segment remap
        self._cmd(0xC0 | (8 if flip else 0))    # COM scan direction
        self._cmd(0x81)                         # contrast: lower = less burn-in
        self._cmd(0x60)
        self.show([])
        self.power(True)

    def _cmd(self, c):
        self.i2c.writeto(self.addr, bytes([0x80, c]))

    def power(self, on):
        self._cmd(0xAF if on else 0xAE)
        self.is_on = on

    def show(self, lines):
        fb = self.fb
        fb.fill(0)
        for i, t in enumerate(lines[:8]):
            fb.text(t[:16], 0, i * 8, 1)
        mv = memoryview(self.buf)
        for page in range(8):
            self._cmd(0xB0 | page)
            self._cmd(0x02)                     # SH1106 RAM is 132 wide: 2-column offset
            self._cmd(0x10)
            self.i2c.writeto(self.addr, b"\x40" + bytes(mv[page * 128:(page + 1) * 128]))
