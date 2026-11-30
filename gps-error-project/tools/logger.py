#!/usr/bin/env python3
"""
logger.py - save the ESP32 GPS logger output to files on your laptop.

    pip install pyserial
    python tools/logger.py                  # finds the ESP32 by itself
    python tools/logger.py --port COM5      # Windows, if it picks the wrong port
    python tools/logger.py --port /dev/ttyACM0   # Linux (Mac: /dev/cu.usbmodem...)

It creates three files in ./data/ named after the start time:
    gps_YYYYmmdd_HHMMSS.csv    one row per second  <- what you train on
    gps_YYYYmmdd_HHMMSS.nmea   raw GPS sentences   <- backup for extra analysis
    gps_YYYYmmdd_HHMMSS.log    the board's status messages

Leave it running for days. If the USB cable drops out it waits and carries on
in the same files. Stop it with Ctrl+C.

Close Thonny (or any serial monitor) first: only one program can use the port.
"""
import argparse
import datetime as dt
import os
import sys
import time

USB_SERIAL_CHIPS = {0x10C4: "CP210x", 0x1A86: "CH340/CH9102", 0x0403: "FTDI", 0x303A: "Espressif USB"}


def utc_now():
    return dt.datetime.now(dt.timezone.utc)


def clock():
    return dt.datetime.now().strftime("%H:%M:%S")


class Recorder:
    """Sorts the board's lines into the CSV, NMEA and log files."""

    def __init__(self, outdir, prefix="gps"):
        os.makedirs(outdir, exist_ok=True)
        stamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
        self.base = os.path.join(outdir, f"{prefix}_{stamp}")
        self.nmea = open(self.base + ".nmea", "a", encoding="ascii", errors="replace", newline="\n")
        self.log = open(self.base + ".log", "a", encoding="utf-8", newline="\n")
        self.csv = None
        self.csv_name = None
        self.header = None
        self.part = 1
        self.rows = 0
        self.bad_rows = 0
        self.before_header = 0
        self.last = {}

    def _open_csv(self, header):
        name = self.base + (".csv" if self.part == 1 else f"_part{self.part}.csv")
        self.csv = open(name, "a", encoding="ascii", newline="\n")
        self.csv.write("pc_utc," + ",".join(header) + "\n")
        self.csv.flush()
        self.header = header
        self.csv_name = name
        print(f"[{clock()}] saving rows to {name}")

    def handle(self, line):
        if line.startswith("D,"):
            if self.header is None:          # header comes at least once a minute
                self.before_header += 1
                return
            fields = line[2:].split(",")
            if len(fields) != len(self.header):
                self.bad_rows += 1           # half a line, e.g. right after plugging in
                return
            self.csv.write(utc_now().isoformat(timespec="milliseconds") + "," + line[2:] + "\n")
            self.csv.flush()
            self.rows += 1
            self.last = dict(zip(self.header, fields))
        elif line.startswith("H,"):
            header = line[2:].split(",")
            if self.header is None:
                self._open_csv(header)
            elif header != self.header:      # firmware changed: start a new file
                self.csv.close()
                self.part += 1
                self._open_csv(header)
        elif line.startswith("$"):
            self.nmea.write(line + "\n")
        elif line.startswith("#"):
            msg = line[1:].strip()
            if msg:
                print(f"[{clock()}] board: {msg}")
                self.log.write(f"{utc_now().isoformat(timespec='seconds')} {msg}\n")
                self.log.flush()
        # anything else is start-up noise from the ESP32: ignore it

    def status(self):
        self.nmea.flush()
        L = self.last
        if not L:
            print(f"[{clock()}] waiting for data rows...")
            return

        def g(key, fmt="{}"):
            v = L.get(key, "")
            return fmt.format(v) if v != "" else "-"

        fix = L.get("fix_q", "")
        fixtxt = "NO FIX yet" if fix in ("", "0") else f"fix {fix}"
        pred = f" | network: {L['pred_err_m']} m off" if L.get("pred_err_m") else ""
        print(f"[{clock()}] rows {self.rows:,} | {fixtxt} | sats {g('sats_used')} | hdop {g('hdop')} | "
              f"{g('lat')}, {g('lon')}{pred}")

    def close(self):
        for f in (self.csv, self.nmea, self.log):
            if f:
                f.close()
        print(f"\nSaved {self.rows:,} rows.")
        if self.csv_name:
            print(f"  {self.csv_name}")
        print(f"  {self.base}.nmea\n  {self.base}.log")
        if self.bad_rows:
            print(f"  ({self.bad_rows} broken lines skipped - normal right after connecting)")


def find_port():
    from serial.tools import list_ports
    ports = list(list_ports.comports())
    likely = [p for p in ports if p.vid in USB_SERIAL_CHIPS]
    cands = likely or ports
    if len(cands) == 1:
        return cands[0].device
    if not cands:
        sys.exit("No serial ports found. Is the ESP32 plugged in with a data cable?\n"
                 "Windows: you may need the CP210x or CH340 USB driver.")
    print("Several serial ports found. Run again with one of these, e.g. --port COM5:")
    for p in cands:
        print(f"  {p.device:<15} {p.description}")
    sys.exit(1)


def open_port(port, baud, restart):
    import serial
    s = serial.Serial()
    s.port, s.baudrate, s.timeout = port, baud, 1
    # Both control lines on and never toggled: the ESP32-S3's built-in USB only sends
    # MicroPython's output while DTR is on, and toggling the lines can reset the board.
    s.dtr = True
    s.rts = True
    s.open()
    if restart:
        # Restart main.py (Ctrl+C, then Ctrl+D = MicroPython soft reboot), so the
        # log starts with the board's start-up checks. The USB link stays up.
        s.write(b"\x03")
        time.sleep(0.2)
        s.write(b"\x03")
        time.sleep(0.2)
        s.write(b"\x04")
        s.flush()
    return s


def run_serial(args, rec):
    import serial
    port = args.port or find_port()
    first = True
    next_status = time.time() + args.status_every
    while True:
        ser = None
        try:
            ser = open_port(port, args.baud, restart=first and not args.no_reset)
            print(f"[{clock()}] connected to {port}. Leave this window open. Ctrl+C to stop.")
            first = False
            pending = b""
            while True:
                chunk = ser.readline()
                if chunk:
                    pending += chunk
                    if pending.endswith(b"\n"):
                        rec.handle(pending.decode("ascii", errors="replace").strip())
                        pending = b""
                if time.time() >= next_status:
                    rec.status()
                    next_status = time.time() + args.status_every
        except serial.SerialException as e:
            msg = str(e)
            if first and ("denied" in msg.lower() or "busy" in msg.lower()):
                sys.exit(f"Can't open {port}: {msg}\nClose Thonny (or any other program using the port).")
            print(f"[{clock()}] connection lost ({msg.splitlines()[0] if msg else 'unplugged'}). "
                  f"Retrying every 3 s - check the USB cable.")
            if ser is not None:
                try:
                    ser.close()
                except Exception:
                    pass
            time.sleep(3)
            if not args.port:
                try:
                    port = find_port()
                except SystemExit:
                    pass


def main():
    ap = argparse.ArgumentParser(description="Save the ESP32 GPS logger output to CSV.")
    ap.add_argument("--port", help="serial port, e.g. COM5 or /dev/ttyUSB0 (default: auto)")
    ap.add_argument("--baud", type=int, default=115200)
    ap.add_argument("--out", default="data", help="folder for the files (default: data)")
    ap.add_argument("--status-every", type=float, default=10, help="seconds between status lines")
    ap.add_argument("--no-reset", action="store_true", help="don't restart main.py on the board when connecting")
    ap.add_argument("--stdin", action="store_true", help="read lines from stdin instead of a port (testing)")
    args = ap.parse_args()

    if not args.stdin:
        try:
            import serial  # noqa: F401
        except ImportError:
            sys.exit("pyserial is missing. Install it with:  pip install pyserial")

    rec = Recorder(args.out)
    try:
        if args.stdin:
            for line in sys.stdin:
                rec.handle(line.strip())
            rec.status()
        else:
            run_serial(args, rec)
    except KeyboardInterrupt:
        pass
    finally:
        rec.close()


if __name__ == "__main__":
    main()
