"""Quick hardware sanity check. Run this before collecting data.

  python src/check_sensor.py --list              # show serial ports
  python src/check_sensor.py --port COM3         # 3 s test with the sensor lying still
"""
import argparse, time
import numpy as np
from config import BAUD, FS, LSB_PER_G
from serial_io import open_port, read_sample, list_ports

ap = argparse.ArgumentParser()
ap.add_argument("--port")
ap.add_argument("--list", action="store_true")
args = ap.parse_args()

if args.list or not args.port:
    ports = list_ports()
    print("Serial ports:" if ports else "No serial ports found.")
    for d, desc in ports:
        print(f"  {d}  {desc}")
    raise SystemExit(0)

ser = open_port(args.port, BAUD)
time.sleep(2)
ser.reset_input_buffer()
rows, bad, t0 = [], 0, time.time()
while time.time() - t0 < 3:
    s = read_sample(ser)
    rows.append(s) if s else None
    bad += 0 if s else 1
if not rows:
    raise SystemExit("FAIL: no samples received. Check the port, baud rate and wiring. "
                     "Open the Arduino Serial Monitor: an ERROR line means the sensor is not detected.")
d = np.array(rows) / LSB_PER_G
rate = len(rows) / 3
mag = np.linalg.norm(d.mean(axis=0))
print(f"Sample rate : {rate:.0f} Hz (expected {FS})   {'OK' if 0.9 * FS <= rate <= 1.1 * FS else 'CHECK'}")
print(f"Mean x,y,z  : {d.mean(axis=0).round(3)} g")
print(f"|mean|      : {mag:.3f} g (about 1.0 g when the sensor is still)   {'OK' if 0.85 <= mag <= 1.15 else 'CHECK'}")
print(f"Noise (std) : {d.std(axis=0).round(4)} g")
print(f"Bad lines   : {bad}")
