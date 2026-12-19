"""Record labelled vibration data from the Arduino to a CSV file.

Describe the condition with --note; it is saved next to the CSV and appears
automatically in the README results.

  python src/collect_data.py --port COM3 --label normal --seconds 60 --note "fan on medium, clean blades"
  python src/collect_data.py --port COM3 --label abnormal --seconds 60 --note "tape on one blade"
"""
import argparse, csv, json, os, time
from config import BAUD, FS
from serial_io import open_port, read_sample

ap = argparse.ArgumentParser()
ap.add_argument("--port", required=True)
ap.add_argument("--label", required=True, choices=["normal", "abnormal"])
ap.add_argument("--seconds", type=int, default=60)
ap.add_argument("--note", default="", help="short description of the machine condition")
args = ap.parse_args()

os.makedirs("data/raw", exist_ok=True)
stem = f"data/raw/{args.label}_{int(time.time())}"
ser = open_port(args.port, BAUD)
time.sleep(2)  # Arduino resets on serial open
ser.reset_input_buffer()

n, t_end = 0, time.time() + args.seconds
with open(stem + ".csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["x", "y", "z"])
    while time.time() < t_end:
        s = read_sample(ser)
        if s:
            w.writerow(s)
            n += 1
ser.close()

rate = n / args.seconds
if n == 0:
    os.remove(stem + ".csv")
    raise SystemExit("No samples received. Run src/check_sensor.py and check the wiring.")
with open(stem + ".json", "w") as f:
    json.dump({"label": args.label, "note": args.note, "seconds": args.seconds,
               "samples": n, "effective_rate_hz": round(rate, 1)}, f, indent=2)
print(f"Saved {n} samples ({rate:.0f} Hz effective) to {stem}.csv")
if rate < 0.9 * FS:
    print(f"WARNING: effective rate is below {FS} Hz. Samples were dropped; "
          "features and results will be unreliable. Close other serial programs and retry.")
