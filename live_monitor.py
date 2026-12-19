"""Real-time condition monitoring with a live Matplotlib dashboard.

Dashboard panels:
  * Status badge     - NORMAL / ABNORMAL (smoothed over the last 3 windows)
  * P(abnormal)      - classifier probability history with the 0.5 threshold
  * Waveform         - live time-domain x, y, z acceleration (gravity removed)
  * Frequency spectrum - FFT (x/y/z combined) with the dominant peak marked

Usage:
  python src/live_monitor.py --port COM3              # dashboard with Arduino
  python src/live_monitor.py --port COM3 --no-plot    # console only
  python src/live_monitor.py --demo                   # synthetic data, no hardware

Press d in the window to save docs/dashboard.png (real data only).
Close the window (or press q) to stop.
"""
import argparse
import os
import threading
import time
from collections import deque

import joblib
import numpy as np

from config import BAUD, FS, WINDOW, STEP, MODEL_PATH, CLASSES, LSB_PER_G
from features import window_features

FFT_N = 512            # zero-padded FFT length for a smoother spectrum
HIST_LEN = 60          # number of predictions kept in the probability plot


# --------------------------------------------------------------------------
# Data sources (run in a background thread so the GUI never blocks)
# --------------------------------------------------------------------------
class SampleBuffer:
    """Thread-safe rolling buffer of raw (x, y, z) samples."""

    def __init__(self, seconds):
        self.buf = deque(maxlen=int(seconds * FS))
        self.lock = threading.Lock()
        self.total = 0
        self.rate = 0.0
        self._count, self._t = 0, time.time()

    def add(self, sample):
        with self.lock:
            self.buf.append(sample)
            self.total += 1
        self._count += 1
        now = time.time()
        if now - self._t >= 1.0:
            self.rate = self._count / (now - self._t)
            self._count, self._t = 0, now

    def snapshot(self):
        with self.lock:
            return np.array(self.buf), self.total


def serial_reader(ser, buf, stop):
    from serial_io import read_sample
    try:
        while not stop.is_set():
            s = read_sample(ser)
            if s:
                buf.add(s)
    finally:
        ser.close()


def demo_reader(buf, stop):
    """Synthetic vibration that alternates normal/abnormal every 12 s.
    Only for testing the dashboard UI; it is NOT real machine data."""
    rng = np.random.default_rng()
    n, chunk = 0, 10
    t_next = time.time()
    while not stop.is_set():
        t = np.arange(n, n + chunk) / FS
        abnormal = int(t[0] // 12) % 2 == 1
        amp, f = (0.15, 95.0) if abnormal else (0.05, 50.0)
        x = amp * np.sin(2 * np.pi * f * t) + 0.02 * rng.standard_normal(chunk)
        y = 0.5 * amp * np.sin(2 * np.pi * f * t + 1) + 0.02 * rng.standard_normal(chunk)
        z = 1.0 + 0.02 * rng.standard_normal(chunk)
        for row in (np.c_[x, y, z] * LSB_PER_G).astype(int):
            buf.add(tuple(row))
        n += chunk
        t_next += chunk / FS
        time.sleep(max(0.0, t_next - time.time()))


# --------------------------------------------------------------------------
# Classifier wrapper
# --------------------------------------------------------------------------
class Predictor:
    def __init__(self, model_path):
        self.model = joblib.load(model_path)
        try:
            self.model.set_params(n_jobs=1)   # avoids thread overhead for 1 sample
        except ValueError:
            pass
        classes = list(self.model.classes_)
        self.abn_idx = classes.index(1) if 1 in classes else None
        self.recent = deque(maxlen=3)         # majority vote to stop flicker
        self.last_total = 0
        self.p = None
        self.state = None                     # None, 0 (normal) or 1 (abnormal)

    def update(self, data, total):
        """Classify the newest window once STEP new samples have arrived."""
        if len(data) < WINDOW or total - self.last_total < STEP:
            return False
        self.last_total = total
        f = window_features(data[-WINDOW:]).reshape(1, -1)
        proba = self.model.predict_proba(f)[0]
        self.p = float(proba[self.abn_idx]) if self.abn_idx is not None else 0.0
        self.recent.append(int(self.p >= 0.5))
        self.state = int(sum(self.recent) * 2 > len(self.recent))
        return True


# --------------------------------------------------------------------------
# Dashboard
# --------------------------------------------------------------------------
class Dashboard:
    GREEN, RED, GREY = "#2e9e5b", "#d64545", "#8a8f98"

    def __init__(self, buf, pred, view_seconds, demo=False):
        import matplotlib.pyplot as plt
        from matplotlib.patches import FancyBboxPatch

        self.plt, self.buf, self.pred = plt, buf, pred
        self.view_seconds, self.demo = view_seconds, demo
        self.hist = deque(maxlen=HIST_LEN)
        self.wave_lim, self.spec_lim = 0.1, 0.02

        self.fig = plt.figure(figsize=(11, 8.2))
        self.fig.canvas.manager.set_window_title("Predictive Maintenance - Live Monitor")
        gs = self.fig.add_gridspec(3, 2, height_ratios=[0.9, 2, 2],
                                   hspace=0.5, wspace=0.18,
                                   left=0.07, right=0.97, top=0.93, bottom=0.07)

        # --- status badge ---
        self.ax_badge = self.fig.add_subplot(gs[0, 0])
        self.ax_badge.axis("off")
        self.badge = FancyBboxPatch((0.0, 0.05), 1.0, 0.9,
                                    boxstyle="round,pad=0.0,rounding_size=0.12",
                                    transform=self.ax_badge.transAxes,
                                    fc=self.GREY, ec="none")
        self.ax_badge.add_patch(self.badge)
        self.badge_text = self.ax_badge.text(
            0.5, 0.60, "WAITING", ha="center", va="center", fontsize=28,
            fontweight="bold", color="white", transform=self.ax_badge.transAxes)
        self.badge_sub = self.ax_badge.text(
            0.5, 0.20, "collecting first window...", ha="center", va="center",
            fontsize=10, color="white", transform=self.ax_badge.transAxes)

        # --- probability history ---
        self.ax_hist = self.fig.add_subplot(gs[0, 1])
        (self.hist_line,) = self.ax_hist.plot([], [], color="#1f3a5f", lw=1.6)
        self.ax_hist.axhline(0.5, color=self.RED, ls="--", lw=1)
        self.ax_hist.set(ylim=(0, 1), xlim=(0, HIST_LEN), title="P(abnormal) history")
        self.ax_hist.set_xticks([])

        # --- waveform ---
        self.ax_wave = self.fig.add_subplot(gs[1, :])
        colors = ["#1f77b4", "#ff7f0e", "#2ca02c"]
        self.wave_lines = [self.ax_wave.plot([], [], lw=0.8, color=c, label=l)[0]
                           for c, l in zip(colors, "xyz")]
        self.ax_wave.set(xlim=(-view_seconds, 0), ylim=(-0.1, 0.1),
                         xlabel="Time (s)", ylabel="Acceleration (g, DC removed)",
                         title="Time-domain waveform")
        self.ax_wave.legend(loc="upper left", ncol=3, fontsize=8)
        self.ax_wave.grid(alpha=0.3)

        # --- spectrum ---
        self.ax_spec = self.fig.add_subplot(gs[2, :])
        self.freqs = np.fft.rfftfreq(FFT_N, 1.0 / FS)
        (self.spec_line,) = self.ax_spec.plot(self.freqs, np.zeros_like(self.freqs),
                                              color="#6a3d9a", lw=1.2)
        self.peak_line = self.ax_spec.axvline(0, color=self.RED, ls="--", lw=1, visible=False)
        self.peak_text = self.ax_spec.text(0.99, 0.92, "", ha="right", va="top",
                                           transform=self.ax_spec.transAxes, fontsize=10)
        self.ax_spec.set(xlim=(0, FS / 2), ylim=(0, 0.02), xlabel="Frequency (Hz)",
                         ylabel="Amplitude (g)", title="Frequency spectrum (FFT, x/y/z combined)")
        self.ax_spec.grid(alpha=0.3)

        self.footer = self.fig.text(0.07, 0.015, "", fontsize=9, color="#555")
        if demo:
            self.fig.text(0.97, 0.015, "DEMO MODE - synthetic signal, not real machine data",
                          ha="right", fontsize=9, color=self.RED)

        from matplotlib.animation import FuncAnimation
        self.anim = FuncAnimation(self.fig, self.update, interval=100,
                                  cache_frame_data=False)
        self.fig.canvas.mpl_connect("key_press_event", self._on_key)

    def _on_key(self, event):
        if event.key != "d":
            return
        if self.demo:
            print("Screenshot disabled in demo mode (synthetic data).")
            return
        os.makedirs("docs", exist_ok=True)
        self.fig.savefig("docs/dashboard.png", dpi=130)
        print("Saved docs/dashboard.png  (then run: python src/update_readme.py)")

    def _set_badge(self):
        s, p = self.pred.state, self.pred.p
        if s is None:
            color, text, sub = self.GREY, "WAITING", "collecting first window..."
        elif s == 0:
            color, text = self.GREEN, CLASSES[0].upper()
            sub = f"P(abnormal) = {p:.2f}"
        else:
            color, text = self.RED, CLASSES[1].upper()
            sub = f"P(abnormal) = {p:.2f}   |   check machine"
        self.badge.set_facecolor(color)
        self.badge_text.set_text(text)
        self.badge_sub.set_text(sub)

    def update(self, _frame):
        data, total = self.buf.snapshot()
        if len(data) < 2:
            return

        # classifier
        if self.pred.update(data, total):
            self.hist.append(self.pred.p)
            self.hist_line.set_data(range(len(self.hist)), list(self.hist))
        self._set_badge()

        # waveform (last view_seconds)
        g = data / LSB_PER_G
        g = g - g.mean(axis=0)
        n = len(g)
        t = (np.arange(n) - n) / FS
        for i, line in enumerate(self.wave_lines):
            line.set_data(t, g[:, i])
        target = max(0.05, 1.2 * float(np.max(np.abs(g))))
        self.wave_lim = max(target, 0.8 * self.wave_lim + 0.2 * target)
        self.ax_wave.set_ylim(-self.wave_lim, self.wave_lim)

        # spectrum of the newest WINDOW samples (vector magnitude)
        if n >= WINDOW:
            seg = g[-WINDOW:]
            w = np.hanning(WINDOW)[:, None]
            per_axis = 2.0 * np.abs(np.fft.rfft(seg * w, n=FFT_N, axis=0)) / np.sum(w)
            amp = np.sqrt((per_axis ** 2).sum(axis=1))   # combine x, y, z
            self.spec_line.set_ydata(amp)
            target = max(0.01, 1.2 * float(amp.max()))
            self.spec_lim = max(target, 0.8 * self.spec_lim + 0.2 * target)
            self.ax_spec.set_ylim(0, self.spec_lim)
            k = int(np.argmax(amp[2:])) + 2          # ignore the lowest bins
            self.peak_line.set_xdata([self.freqs[k]])
            self.peak_line.set_visible(True)
            self.peak_text.set_text(f"dominant: {self.freqs[k]:.0f} Hz")

        self.footer.set_text(f"sample rate: {self.buf.rate:.0f} Hz   "
                             f"samples: {total}   window: {WINDOW / FS:.2f} s   [d] screenshot")

    def show(self):
        self.plt.show()


# --------------------------------------------------------------------------
# Entry point
# --------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", help="serial port, e.g. COM3 or /dev/ttyACM0")
    ap.add_argument("--demo", action="store_true", help="use synthetic data (no hardware)")
    ap.add_argument("--no-plot", action="store_true", help="console output only")
    ap.add_argument("--view-seconds", type=float, default=4.0,
                    help="seconds of waveform shown (default 4)")
    ap.add_argument("--model", default=MODEL_PATH)
    args = ap.parse_args()

    if not args.demo and not args.port:
        ap.error("--port is required unless --demo is used")
    if not os.path.exists(args.model):
        raise SystemExit(f"Model not found at {args.model}. Run src/train.py first.")

    pred = Predictor(args.model)
    buf = SampleBuffer(max(args.view_seconds, WINDOW / FS * 2))
    stop = threading.Event()

    if args.demo:
        target, targs = demo_reader, (buf, stop)
    else:
        from serial_io import open_port
        ser = open_port(args.port, BAUD)       # opened here so errors show up now
        time.sleep(2)                          # Arduino resets when the port opens
        ser.reset_input_buffer()
        target, targs = serial_reader, (ser, buf, stop)
    threading.Thread(target=target, args=targs, daemon=True).start()

    try:
        if args.no_plot:
            print("Monitoring... Ctrl+C to stop")
            last = 0
            while True:
                data, total = buf.snapshot()
                if pred.update(data, total) and total != last:
                    last = total
                    flag = "!! ALERT" if pred.state == 1 else "OK"
                    print(f"[{flag:8s}] state={CLASSES[pred.state]:8s} "
                          f"P(abnormal)={pred.p:.2f}")
                time.sleep(0.02)
        else:
            Dashboard(buf, pred, args.view_seconds, demo=args.demo).show()
    except KeyboardInterrupt:
        pass
    finally:
        stop.set()
        print("Stopped.")


if __name__ == "__main__":
    main()
