"""Plot time signal and power spectrum of one normal and one abnormal recording.
Saves docs/signal_comparison.png (use it in your README).

  python src/plot_signal.py data/raw/normal_XXXX.csv data/raw/abnormal_XXXX.csv
"""
import sys
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import signal
from config import FS, LSB_PER_G

if len(sys.argv) != 3:
    raise SystemExit("Usage: python src/plot_signal.py <normal.csv> <abnormal.csv>")

fig, ax = plt.subplots(2, 2, figsize=(11, 6))
for col, (path, name) in enumerate(zip(sys.argv[1:], ["Normal", "Abnormal"])):
    d = pd.read_csv(path)[["x", "y", "z"]].values / LSB_PER_G
    d = d - d.mean(axis=0)
    mag = np.linalg.norm(d, axis=1)
    seg = mag[:FS * 2]
    ax[0, col].plot(np.arange(len(seg)) / FS, seg, lw=0.7)
    ax[0, col].set(title=f"{name}: vibration magnitude", xlabel="Time (s)", ylabel="g")
    f, p = signal.welch(mag, fs=FS, nperseg=256)
    ax[1, col].semilogy(f, p)
    ax[1, col].set(title=f"{name}: power spectrum", xlabel="Frequency (Hz)", ylabel="PSD")
import os; os.makedirs("docs", exist_ok=True)
plt.tight_layout()
plt.savefig("docs/signal_comparison.png", dpi=150)
print("Saved docs/signal_comparison.png")
