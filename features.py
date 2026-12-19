"""DSP feature extraction: time- and frequency-domain features per window."""
import numpy as np
from scipy import signal, stats
from config import FS, WINDOW, STEP, LSB_PER_G

_TIME = ["rms", "std", "peak", "p2p", "skew", "kurtosis", "crest"]
_FREQ = ["dom_freq", "centroid", "entropy", "band_0_50", "band_50_100",
         "band_100_150", "band_150_200"]
CHANNELS = ["x", "y", "z", "mag"]


def feature_names():
    return [f"{c}_{f}" for c in CHANNELS for f in _TIME + _FREQ]


def _time_features(s):
    rms = np.sqrt(np.mean(s ** 2))
    peak = np.max(np.abs(s))
    return [rms, np.std(s), peak, np.ptp(s), stats.skew(s),
            stats.kurtosis(s), peak / (rms + 1e-12)]


def _freq_features(s, fs):
    f, pxx = signal.welch(s, fs=fs, nperseg=128, noverlap=64)
    total = pxx.sum() + 1e-12
    p = pxx / total
    dom = f[np.argmax(pxx)]
    centroid = np.sum(f * p)
    entropy = -np.sum(p * np.log2(p + 1e-12))
    bands = [pxx[(f >= lo) & (f < hi)].sum() / total
             for lo, hi in [(0, 50), (50, 100), (100, 150), (150, 200.1)]]
    return [dom, centroid, entropy] + bands


def window_features(w, fs=FS):
    """w: (N, 3) raw LSB array -> 1D feature vector."""
    w = np.asarray(w, dtype=float) / LSB_PER_G   # convert to g
    w = w - w.mean(axis=0)                       # remove gravity/DC offset
    mag = np.linalg.norm(w, axis=1)
    feats = []
    for s in (w[:, 0], w[:, 1], w[:, 2], mag):
        feats += _time_features(s) + _freq_features(s, fs)
    return np.array(feats)


def windowize(data, window=WINDOW, step=STEP):
    """Slide a window over (N, 3) data and yield feature vectors."""
    out = []
    for start in range(0, len(data) - window + 1, step):
        out.append(window_features(data[start:start + window]))
    return np.array(out)
