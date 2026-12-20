"""Plots used by the pipeline, the tests and the demo."""
import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import welch

from .config import EMOTIONS, FS

COLORS = {"excitement": "#E4572E", "fear": "#7E4FA1", "happiness": "#F3A712",
          "sadness": "#2E86AB", "relax": "#57A773"}


def plot_segmentation(eeg, events, channel="EEG.Oz", ax=None):
    """Continuous recording with each stimulus segment shaded in its emotion colour."""
    ax = ax or plt.subplots(figsize=(12, 3.5))[1]
    t0 = eeg["Timestamp"].iloc[0]
    ax.plot(eeg["Timestamp"] - t0, eeg[channel], color="0.25", lw=0.5)
    for ev in events.itertuples():
        ax.axvspan(ev.start - t0, ev.end - t0, color=COLORS.get(ev.emotion, "0.8"), alpha=0.25)
        ax.text((ev.start + ev.end) / 2 - t0, 1.01, ev.emotion, transform=ax.get_xaxis_transform(),
                ha="center", va="bottom", fontsize=8, color=COLORS.get(ev.emotion, "0.3"))
    ax.set_xlabel("Time (s)")
    ax.set_ylabel(f"{channel} (µV)")
    ax.set_title("Segmentation: EEG cut by the stimulus timeline", pad=16)
    return ax


def plot_filter_comparison(raw, filtered, channel="EEG.Fp1", seconds=(0, 20), fs=FS):
    """Raw vs bandpass-filtered signal (time domain) and their power spectra."""
    fig, (ax_t, ax_f) = plt.subplots(1, 2, figsize=(13, 4), gridspec_kw={"width_ratios": [2, 1]})
    t = (raw["Timestamp"] - raw["Timestamp"].iloc[0]).values
    m = (t >= seconds[0]) & (t <= seconds[1])
    ax_t.plot(t[m], raw[channel].values[m], color="0.6", lw=0.7, label="raw")
    ax_t.plot(t[m], filtered[channel].values[m], color="#2E86AB", lw=0.8, label="filtered (0.5–50 Hz + 50 Hz notch)")
    ax_t.set_xlabel("Time (s)")
    ax_t.set_ylabel(f"{channel} (µV)")
    ax_t.legend(loc="upper right")
    ax_t.set_title("Filtering removes offset and drift; blinks stay (rejected later)")
    for sig, color, lbl in [(raw[channel], "0.6", "raw"), (filtered[channel], "#2E86AB", "filtered")]:
        f, p = welch(sig.values, fs=fs, nperseg=512)
        ax_f.semilogy(f, p, color=color, label=lbl)
    ax_f.axvspan(0.5, 50, color="#2E86AB", alpha=0.07)
    ax_f.set_xlabel("Frequency (Hz)")
    ax_f.set_ylabel("Power")
    ax_f.set_title("Spectrum: drift and 50 Hz hum removed")
    ax_f.legend()
    fig.tight_layout()
    return fig


def plot_class_distribution(counts, ax=None):
    ax = ax or plt.subplots(figsize=(6, 3.5))[1]
    ax.bar(counts.index, counts.values, color=[COLORS.get(c, "0.5") for c in counts.index])
    ax.set_ylabel("Samples")
    ax.set_title("Class distribution after stacking")
    return ax


def plot_de_features(X, y, channels, ax=None):
    """Mean differential entropy per channel for each class."""
    ax = ax or plt.subplots(figsize=(12, 3.5))[1]
    classes = [c for c in EMOTIONS if c in set(y)]
    means = np.array([X[y == c].mean(axis=0) for c in classes])
    im = ax.imshow(means, aspect="auto", cmap="viridis")
    ax.set_yticks(range(len(classes)), classes)
    ax.set_xticks(range(len(channels)), [c.replace("EEG.", "") for c in channels], rotation=90, fontsize=7)
    ax.set_title("Differential entropy per channel and class")
    plt.colorbar(im, ax=ax, label="DE")
    return ax


def plot_confusion(cm, classes, title, ax=None):
    ax = ax or plt.subplots(figsize=(4.5, 4))[1]
    ax.imshow(cm, cmap="Blues")
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, cm[i, j], ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set_xticks(range(len(classes)), classes, rotation=45, ha="right")
    ax.set_yticks(range(len(classes)), classes)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title)
    return ax
