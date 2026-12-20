"""Animated walk-through of the pipeline on the synthetic sample data.

    python demo/pipeline_demo.py            -> docs/assets/pipeline_demo.gif

Scenes
  1. Raw recording      noisy Emotiv EEG: offset, drift, blinks, 50 Hz hum
  2. Filtering          bandpass + notch sweep over the signal; spectrum cleans up
  3. Segmentation       stimulus timeline cuts the EEG into labelled segments
  4. Windows            1 s windows; blink-contaminated ones are rejected
  5. Features           differential entropy per channel and class
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.animation import FuncAnimation, PillowWriter  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402
from scipy.signal import welch  # noqa: E402

from eeg_emotion.config import EEG_CHANNELS, EMOTIONS, FS  # noqa: E402
from eeg_emotion.features import de_features  # noqa: E402
from eeg_emotion.filtering import filter_eeg, is_artifact  # noqa: E402
from eeg_emotion.io import find_participant_files, load_emotiv_eeg, load_session_events  # noqa: E402
from eeg_emotion.plots import COLORS  # noqa: E402
from eeg_emotion.segmentation import segment_by_events  # noqa: E402
from eeg_emotion.synthetic import write_participant  # noqa: E402

OUT = ROOT / "docs" / "assets" / "pipeline_demo.gif"
FPS = 5


def load_data():
    folder = ROOT / "sample_data" / "participant_01"
    if not folder.exists():
        write_participant(folder, seed=0)
    session_file, eeg_file = find_participant_files(folder)
    events = load_session_events(session_file)
    raw = load_emotiv_eeg(eeg_file)
    filt = filter_eeg(raw)
    seg = segment_by_events(events, filt)
    return events, raw, filt, seg


def main():
    events, raw, filt, seg = load_data()
    t = (raw["Timestamp"] - raw["Timestamp"].iloc[0]).values
    t0 = raw["Timestamp"].iloc[0]
    fp1_raw, fp1 = raw["EEG.Fp1"].values, filt["EEG.Fp1"].values
    oz = filt["EEG.Oz"].values
    f_r, p_r = welch(raw["EEG.O1"].values, fs=FS, nperseg=512)
    f_f, p_f = welch(filt["EEG.O1"].values, fs=FS, nperseg=512)
    X, y = de_features(seg)
    classes = [c for c in EMOTIONS if c in set(y)]
    de_means = np.array([X[y == c].mean(axis=0) for c in classes])

    # 1 s windows over the segments (for scene 4)
    windows = []
    for sid, s in seg.groupby("segment_id", sort=False):
        for start in range(0, len(s) - FS + 1, FS):
            w = s.iloc[start:start + FS]
            bad = is_artifact(w[["EEG.Fp1", "EEG.Fp2", "EEG.F7", "EEG.F8"]].values)
            windows.append((w["Timestamp"].iloc[0] - t0, bad))

    scenes = [("raw", 8), ("filter", 18), ("segment", len(events) + 6), ("windows", 14), ("features", 10)]
    frames = [(name, i, n) for name, n in scenes for i in range(n)]

    fig = plt.figure(figsize=(9, 4.6), dpi=80)

    def title(step, text, sub):
        fig.text(0.02, 0.95, f"Step {step}", fontsize=10, color="0.45", weight="bold")
        fig.text(0.02, 0.89, text, fontsize=14, weight="bold")
        fig.text(0.98, 0.95, sub, fontsize=9, color="0.45", ha="right")

    def draw(frame):
        name, i, n = frame
        fig.clf()
        p = min(1.0, (i + 1) / max(1, n - 4))   # progress, last frames hold

        if name == "raw":
            title(1, "Raw Emotiv recording", "offset · slow drift · eye blinks · 50 Hz hum")
            ax = fig.add_axes([0.07, 0.12, 0.9, 0.7])
            k = int(len(t) * p)
            ax.plot(t[:k:2], fp1_raw[:k:2], color="0.35", lw=0.5, label="Fp1 (frontal)")
            ax.plot(t[:k:2], raw["EEG.O1"].values[:k:2] - 150, color="0.6", lw=0.5, label="O1 (occipital), shifted")
            ax.set_xlim(0, t[-1]); ax.set_ylim(-320, 260)
            ax.set_xlabel("Time (s)"); ax.set_ylabel("µV"); ax.legend(loc="upper right", fontsize=8)

        elif name == "filter":
            title(2, "Artifact removal: bandpass 0.5–50 Hz + 50 Hz notch", "zero-phase filtfilt")
            ax = fig.add_axes([0.07, 0.12, 0.55, 0.7])
            m = t <= 20
            ax.plot(t[m], fp1_raw[m], color="0.75", lw=0.6, label="raw")
            k = int(m.sum() * p)
            ax.plot(t[:k], fp1[:k], color="#2E86AB", lw=0.7, label="filtered")
            ax.axvline(t[max(k - 1, 0)], color="#2E86AB", lw=1, alpha=0.5)
            ax.set_xlim(0, 20); ax.set_ylim(-150, 230)
            ax.set_xlabel("Time (s)"); ax.set_ylabel("Fp1 (µV)"); ax.legend(loc="upper right", fontsize=8)
            ax.text(0.01, 0.02, "drift + offset removed;\nblinks remain (in-band)", transform=ax.transAxes,
                    fontsize=8, color="0.3")
            ax2 = fig.add_axes([0.7, 0.12, 0.27, 0.7])
            ax2.semilogy(f_r, p_r, color="0.6", lw=1, label="raw")
            mix = np.exp((1 - p) * np.log(p_r) + p * np.log(p_f))
            ax2.semilogy(f_f, mix, color="#2E86AB", lw=1.3, label="filtered")
            ax2.axvspan(0.5, 50, color="#2E86AB", alpha=0.06)
            ax2.set_ylim(1e-6, p_r.max() * 3)
            ax2.set_xlabel("Hz"); ax2.set_title("Spectrum (O1)", fontsize=9); ax2.legend(fontsize=7)
            ax2.annotate("50 Hz", (50, p_r[np.argmin(abs(f_r - 50))]), (38, p_r.max() / 3),
                         fontsize=7, arrowprops=dict(arrowstyle="->", lw=0.6))

        elif name == "segment":
            title(3, "Segmentation by the stimulus timeline", "GUI log (ms) aligned with Emotiv timestamps (s)")
            ax = fig.add_axes([0.07, 0.12, 0.9, 0.62])
            ax.plot(t[::2], oz[::2], color="0.3", lw=0.4)
            for j, ev in enumerate(events.itertuples()):
                if j > i:
                    break
                c = COLORS[ev.emotion]
                ax.axvspan(ev.start - t0, ev.end - t0, color=c, alpha=0.3)
                ax.text((ev.start + ev.end) / 2 - t0, 36, ev.emotion, ha="center", fontsize=8, color=c, weight="bold")
            ax.set_xlim(0, t[-1]); ax.set_ylim(-40, 44)
            ax.set_xlabel("Time (s)"); ax.set_ylabel("Oz (µV)")

        elif name == "windows":
            title(4, "1 s windows · blink windows rejected", "peak-to-peak > 120 µV on Fp1/Fp2/F7/F8")
            ax = fig.add_axes([0.07, 0.12, 0.9, 0.62])
            ax.plot(t[::2], fp1[::2], color="0.3", lw=0.4)
            shown = windows[:int(len(windows) * p)]
            for start, bad in shown:
                ax.add_patch(Rectangle((start, -95), 1, 270, color="#E4572E" if bad else "#57A773",
                                       alpha=0.35 if bad else 0.18, lw=0))
            kept = sum(not b for _, b in shown)
            ax.text(0.99, 0.95, f"kept {kept}   rejected {len(shown) - kept}", transform=ax.transAxes,
                    ha="right", fontsize=10, weight="bold")
            ax.set_xlim(0, t[-1]); ax.set_ylim(-95, 175)
            ax.set_xlabel("Time (s)"); ax.set_ylabel("Fp1 (µV)")

        elif name == "features":
            title(5, "Differential entropy per channel and class", "h = ½ · log(2πe·σ²) per 1 s window")
            ax = fig.add_axes([0.12, 0.2, 0.8, 0.58])
            rows = max(1, int(len(classes) * p))
            data = np.full_like(de_means, np.nan)
            data[:rows] = de_means[:rows]
            ax.imshow(data, aspect="auto", cmap="viridis", vmin=de_means.min(), vmax=de_means.max())
            ax.set_yticks(range(len(classes)), classes, fontsize=9)
            ax.set_xticks(range(len(EEG_CHANNELS)), [c[4:] for c in EEG_CHANNELS], rotation=90, fontsize=7)
            ax.set_xlabel("→ inputs for the CNN, LSTM and CNN-LSTM hybrid", fontsize=9)

    anim = FuncAnimation(fig, draw, frames=frames, interval=1000 / FPS)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    anim.save(OUT, writer=PillowWriter(fps=FPS))
    print(f"saved {OUT.relative_to(ROOT)}  ({len(frames)} frames, {OUT.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
