"""Live window that shows each step of the pipeline while it is running.

Used by `python -m eeg_emotion.pipeline --live` and `pytest --live`.
Without a display (e.g. on a server) the window is skipped.
"""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle
from scipy.signal import welch

from .config import ARTIFACT_CHANNELS, EEG_CHANNELS, EMOTIONS, FS
from .filtering import is_artifact
from .plots import COLORS

STEP_PAUSE = 0.02   # seconds between animation frames


class LiveView:
    def __init__(self, title="EEG emotion recognition - live pipeline"):
        plt.ion()
        self.fig = plt.figure(figsize=(13, 8.5))
        self.fig.canvas.manager.set_window_title(title) if self.fig.canvas.manager else None
        gs = self.fig.add_gridspec(3, 3, height_ratios=[1, 1, 1.05], hspace=0.55, wspace=0.3)
        self.ax_sig = self.fig.add_subplot(gs[0, :2])
        self.ax_psd = self.fig.add_subplot(gs[0, 2])
        self.ax_seg = self.fig.add_subplot(gs[1, :])
        self.ax_de = self.fig.add_subplot(gs[2, :2])
        self.ax_train = self.fig.add_subplot(gs[2, 2])
        for ax, txt in [(self.ax_sig, "1-2 · raw signal and filtering"), (self.ax_psd, "spectrum"),
                        (self.ax_seg, "3-4 · segmentation and 1 s windows"),
                        (self.ax_de, "5 · differential-entropy features"), (self.ax_train, "6 · training")]:
            ax.set_title(txt, fontsize=10, color="0.5")
            ax.set_xticks([]); ax.set_yticks([])
        self.status = self.fig.suptitle("starting ...", fontsize=13, weight="bold")
        self.interactive = plt.get_backend().lower() not in ("agg", "pdf", "svg", "ps", "cairo", "template")
        self._refresh()

    # ------------------------------------------------------------------ helpers
    def _refresh(self, pause=STEP_PAUSE):
        self.fig.canvas.draw_idle()
        if self.interactive:
            plt.pause(pause)
        else:
            self.fig.canvas.draw()

    def _stage(self, text):
        self.status.set_text(text)
        self._refresh()

    # ------------------------------------------------------------- stage 1 + 2
    def show_filtering(self, raw, filtered, channel="EEG.Fp1", psd_channel="EEG.O1", seconds=20, frames=40):
        self._stage("Step 1-2 · loading and filtering (bandpass 0.5-50 Hz + 50 Hz notch)")
        ax = self.ax_sig
        ax.cla()
        t = (raw["Timestamp"] - raw["Timestamp"].iloc[0]).values
        m = t <= seconds
        ax.plot(t[m], raw[channel].values[m], color="0.75", lw=0.6, label="raw")
        (line,) = ax.plot([], [], color="#2E86AB", lw=0.8, label="filtered")
        cursor = ax.axvline(0, color="#2E86AB", alpha=0.4)
        ax.set_xlim(0, seconds)
        ax.set_xlabel("Time (s)", fontsize=8); ax.set_ylabel(f"{channel} (µV)", fontsize=8)
        ax.set_title(f"1-2 · {channel}: raw vs filtered", fontsize=10)
        ax.legend(loc="upper right", fontsize=8)

        f_r, p_r = welch(raw[psd_channel].values, fs=FS, nperseg=512)
        f_f, p_f = welch(filtered[psd_channel].values, fs=FS, nperseg=512)
        self.ax_psd.cla()
        self.ax_psd.semilogy(f_r, p_r, color="0.6", lw=1, label="raw")
        (psd_line,) = self.ax_psd.semilogy(f_f, p_r, color="#2E86AB", lw=1.2, label="filtered")
        self.ax_psd.set_ylim(max(p_f.min(), 1e-6), p_r.max() * 3)
        self.ax_psd.set_title(f"spectrum {psd_channel}", fontsize=10)
        self.ax_psd.set_xlabel("Hz", fontsize=8)
        self.ax_psd.legend(fontsize=7)

        y_f = filtered[channel].values[m]
        n = m.sum()
        for k in range(1, frames + 1):
            j = int(n * k / frames)
            line.set_data(t[:j], y_f[:j])
            cursor.set_xdata([t[max(j - 1, 0)]] * 2)
            a = k / frames
            psd_line.set_ydata(np.exp((1 - a) * np.log(p_r) + a * np.log(p_f)))
            self._refresh()

    # ------------------------------------------------------------- stage 3 + 4
    def show_segmentation(self, events, filtered, channel="EEG.Oz"):
        self._stage("Step 3 · segmentation by the stimulus timeline")
        ax = self.ax_seg
        ax.cla()
        t0 = filtered["Timestamp"].iloc[0]
        t = (filtered["Timestamp"] - t0).values
        ax.plot(t[::2], filtered[channel].values[::2], color="0.35", lw=0.4)
        ax.set_xlim(0, t[-1])
        ax.set_xlabel("Time (s)", fontsize=8); ax.set_ylabel(f"{channel} (µV)", fontsize=8)
        ax.set_title("3 · segments labelled by emotion", fontsize=10)
        top = ax.get_ylim()[1]
        for ev in events.itertuples():
            c = COLORS.get(ev.emotion, "0.7")
            ax.axvspan(ev.start - t0, ev.end - t0, color=c, alpha=0.3)
            ax.text((ev.start + ev.end) / 2 - t0, top * 0.82, ev.emotion, ha="center", fontsize=8,
                    color=c, weight="bold")
            self._refresh(0.25)

    def show_windows(self, segmented, channels=ARTIFACT_CHANNELS):
        self._stage("Step 4 · 1 s windows: green kept, red rejected (eye blink)")
        ax = self.ax_seg
        ax.set_title("4 · 1 s windows (green kept, red = blink rejected)", fontsize=10)
        t0 = segmented["Timestamp"].iloc[0] if "Timestamp" in segmented else 0
        lo, hi = ax.get_ylim()
        kept = rejected = 0
        label = ax.text(1.0, 1.02, "", transform=ax.transAxes, ha="right", va="bottom", fontsize=10, weight="bold")
        cols = [c for c in channels if c in segmented.columns]
        for _, seg in segmented.groupby("segment_id", sort=False):
            for start in range(0, len(seg) - FS + 1, FS):
                w = seg.iloc[start:start + FS]
                bad = is_artifact(w[cols].values)
                kept, rejected = kept + (not bad), rejected + bad
                ax.add_patch(Rectangle((w["Timestamp"].iloc[0] - t0, lo), 1, (hi - lo) * 0.12,
                                       color="#E4572E" if bad else "#57A773", alpha=0.8, lw=0))
            label.set_text(f"kept {kept}   rejected {rejected}")
            self._refresh(0.1)

    # ------------------------------------------------------------------ stage 5
    def show_features(self, X, y, channels=EEG_CHANNELS):
        self._stage("Step 5 · differential entropy per channel and class")
        ax = self.ax_de
        ax.cla()
        classes = [c for c in EMOTIONS if c in set(y)]
        means = np.array([X[y == c].mean(axis=0) for c in classes])
        data = np.full_like(means, np.nan)
        im = ax.imshow(data, aspect="auto", cmap="viridis", vmin=means.min(), vmax=means.max())
        ax.set_yticks(range(len(classes)), classes, fontsize=8)
        ax.set_xticks(range(len(channels)), [c.replace("EEG.", "") for c in channels], rotation=90, fontsize=6)
        ax.set_title(f"5 · DE features: {X.shape[0]} windows x {X.shape[1]} channels", fontsize=10)
        for r in range(len(classes)):
            data[r] = means[r]
            im.set_data(data)
            self._refresh(0.3)

    # ------------------------------------------------------------------ stage 6
    def training_callback(self, model_name):
        """Keras callback that draws the validation accuracy of ``model_name`` after every epoch."""
        import tensorflow as tf

        view = self
        ax = self.ax_train
        if not getattr(self, "_train_ready", False):
            ax.cla()
            ax.set_xlabel("epoch", fontsize=8); ax.set_ylabel("validation accuracy", fontsize=8)
            ax.set_ylim(0, 1.05)
            ax.set_title("6 · training", fontsize=10)
            self._train_ready = True
        color = {"CNN": "#E4572E", "LSTM": "#2E86AB", "Hybrid": "#57A773"}.get(model_name, "0.3")
        (line,) = ax.plot([], [], color=color, lw=1.5, marker="o", ms=2, label=model_name)
        ax.legend(fontsize=7, loc="lower right")
        history = []

        class _Live(tf.keras.callbacks.Callback):
            def on_train_begin(self, logs=None):
                view._stage(f"Step 6 · training {model_name} ...")

            def on_epoch_end(self, epoch, logs=None):
                history.append((logs or {}).get("val_accuracy", np.nan))
                line.set_data(range(1, len(history) + 1), history)
                ax.set_xlim(0.5, max(len(history), self.params.get("epochs", 1)) + 0.5)
                view._refresh(0.001)

        return _Live()

    def show_results(self, accuracy):
        text = "   ".join(f"{k} {v:.0%}" for k, v in accuracy.items())
        self._stage(f"Done ✔   test accuracy:  {text}")

    def close(self, hold=True):
        """Keeps the window open until the user closes it (hold=True)."""
        if self.interactive and hold:
            plt.ioff()
            plt.show()
        plt.close(self.fig)
