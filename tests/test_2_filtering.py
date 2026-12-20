"""STAGE 2 · ARTIFACT REMOVAL: bandpass 0.5-50 Hz + 50 Hz notch, blink detection"""
import matplotlib.pyplot as plt
import numpy as np
import pytest

from eeg_emotion.config import FS
from eeg_emotion.filtering import band_power, bandpass, filter_eeg, is_artifact, notch
from eeg_emotion.plots import plot_filter_comparison

t = np.arange(0, 20, 1 / FS)


def sine(freq, amp=1.0):
    return amp * np.sin(2 * np.pi * freq * t)


@pytest.mark.parametrize("freq", [6, 10, 20, 30])
def test_keeps_brain_rhythms(freq):
    """Theta, alpha and beta must pass almost unchanged (>= 90 % of the power)."""
    x = sine(freq)
    assert band_power(bandpass(x), FS, freq - 1, freq + 1) / band_power(x, FS, freq - 1, freq + 1) > 0.9


def test_removes_dc_offset_and_slow_drift():
    x = sine(10) + 50.0 + sine(0.1, amp=40)  # alpha + offset + 0.1 Hz drift
    y = bandpass(x)
    assert abs(y.mean()) < 0.5
    assert band_power(y, FS, 0, 0.3) < band_power(x, FS, 0, 0.3) / 1000


def test_notch_removes_50_hz_power_line_hum():
    x = sine(10) + sine(50, amp=12)
    y = notch(bandpass(x))
    assert band_power(y, FS, 49, 51) < band_power(x, FS, 49, 51) / 100
    assert band_power(y, FS, 9, 11) / band_power(x, FS, 9, 11) > 0.9


def test_filter_is_zero_phase():
    """filtfilt must not shift the signal in time, or segments would drift off the stimuli."""
    x = sine(10)
    y = bandpass(x)
    lags = np.arange(-20, 21)
    corr = [np.dot(x[100:-100], np.roll(y, k)[100:-100]) for k in lags]
    assert lags[int(np.argmax(corr))] == 0


def test_recovers_the_clean_signal_on_a_posterior_channel(ground_truth, filtered_eeg):
    """O1 has no blinks: after filtering it should match the artifact-free ground truth."""
    clean = ground_truth[2]["EEG.O1"].values
    r = np.corrcoef(clean[FS:-FS], filtered_eeg["EEG.O1"].values[FS:-FS])[0, 1]
    assert r > 0.95


def test_blinks_survive_filtering_and_are_detected(raw_eeg, filtered_eeg):
    """Blinks (1-5 Hz) lie inside the EEG band, so they are caught by peak-to-peak rejection."""
    fp1 = filtered_eeg["EEG.Fp1"].values
    o1 = filtered_eeg["EEG.O1"].values
    windows = [slice(i, i + FS) for i in range(0, len(fp1) - FS, FS)]
    flagged_frontal = sum(is_artifact(fp1[w, None]) for w in windows)
    flagged_posterior = sum(is_artifact(o1[w, None]) for w in windows)
    assert flagged_frontal > 5          # blinks are found on Fp1 ...
    assert flagged_posterior == 0       # ... but clean posterior EEG is never flagged


def test_filter_eeg_only_touches_eeg_channels(raw_eeg, filtered_eeg, figure_dir):
    assert (filtered_eeg["Timestamp"] == raw_eeg["Timestamp"]).all()
    assert filtered_eeg.shape == raw_eeg.shape
    if figure_dir:
        fig = plot_filter_comparison(raw_eeg, filtered_eeg, "EEG.Fp1")
        fig.savefig(figure_dir / "stage2_filtering.png", dpi=110)
        plt.close(fig)


def test_filter_eeg_without_notch(raw_eeg):
    a = filter_eeg(raw_eeg, notch_freq=None)
    b = filter_eeg(raw_eeg)
    assert band_power(a["EEG.O1"].values, FS, 49, 51) > 10 * band_power(b["EEG.O1"].values, FS, 49, 51)
