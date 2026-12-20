"""Filtering and artifact handling.

- bandpass 0.5-50 Hz: removes DC offset and slow drift (< 0.5 Hz) and
  muscle noise above 50 Hz
- notch at 50 Hz: power line. The bandpass alone barely touches it because
  50 Hz is exactly the cut-off
- blinks are 1-5 Hz, i.e. inside the EEG band, so no filter can remove them.
  Instead windows with a too large peak-to-peak on the frontal channels are
  thrown away later (is_artifact)

Filters are applied forward and backward (filtfilt) so there is no phase shift
and the signal stays aligned with the stimulus times.
"""
import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt, iirnotch, sosfiltfilt

from .config import (ARTIFACT_CHANNELS, ARTIFACT_PTP_UV, BANDPASS_HIGH, BANDPASS_LOW,
                     EEG_CHANNELS, FILTER_ORDER, FS, NOTCH_FREQ, NOTCH_Q)


def butter_bandpass(lowcut=BANDPASS_LOW, highcut=BANDPASS_HIGH, fs=FS, order=FILTER_ORDER):
    """Butterworth bandpass as second-order sections (numerically stable)."""
    nyq = 0.5 * fs
    return butter(order, [lowcut / nyq, highcut / nyq], btype="band", output="sos")


def bandpass(signal, lowcut=BANDPASS_LOW, highcut=BANDPASS_HIGH, fs=FS, order=FILTER_ORDER):
    """Zero-phase bandpass of a 1-D array (or a 2-D array along axis 0)."""
    sos = butter_bandpass(lowcut, highcut, fs, order)
    return sosfiltfilt(sos, np.asarray(signal, dtype=float), axis=0)


def notch(signal, freq=NOTCH_FREQ, q=NOTCH_Q, fs=FS):
    """Zero-phase notch that removes a narrow band around ``freq`` (power-line hum)."""
    b, a = iirnotch(freq, q, fs)
    return filtfilt(b, a, np.asarray(signal, dtype=float), axis=0)


def filter_eeg(eeg: pd.DataFrame, channels=EEG_CHANNELS, notch_freq=NOTCH_FREQ, **bandpass_kwargs):
    """Returns a copy of the EEG table with every EEG channel bandpass (+ notch) filtered.

    Apply this to the *continuous* recording of one participant, before
    segmentation, so filter edge effects only occur at the recording's ends.
    """
    out = eeg.copy()
    cols = [c for c in channels if c in eeg.columns]
    data = bandpass(eeg[cols].values, **bandpass_kwargs)
    if notch_freq:
        data = notch(data, notch_freq, fs=bandpass_kwargs.get("fs", FS))
    out[cols] = data
    return out


def is_artifact(window: np.ndarray, threshold=ARTIFACT_PTP_UV) -> bool:
    """True if any column of the (samples x channels) window exceeds the peak-to-peak threshold."""
    return bool((np.ptp(window, axis=0) > threshold).any())


def band_power(signal, fs, f_low, f_high):
    """Mean spectral power of a signal in a frequency band (used for checks and plots)."""
    spectrum = np.abs(np.fft.rfft(signal)) ** 2
    freqs = np.fft.rfftfreq(len(signal), 1 / fs)
    band = (freqs >= f_low) & (freqs <= f_high)
    return spectrum[band].mean()

