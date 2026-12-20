"""Differential entropy (DE) features on 1 s windows.

For a roughly Gaussian signal with variance s^2 the differential entropy is
0.5 * log(2*pi*e*s^2), so it is basically log band power. It is the standard
feature in EEG emotion work (SEED dataset etc.).

A window is only used if it lies completely inside one segment and is not
hit by a blink.
"""
import numpy as np

from .config import ARTIFACT_CHANNELS, ARTIFACT_PTP_UV, DE_WINDOW, EEG_CHANNELS
from .filtering import is_artifact


def differential_entropy(x):
    var = np.var(x)
    if var == 0:
        return 0.0
    return 0.5 * np.log(2 * np.pi * np.e * var)


def de_features(segmented, channels=EEG_CHANNELS, window=DE_WINDOW,
                reject_threshold=ARTIFACT_PTP_UV, reject_channels=ARTIFACT_CHANNELS,
                return_rejected=False, return_groups=False):
    """Computes DE per channel for every clean 1 s window.

    Returns X (n_windows x n_channels) and y (emotion per window).
    With return_groups=True also the segment key of each window, which the
    evaluation uses so that windows of one video never end up in both
    training and test set. Set reject_threshold=None to keep blink windows.
    """
    cols = [c for c in channels if c in segmented.columns]
    check = [c for c in reject_channels if c in segmented.columns]
    key = "segment_id" if "segment_id" in segmented.columns else "emotion"

    X, y, groups = [], [], []
    rejected = 0
    for seg_key, seg in segmented.groupby(key, sort=False):
        values = seg[cols].values
        blink_values = seg[check].values
        for start in range(0, len(seg) - window + 1, window):
            stop = start + window
            if reject_threshold is not None and check and is_artifact(blink_values[start:stop], reject_threshold):
                rejected += 1
                continue
            win = values[start:stop]
            X.append([differential_entropy(win[:, i]) for i in range(win.shape[1])])
            y.append(seg["emotion"].iloc[start])
            groups.append(seg_key)

    out = [np.array(X), np.array(y)]
    if return_rejected:
        out.append(rejected)
    if return_groups:
        out.append(np.array(groups))
    return tuple(out)
