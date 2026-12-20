"""STAGE 5 · FEATURES: differential entropy per channel over 1 s windows"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from eeg_emotion.config import EEG_CHANNELS, FS
from eeg_emotion.features import de_features, differential_entropy
from eeg_emotion.plots import plot_de_features


def test_de_matches_the_gaussian_formula():
    sigma = 3.0
    x = np.random.default_rng(0).normal(0, sigma, 100_000)
    assert differential_entropy(x) == pytest.approx(0.5 * np.log(2 * np.pi * np.e * sigma ** 2), abs=0.01)


def test_de_grows_with_signal_power():
    rng = np.random.default_rng(1)
    values = [differential_entropy(rng.normal(0, s, 5000)) for s in (1, 2, 4, 8)]
    assert values == sorted(values)


def test_constant_signal_gives_zero():
    assert differential_entropy(np.ones(128)) == 0.0


def test_windows_never_cross_a_segment_boundary():
    """Two segments of 1.5 s each: only one full 1 s window fits in each."""
    n = int(1.5 * FS)
    df = pd.DataFrame({"EEG.Cz": np.r_[np.zeros(n), np.ones(n) * 5] + np.random.default_rng(2).normal(0, 1, 2 * n),
                       "segment_id": [0] * n + [1] * n,
                       "emotion": ["fear"] * n + ["relax"] * n})
    X, y = de_features(df, channels=["EEG.Cz"], reject_threshold=None)
    assert X.shape == (2, 1)
    assert list(y) == ["fear", "relax"]


def test_feature_matrix_shape(segmented):
    X, y = de_features(segmented, reject_threshold=None)
    expected = sum(len(s) // FS for _, s in segmented.groupby("segment_id"))
    assert X.shape == (expected, len(EEG_CHANNELS))
    assert len(y) == expected


def test_blink_windows_are_rejected(segmented):
    X_all, _ = de_features(segmented, reject_threshold=None)
    X, _, rejected = de_features(segmented, return_rejected=True)
    assert rejected > 0
    assert len(X) + rejected == len(X_all)


def test_relax_has_more_alpha_driven_entropy_than_excitement_on_occipital_channels(segmented, figure_dir):
    """Sanity check of the features: relaxed = strong occipital alpha (a classic EEG finding)."""
    X, y = de_features(segmented)
    oz = EEG_CHANNELS.index("EEG.Oz")
    assert X[y == "relax", oz].mean() > X[y == "excitement", oz].mean()
    if figure_dir:
        ax = plot_de_features(X, y, EEG_CHANNELS)
        ax.figure.tight_layout()
        ax.figure.savefig(figure_dir / "stage5_de_features.png", dpi=110)
        plt.close(ax.figure)
