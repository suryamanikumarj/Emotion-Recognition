"""STAGE 3 · SEGMENTATION: cut the EEG by the stimulus timeline and label it"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from eeg_emotion.config import FS
from eeg_emotion.plots import plot_segmentation
from eeg_emotion.segmentation import find_nearest_indices, segment_by_events


def test_one_segment_per_event(events, segmented):
    assert segmented["segment_id"].nunique() == len(events)


def test_each_segment_carries_its_events_label(events, segmented):
    labels = segmented.groupby("segment_id")["emotion"].unique()
    for seg_id, ev in events.iterrows():
        assert list(labels[seg_id]) == [ev["emotion"]]


def test_segments_stay_inside_their_event_window(events, segmented):
    for seg_id, ev in events.iterrows():
        ts = segmented.loc[segmented["segment_id"] == seg_id, "Timestamp"]
        assert ts.min() >= ev["start"] - 1e-6
        assert ts.max() <= ev["end"] + 1e-6


def test_segment_lengths_match_event_durations(events, segmented):
    """10 s videos and 6 s relax phases at 128 Hz (endpoints inclusive)."""
    n = segmented.groupby("segment_id").size()
    expected = ((events["end"] - events["start"]) * FS).round().astype(int) + 1
    assert (abs(n.values - expected.values) <= 1).all()


def test_lead_in_before_first_stimulus_is_dropped(events, filtered_eeg, segmented):
    lead_in = filtered_eeg["Timestamp"] < events["start"].min()
    assert lead_in.sum() > 0
    assert segmented["Timestamp"].min() >= events["start"].min()


def test_nearest_index_lookup():
    ts = pd.Series(np.arange(0, 10, 0.5))           # 0.0, 0.5, ..., 9.5
    assert find_nearest_indices(ts, 1.2, 3.7) == (3, 7)     # 1.5 ... 3.5
    assert find_nearest_indices(ts, 2.0, 2.0) == (4, 4)     # exact hit


def test_event_outside_the_recording_raises():
    eeg = pd.DataFrame({"Timestamp": np.arange(0, 5, 0.5), "EEG.Cz": 0.0})
    late = pd.DataFrame({"Type": ["video"], "start": [100.0], "end": [110.0], "emotion": ["fear"]})
    with pytest.raises(ValueError):
        segment_by_events(late, eeg)


def test_save_segmentation_figure(events, filtered_eeg, figure_dir):
    if figure_dir is None:
        pytest.skip("run with --save-figures to write the figure")
    ax = plot_segmentation(filtered_eeg, events, "EEG.Oz")
    ax.figure.tight_layout()
    ax.figure.savefig(figure_dir / "stage3_segmentation.png", dpi=110)
    plt.close(ax.figure)
