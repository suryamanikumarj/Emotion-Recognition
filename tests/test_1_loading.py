"""STAGE 1 · LOADING: read the GUI session log and the Emotiv EEG export"""
import numpy as np

from eeg_emotion.config import EEG_CHANNELS, EMOTIONS
from eeg_emotion.io import find_participant_files


def test_finds_both_files_of_a_participant(participant_dir):
    session_file, eeg_file = find_participant_files(participant_dir)
    assert session_file.name.endswith("_user_session.csv")
    assert eeg_file.parent.name == "EEG_data" and eeg_file.name.startswith("EEG_data_EPOCFLEX_")


def test_session_log_keeps_only_video_and_relax_phases(events):
    assert set(events["Type"]) <= {"video", "relax"}
    assert len(events) == 8  # 4 emotion videos, each followed by a relax phase


def test_emotion_labels_are_clean(events):
    """The GUI writes emotions in quotes ("fear"); relax phases have no emotion."""
    assert set(events["emotion"]) == set(EMOTIONS)
    assert not any('"' in e for e in events["emotion"])
    assert (events.loc[events["Type"] == "relax", "emotion"] == "relax").all()


def test_event_times_are_converted_to_seconds(events, raw_eeg):
    assert (events["end"] > events["start"]).all()
    # GUI times (ms) and Emotiv timestamps (s) must land on the same clock
    assert raw_eeg["Timestamp"].min() <= events["start"].min()
    assert events["end"].max() <= raw_eeg["Timestamp"].max()


def test_eeg_loader_keeps_29_channels_and_drops_device_columns(raw_eeg):
    assert list(raw_eeg.columns) == ["Timestamp"] + EEG_CHANNELS
    assert not any(c.startswith(("CQ.", "EQ.", "Marker")) for c in raw_eeg.columns)


def test_eeg_timestamps_are_sorted_at_128_hz(raw_eeg):
    dt = np.diff(raw_eeg["Timestamp"].values)
    assert (dt > 0).all()
    assert np.isclose(np.median(dt), 1 / 128, atol=1e-4)
