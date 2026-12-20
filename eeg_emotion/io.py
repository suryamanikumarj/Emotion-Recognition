"""Reading the files of one participant.

Folder layout (as written by our experiment GUI and Emotiv PRO):

    <participant>/
        <user-id>_user_session.csv
        EEG_data/EEG_data_EPOCFLEX_<...>.csv
"""
from pathlib import Path

import pandas as pd

from .config import EEG_CHANNELS, EEG_FILE_PREFIX, EEG_SUBFOLDER, SESSION_FILE_SUFFIX


def find_participant_files(participant_dir):
    """Returns (session_file, eeg_file) for a participant folder; either may be None."""
    participant_dir = Path(participant_dir)
    session = next(iter(sorted(participant_dir.glob(f"*{SESSION_FILE_SUFFIX}"))), None)
    eeg = next(iter(sorted((participant_dir / EEG_SUBFOLDER).glob(f"{EEG_FILE_PREFIX}*.csv"))), None)
    return session, eeg


def load_session_events(session_file):
    """Reads the GUI session log and keeps the stimulus ('video') and 'relax' phases.

    Returns a DataFrame with columns ``Type, start, end, emotion`` where start/end
    are in seconds (Unix time) and relax phases are labelled ``relax``.
    """
    events = pd.read_csv(session_file)
    events = events[events["Type"].isin(["video", "relax"])].copy()
    events["start"] = events["Started"] / 1000.0  # ms -> s
    events["end"] = events["Ended"] / 1000.0
    events["emotion"] = [
        str(e).strip('"') if t == "video" else "relax"
        for t, e in zip(events["Type"], events["Emotion"])
    ]
    return events[["Type", "start", "end", "emotion"]].reset_index(drop=True)


def load_emotiv_eeg(eeg_file, channels=EEG_CHANNELS):
    """Reads an Emotiv CSV export (line 1 = metadata, line 2 = column names).

    Keeps ``Timestamp`` plus the EEG channels and drops quality/battery/marker columns.
    """
    eeg = pd.read_csv(eeg_file, header=1)
    keep = ["Timestamp"] + [c for c in channels if c in eeg.columns]
    eeg = eeg[keep].copy()
    eeg["Timestamp"] = pd.to_numeric(eeg["Timestamp"], errors="coerce")
    return eeg.dropna(subset=["Timestamp"]).sort_values("Timestamp").reset_index(drop=True)
