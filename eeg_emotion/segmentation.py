"""Cuts the continuous EEG into one segment per video / relax phase.

The GUI log has start and end of every event in ms, the Emotiv export has a
timestamp in s for every sample. For each event we take the first sample
after the start and the last sample before the end.
"""
import pandas as pd


def find_nearest_indices(timestamps: pd.Series, start: float, end: float):
    """Index of the first sample >= start and the last sample <= end.

    If no sample lies inside, falls back to the sample closest to that time.
    """
    after_start = timestamps[timestamps >= start]
    start_idx = after_start.idxmin() if not after_start.empty else (timestamps - start).abs().idxmin()
    before_end = timestamps[timestamps <= end]
    end_idx = before_end.idxmax() if not before_end.empty else (timestamps - end).abs().idxmin()
    return start_idx, end_idx


def segment_by_events(events: pd.DataFrame, eeg: pd.DataFrame) -> pd.DataFrame:
    """Returns the EEG samples that fall inside any event, with columns

    ``segment_id`` (0, 1, 2, ... in event order) and ``emotion`` added.
    """
    segments = []
    first, last = eeg["Timestamp"].iloc[0], eeg["Timestamp"].iloc[-1]
    for seg_id, event in enumerate(events.itertuples(index=False)):
        if event.start > last or event.end < first:
            # Event lies completely outside the recording (e.g. headset was stopped early).
            # Without this check the nearest-sample fallback would return a bogus 1-sample segment.
            continue
        start_idx, end_idx = find_nearest_indices(eeg["Timestamp"], event.start, event.end)
        if end_idx < start_idx:
            continue
        seg = eeg.loc[start_idx:end_idx].copy()
        seg["segment_id"] = seg_id
        seg["emotion"] = event.emotion
        segments.append(seg)
    if not segments:
        raise ValueError("No event overlaps the EEG recording - check the clocks of both files.")
    return pd.concat(segments, ignore_index=True)
