"""Merges the segments of all participants into one table."""
from pathlib import Path

import pandas as pd


def stack_segments(segment_tables, participant_ids=None) -> pd.DataFrame:
    """Concatenates per-participant segment tables and adds a ``participant`` column."""
    frames = []
    for i, table in enumerate(segment_tables):
        if isinstance(table, (str, Path)):
            table = pd.read_csv(table)
        pid = participant_ids[i] if participant_ids else f"P{i + 1:02d}"
        frames.append(table.assign(participant=pid))
    return pd.concat(frames, ignore_index=True)


def class_distribution(stacked: pd.DataFrame) -> pd.Series:
    """Number of samples per emotion (used to check class balance)."""
    return stacked["emotion"].value_counts().sort_index()
