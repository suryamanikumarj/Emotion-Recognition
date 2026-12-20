"""STAGE 6 · EVALUATION: train/test splits that do not leak"""
import numpy as np
import pytest

from eeg_emotion.features import de_features
from eeg_emotion.stacking import stack_segments
from eeg_emotion.train import make_splits


@pytest.fixture(scope="module")
def two_people(segmented):
    stacked = stack_segments([segmented, segmented], ["P01", "P02"])
    stacked["segment_id"] = stacked["participant"] + "_" + stacked["segment_id"].astype(str)
    X, y, groups = de_features(stacked, return_groups=True)
    participants = np.array([g.rsplit("_", 1)[0] for g in groups])
    return X, y, groups, participants


def test_random_split_mixes_windows_of_the_same_video(two_people):
    """This is the problem of the original evaluation: the same video is in train and test."""
    _, y, groups, _ = two_people
    (train, test), = make_splits(y, groups, split="random")
    assert set(groups[train]) & set(groups[test])


def test_stimulus_split_keeps_each_video_on_one_side(two_people):
    _, y, groups, _ = two_people
    (train, test), = make_splits(y, groups, split="stimulus")
    assert not set(groups[train]) & set(groups[test])
    assert len(train) + len(test) == len(y)


def test_leave_one_participant_out(two_people):
    _, y, groups, participants = two_people
    folds = make_splits(y, groups, participants, split="participant")
    assert len(folds) == 2
    for train, test in folds:
        assert len(set(participants[test])) == 1
        assert not set(participants[train]) & set(participants[test])


def test_participant_split_needs_two_people(two_people):
    _, y, groups, participants = two_people
    with pytest.raises(ValueError):
        make_splits(y, groups, np.full(len(y), "P01"), split="participant")
