"""STAGE 4 · STACKING: merge all participants into one dataset"""
from eeg_emotion.config import EMOTIONS
from eeg_emotion.stacking import class_distribution, stack_segments


def test_stacking_keeps_every_sample_and_tags_the_participant(segmented):
    stacked = stack_segments([segmented, segmented], ["P01", "P02"])
    assert len(stacked) == 2 * len(segmented)
    assert stacked["participant"].value_counts().to_dict() == {"P01": len(segmented), "P02": len(segmented)}


def test_class_distribution_covers_all_five_classes(segmented):
    counts = class_distribution(stack_segments([segmented]))
    assert set(counts.index) == set(EMOTIONS)
    # relax appears after every video, so it is the largest class: 4 x 6 s vs 1 x 10 s
    assert counts.idxmax() == "relax"


def test_default_participant_ids(segmented):
    stacked = stack_segments([segmented, segmented, segmented])
    assert sorted(stacked["participant"].unique()) == ["P01", "P02", "P03"]
