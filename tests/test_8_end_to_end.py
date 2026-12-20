"""STAGE 8 · END TO END: the whole pipeline on two synthetic participants"""
import json

import pytest

from eeg_emotion.synthetic import write_dataset


@pytest.fixture(scope="module")
def dataset(tmp_path_factory):
    root = tmp_path_factory.mktemp("dataset")
    write_dataset(root, n_participants=2)
    return root


def test_pipeline_without_training_writes_all_outputs(dataset, tmp_path):
    from eeg_emotion.pipeline import run
    results = run(dataset, tmp_path, train=False)
    assert results["participants"] == 2
    assert (tmp_path / "stacked_data.csv").exists()
    assert json.loads((tmp_path / "results.json").read_text())["windows"] > 0
    for fig in ["02_filtering", "03_segmentation", "04_class_distribution", "05_de_features"]:
        assert (tmp_path / "figures" / f"{fig}.png").exists()


@pytest.mark.slow
def test_pipeline_learns_the_emotions(dataset, tmp_path, request):
    """On synthetic data the classes are separable, so the ensemble must beat chance (20 %) clearly."""
    pytest.importorskip("tensorflow")
    from eeg_emotion.pipeline import run
    live = request.config.getoption("--live")
    results = run(dataset, tmp_path, epochs=30, live=live, hold=False)
    assert results["test_accuracy"]["Ensemble"] > 0.6
