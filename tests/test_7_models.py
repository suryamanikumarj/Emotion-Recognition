"""STAGE 7 · MODELS: CNN, LSTM and CNN-LSTM hybrid build and predict"""
import numpy as np
import pytest

tf = pytest.importorskip("tensorflow")

from eeg_emotion.models import create_cnn_model, create_hybrid_model, create_lstm_model  # noqa: E402

N_CHANNELS, N_CLASSES = 29, 5


@pytest.mark.parametrize("build, shape", [
    (create_cnn_model, (N_CHANNELS, 1)),
    (create_lstm_model, (1, N_CHANNELS)),
    (create_hybrid_model, (N_CHANNELS, 1)),
], ids=["CNN", "LSTM", "Hybrid"])
def test_model_outputs_a_probability_per_class(build, shape):
    model = build(shape, N_CLASSES)
    x = np.random.default_rng(0).normal(size=(8, *shape)).astype("float32")
    p = model.predict(x, verbose=0)
    assert p.shape == (8, N_CLASSES)
    assert np.allclose(p.sum(axis=1), 1.0, atol=1e-5)


def test_cnn_architecture():
    layers = [type(l).__name__ for l in create_cnn_model((N_CHANNELS, 1), N_CLASSES).layers]
    assert layers.count("Conv1D") == 3


def test_lstm_architecture():
    layers = [type(l).__name__ for l in create_lstm_model((1, N_CHANNELS), N_CLASSES).layers]
    assert layers.count("LSTM") == 4
