"""Training and evaluation of CNN, LSTM, CNN-LSTM hybrid and their ensemble.

Three ways to split the data (--split):

random       windows are shuffled and split 80/20. This is what we did in the
             project. Neighbouring windows of the same video are almost the
             same, so this is too optimistic.
stimulus     whole videos / relax phases go either to training or to test.
participant  leave-one-participant-out: train on everybody else, test on one
             person, repeat for every person (cross-subject).
"""
import numpy as np
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix
from sklearn.model_selection import GroupShuffleSplit, LeaveOneGroupOut, train_test_split

from .config import EEG_CHANNELS
from .features import de_features

SPLITS = ("random", "stimulus", "participant")


def prepare_inputs(segmented, mode="de", channels=EEG_CHANNELS):
    """X, y for training. mode 'de' = DE features, 'raw' = every filtered sample."""
    if mode == "de":
        return de_features(segmented, channels)
    if mode == "raw":
        cols = [c for c in channels if c in segmented.columns]
        return segmented[cols].values, segmented["emotion"].values
    raise ValueError(f"unknown input mode: {mode}")


def make_splits(y, groups=None, participants=None, split="random", test_size=0.2, seed=42):
    """List of (train_idx, test_idx) for the chosen evaluation."""
    idx = np.arange(len(y))
    if split == "random":
        train, test = train_test_split(idx, test_size=test_size, random_state=seed, stratify=y)
        return [(train, test)]
    if split == "stimulus":
        if groups is None:
            raise ValueError("stimulus split needs the segment of every window")
        gss = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
        return list(gss.split(idx, y, groups))
    if split == "participant":
        if participants is None or len(set(participants)) < 2:
            raise ValueError("leave-one-participant-out needs at least two participants")
        return list(LeaveOneGroupOut().split(idx, y, participants))
    raise ValueError(f"split must be one of {SPLITS}")


def _build_models():
    from .models import create_cnn_model, create_hybrid_model, create_lstm_model

    as_sequence = lambda a: a.reshape(a.shape[0], a.shape[1], 1)   # (n, channels, 1)
    as_one_step = lambda a: a.reshape(a.shape[0], 1, a.shape[1])   # (n, 1, channels)
    return {
        "CNN": (create_cnn_model, as_sequence),
        "LSTM": (create_lstm_model, as_one_step),
        "Hybrid": (create_hybrid_model, as_sequence),
    }


def fit_and_score(X, y_idx, n_classes, train, test, epochs=20, batch_size=64, seed=42,
                  verbose=0, callback_factory=None):
    """Trains the three models on `train`, returns predicted class per model on `test`."""
    import tensorflow as tf

    tf.keras.utils.set_random_seed(seed)
    y_onehot = np.eye(n_classes)[y_idx]

    # scale with training statistics only, otherwise test information leaks in
    mean = X[train].mean(axis=0)
    std = X[train].std(axis=0) + 1e-8
    X_train = (X[train] - mean) / std
    X_test = (X[test] - mean) / std

    probs, histories = {}, {}
    for name, (build, reshape) in _build_models().items():
        model = build(reshape(X_train).shape[1:], n_classes)
        callbacks = [callback_factory(name)] if callback_factory else []
        hist = model.fit(reshape(X_train), y_onehot[train], epochs=epochs, batch_size=batch_size,
                         validation_split=0.1, verbose=verbose, callbacks=callbacks)
        probs[name] = model.predict(reshape(X_test), verbose=0)
        histories[name] = hist.history

    probs["Ensemble"] = np.mean(list(probs.values()), axis=0)   # soft voting
    return {name: p.argmax(axis=1) for name, p in probs.items()}, histories


def evaluate(X, y, groups=None, participants=None, split="random", epochs=20, batch_size=64,
             seed=42, verbose=0, callback_factory=None):
    """Runs the chosen evaluation and returns a dict with accuracy and confusion matrices.

    For leave-one-participant-out the predictions of all folds are pooled.
    """
    classes = sorted(set(y))
    y_idx = np.array([classes.index(v) for v in y])

    y_true, y_pred = [], {}
    for fold, (train, test) in enumerate(make_splits(y, groups, participants, split, seed=seed)):
        preds, _ = fit_and_score(X, y_idx, len(classes), train, test, epochs, batch_size,
                                 seed + fold, verbose, callback_factory)
        y_true.append(y_idx[test])
        for name, p in preds.items():
            y_pred.setdefault(name, []).append(p)

    y_true = np.concatenate(y_true)
    result = {"classes": classes, "split": split, "accuracy": {}, "balanced_accuracy": {}, "confusion": {}}
    for name, p in y_pred.items():
        p = np.concatenate(p)
        result["accuracy"][name] = accuracy_score(y_true, p)
        result["balanced_accuracy"][name] = balanced_accuracy_score(y_true, p)
        result["confusion"][name] = confusion_matrix(y_true, p, labels=range(len(classes)))
    return result
