"""Generates fake participants in the same file format as our recordings.

The real recordings can't be published, so tests, demo and the sample_data
folder use this instead. Each class gets its own rhythm pattern (e.g. strong
occipital alpha for relax, strong frontal beta for excitement/fear) and the
usual Emotiv artifacts are added: DC offset, slow drift, 50 Hz and blinks.
"""
from pathlib import Path

import numpy as np
import pandas as pd

from .config import EEG_CHANNELS, EMOTIONS, FS

#: Amplitudes (µV) of the rhythms per class: (theta 6 Hz, alpha 10 Hz, beta 20 Hz)
RHYTHMS = {
    "relax":      (2.0, 14.0, 2.0),
    "sadness":    (6.0, 9.0, 3.0),
    "happiness":  (3.0, 6.0, 7.0),
    "excitement": (2.0, 3.0, 11.0),
    "fear":       (7.0, 3.0, 9.0),
}
FRONTAL = {"EEG.Fp1", "EEG.Fp2", "EEG.F7", "EEG.F8", "EEG.F3", "EEG.F4", "EEG.Fz", "EEG.FC1", "EEG.FC2", "EEG.FC5", "EEG.FC6"}
POSTERIOR = {"EEG.O1", "EEG.O2", "EEG.Oz", "EEG.P3", "EEG.P4", "EEG.Pz", "EEG.P8", "EEG.CP1", "EEG.CP2", "EEG.CP5", "EEG.CP6"}
BLINK_WEIGHT = {"EEG.Fp1": 1.0, "EEG.Fp2": 1.0, "EEG.F7": 0.5, "EEG.F8": 0.5, "EEG.F3": 0.3, "EEG.F4": 0.3, "EEG.Fz": 0.3}

VIDEO_SECONDS = 10
RELAX_SECONDS = 6
LEAD_IN_SECONDS = 3


def _timeline(rng):
    """Shuffled emotion videos, each followed by a relax phase (as in the real experiment)."""
    videos = [e for e in EMOTIONS if e != "relax"]
    rng.shuffle(videos)
    t, rows = LEAD_IN_SECONDS, []
    for emotion in videos:
        rows.append(("video", t, t + VIDEO_SECONDS, emotion))
        t += VIDEO_SECONDS
        rows.append(("relax", t, t + RELAX_SECONDS, "relax"))
        t += RELAX_SECONDS
    return rows, t + 2  # 2 s tail after the last phase


def make_participant(seed=0, t0=1_700_000_000.0):
    """Returns (session_df, eeg_df, clean_eeg) for one synthetic participant.

    ``clean_eeg`` holds the same signal without artifacts; tests use it to
    check how well the filter recovers the brain signal.
    """
    rng = np.random.default_rng(seed)
    events, duration = _timeline(rng)
    n = int(duration * FS)
    t = np.arange(n) / FS

    label = np.full(n, "none", dtype=object)
    for _, start, end, emotion in events:
        label[int(start * FS):int(end * FS)] = emotion

    clean = np.zeros((n, len(EEG_CHANNELS)))
    noisy = np.zeros_like(clean)
    blink_times = np.cumsum(rng.uniform(2.5, 5.0, size=int(duration / 2.5) + 1))
    blinks = sum(np.exp(-0.5 * ((t - bt) / 0.08) ** 2) for bt in blink_times if bt < duration)

    for i, ch in enumerate(EEG_CHANNELS):
        w_alpha = 1.6 if ch in POSTERIOR else 0.7
        w_beta = 1.5 if ch in FRONTAL else 0.8
        sig = rng.normal(0, 3.0, n)                       # background activity
        for emotion, (th, al, be) in RHYTHMS.items():
            m = label == emotion
            if not m.any():
                continue
            ph = rng.uniform(0, 2 * np.pi, 3)
            sig[m] += (th * np.sin(2 * np.pi * 6 * t[m] + ph[0])
                       + w_alpha * al * np.sin(2 * np.pi * 10 * t[m] + ph[1])
                       + w_beta * be * np.sin(2 * np.pi * 20 * t[m] + ph[2]))
        clean[:, i] = sig

        dc = rng.uniform(-60, 60)
        drift = 40 * np.sin(2 * np.pi * rng.uniform(0.03, 0.15) * t + rng.uniform(0, 6)) \
            + np.cumsum(rng.normal(0, 0.3, n))
        hum = 12 * np.sin(2 * np.pi * 50 * t + rng.uniform(0, 6))
        blink = 180 * BLINK_WEIGHT.get(ch, 0.0) * blinks
        noisy[:, i] = sig + dc + drift + hum + blink

    timestamps = t0 + t
    eeg = pd.DataFrame(noisy, columns=EEG_CHANNELS)
    eeg.insert(0, "Timestamp", timestamps)
    eeg.insert(1, "OriginalTimestamp", timestamps + 0.013)
    eeg.insert(2, "EEG.Counter", np.arange(n) % 128)
    eeg.insert(3, "EEG.Interpolated", 0)
    eeg["EEG.RawCq"] = 0
    eeg["EEG.Battery"] = 100
    eeg["MarkerIndex"] = np.nan

    clean_df = pd.DataFrame(clean, columns=EEG_CHANNELS)
    clean_df.insert(0, "Timestamp", timestamps)

    session = pd.DataFrame([{
        "User ID": f"synthetic-{seed:04d}",
        "Started": int(round((t0 + start) * 1000)),
        "Ended": int(round((t0 + end) * 1000)),
        "Type": kind,
        "Video Path": f"videos/{emotion}_clip.mp4" if kind == "video" else "",
        "Emotion": f'"{emotion}"' if kind == "video" else "",
        "User Rating": int(rng.integers(3, 6)) if kind == "video" else "",
    } for kind, start, end, emotion in events])
    return session, eeg, clean_df


def write_participant(folder, seed=0, t0=1_700_000_000.0):
    """Writes one synthetic participant in the real folder layout and returns its paths."""
    folder = Path(folder)
    (folder / "EEG_data").mkdir(parents=True, exist_ok=True)
    session, eeg, _ = make_participant(seed, t0)

    session_file = folder / f"synthetic-{seed:04d}_user_session.csv"
    session.to_csv(session_file, index=False)

    eeg_file = folder / "EEG_data" / f"EEG_data_EPOCFLEX_SYNTH{seed:02d}.csv"
    meta = ("title:Synthetic sample,recordedDate:2024-01-01,sampling:eeg_128,"
            "headsetType:EPOCFLEX,note:generated by eeg_emotion.synthetic - not a real person\n")
    # Timestamps keep microseconds like a real Emotiv export; signals are rounded to keep files small
    for col in ("Timestamp", "OriginalTimestamp"):
        eeg[col] = eeg[col].map("{:.6f}".format)
    eeg = eeg.round(3)
    with open(eeg_file, "w", newline="") as f:
        f.write(meta)
        eeg.to_csv(f, index=False)
    return session_file, eeg_file


def write_dataset(root, n_participants=2):
    """Writes ``n_participants`` synthetic participants into ``root/participant_XX``."""
    root = Path(root)
    return [write_participant(root / f"participant_{i + 1:02d}", seed=i, t0=1_700_000_000.0 + 3600 * i)
            for i in range(n_participants)]
