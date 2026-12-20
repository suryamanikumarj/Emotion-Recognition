# The pipeline, stage by stage

This document explains *what* each stage does and *why*, for readers who are new to EEG.

## Background: what the headset measures

EEG electrodes on the scalp measure tiny voltage changes (microvolts, µV) caused by millions of neurons firing together. The signal is a mix of rhythms, each linked to different mental states:

| Rhythm | Frequency | Typical meaning |
|---|---|---|
| Delta | 1–4 Hz | deep sleep |
| Theta | 4–8 Hz | drowsiness, emotional processing |
| Alpha | 8–13 Hz | relaxed wakefulness, strongest at the back of the head (occipital) |
| Beta | 13–30 Hz | active thinking, arousal, stress |
| Gamma | 30–45 Hz | high-level processing |

Emotions change the balance between these rhythms and between brain regions. For example, relaxation increases occipital alpha, and arousal (excitement, fear) increases frontal beta. The classifier learns these patterns.

## Stage 1: Loading (`io.py`)

Two files per participant:

* **Session log** (`*_user_session.csv`) from the experiment GUI: one row per event with `Started` and `Ended` in milliseconds of Unix time, `Type` (`video`, `relax`, ...) and `Emotion` (written in quotes, e.g. `"fear"`). Only `video` and `relax` rows are kept. Relax rows get the label `relax`.
* **Emotiv export** (`EEG_data/EEG_data_EPOCFLEX_*.csv`): line 1 is metadata, line 2 the column names. Besides the 29 `EEG.*` channels it contains counters, contact-quality (`CQ.*`), signal-quality (`EQ.*`), battery and marker columns. These are dropped. `Timestamp` is in seconds of Unix time.

## Stage 2: Artifact removal (`filtering.py`)

| Artifact | Cause | Frequency | Remedy |
|---|---|---|---|
| DC offset, drift | electrode–skin contact, sweat | < 0.5 Hz | high-pass edge of the bandpass |
| EMG | jaw, neck and face muscles | > 30 Hz, mostly > 50 Hz | low-pass edge of the bandpass |
| Line noise | mains electricity | exactly 50 Hz | notch filter |
| Eye blinks | eyelid movement changes the electric field at the front of the head | 1–5 Hz | reject affected windows |

**Bandpass:** 4th-order Butterworth, 0.5–50 Hz, as second-order sections for numerical stability. Butterworth filters are maximally flat in the passband, so the EEG rhythms are not distorted.

**Notch:** a 50 Hz IIR notch with quality factor 30, which removes a band only about 1.7 Hz wide. It is needed because 50 Hz sits exactly at the bandpass edge, where the bandpass only halves the power.

**Zero phase:** both filters run forwards and then backwards (`sosfiltfilt`, `filtfilt`). The phase shifts cancel, so a peak stays at the same time. This matters because the next stage cuts the signal by timestamps.

**Why before segmentation:** every filter "rings" at the edges of the signal it is given. Filtering the continuous recording once means edge effects only appear at its start and end, not at every stimulus boundary.

**Blinks:** they are large (100–200 µV) and slow, with energy at the same frequencies as the brain rhythms, so no filter can remove them without also removing EEG. The pipeline therefore checks every 1 s window: if the peak-to-peak amplitude on the frontal channels (Fp1, Fp2, F7, F8) exceeds 120 µV, the window is dropped. ICA-based blink removal is a more advanced alternative, used in the follow-up motor movement project.

## Stage 3: Segmentation (`segmentation.py`)

The session log says, for example, "fear video from 1700000035000 ms to 1700000045000 ms". Converted to seconds, these times are matched with the EEG timestamps:

1. start index = first EEG sample with timestamp ≥ event start
2. end index = last EEG sample with timestamp ≤ event end
3. every sample in between gets `emotion = fear` and a `segment_id`

The lead-in before the first stimulus and any gaps between events are discarded. An event that lies completely outside the recording (e.g. the headset was stopped early) is skipped.

## Stage 4: Stacking (`stacking.py`)

All participants' segments are concatenated, with a `participant` column. The class distribution is checked: relax is the largest class because a relax phase follows every video.

## Stage 5: Features (`features.py`)

Each segment is split into non-overlapping 1 s windows (128 samples). A window never contains two different stimuli. For every window and channel the **differential entropy** is computed:

```
h = ½ · log(2 π e σ²)
```

This is the entropy of a Gaussian signal with variance σ². It is a compact measure of signal power on a log scale, robust and widely used in EEG emotion recognition (e.g. the SEED dataset literature). The result is a matrix of shape `(n_windows, 29)`.

Alternatively, `--inputs raw` uses every filtered EEG sample (29 values) directly as model input, as in the original 2024 experiments.

## Stage 6: Models (`models.py`, `train.py`)

* **1D-CNN:** slides small filters across the 29 channels to learn spatial patterns between neighbouring electrodes.
* **LSTM:** reads the 29 values as features of one time step. A stack of four LSTM layers with large dense layers learns non-linear combinations.
* **CNN-LSTM hybrid:** convolutional layers extract local patterns, and an LSTM layer combines them.
* **Ensemble:** averages the three softmax outputs. Different architectures make different mistakes, so averaging usually helps, and on the real data it gave the best result (85 %).

Features are standardised with mean and standard deviation from the **training** split only, so no information from the test set leaks into training.

## Evaluation

The pipeline has three ways to split the data (`--split`):

* **random:** windows are shuffled and split 80/20, as in the original project. Windows from the same video land in both sets, and they are very similar, so the accuracy is too high.
* **stimulus:** every video or relax phase goes completely to training or completely to test.
* **participant:** leave-one-participant-out. The model is trained on all people except one and tested on that one, once for every person. This is the hardest and most realistic setting.

Accuracy and balanced accuracy are both reported, because relax is the largest class.
