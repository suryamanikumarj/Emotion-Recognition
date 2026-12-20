# EEG Emotion Recognition

Classifying five emotional states (excitement, fear, happiness, sadness, relax) from 29-channel EEG recorded with an Emotiv EPOC Flex, using a 1D-CNN, an LSTM, a CNN-LSTM hybrid and their ensemble.

Project group in the Signal and System Theory group, Paderborn University, summer semester 2024.

![Pipeline on the sample data](docs/assets/pipeline_demo.gif)

## Contents

- [Background](#background)
- [Installation](#installation)
- [Quick start](#quick-start)
- [Using your own data](#using-your-own-data)
- [Pipeline](#pipeline)
- [Evaluation](#evaluation)
- [Results](#results)
- [Tests](#tests)
- [Repository layout](#repository-layout)
- [Recording new data](#recording-new-data)
- [Credits](#credits)

## Background

Participants watched short video clips selected to induce excitement, fear, happiness or sadness. After every clip there was a relax phase, which we used as the neutral fifth class. During the whole session EEG was recorded with an Emotiv EPOC Flex (29 electrodes, 128 Hz), and our experiment GUI logged when each clip started and ended. So for every participant there are two files: the EEG export and the session log. Everything in this repository starts from these two files.

## Installation

Python 3.10 or newer.

```bash
git clone <repository-url> eeg-emotion-recognition
cd eeg-emotion-recognition

python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

TensorFlow is only needed for training. Loading, filtering, segmentation and features work without it.

## Quick start

The repository includes two synthetic participants in `sample_data/`, so everything runs right after cloning:

```bash
python -m eeg_emotion.pipeline                # full pipeline on sample_data/, results in outputs/
python -m eeg_emotion.pipeline --live         # same, with a window that shows every step while it runs
pytest                                         # test suite
```

Output of a run:

```
✔ [1/6] Load raw files (0.1 s) 2 participants
✔ [2/6] Filter (bandpass 0.5-50 Hz + 50 Hz notch) (0.4 s) 29 channels
✔ [3/6] Segment by stimulus (0.2 s) 16 segments
✔ [4/6] Stack participants (0.6 s) 16,400 samples
✔ [5/6] Differential entropy features (0.3 s) 91 windows x 29 channels, 37 blink windows rejected
✔ [6/6] Train and evaluate (stimulus split, 20 epochs) (23.3 s) CNN 100%  LSTM 100%  Hybrid 100%  Ensemble 100%

Results in outputs/
```

The synthetic classes are easy to separate on purpose, so 100 % here only means that the pipeline works. Real results are under [Results](#results).

Command-line options:

| Option | Default | Meaning |
|---|---|---|
| `--data` | `sample_data` | folder with one sub-folder per participant |
| `--out` | `outputs` | where results and figures are written |
| `--split` | `stimulus` | `random`, `stimulus` or `participant`, see [Evaluation](#evaluation) |
| `--inputs` | `de` | `de` = differential entropy features, `raw` = every filtered sample (both variants were used in the project) |
| `--epochs` | `20` | training epochs per model |
| `--no-train` | | stop after feature extraction |
| `--live` | | show the live window (needs a display) |

What ends up in `outputs/`:

```
outputs/
├── stacked_data.csv              filtered and segmented EEG of all participants
├── results.json                  accuracy, balanced accuracy, class counts, rejected windows
└── figures/
    ├── 02_filtering.png          raw vs. filtered signal and spectrum
    ├── 03_segmentation.png       recording with the stimulus segments
    ├── 04_class_distribution.png
    ├── 05_de_features.png        mean DE per channel and class
    └── 06_confusion_matrices.png
```

## Using your own data

Put one folder per participant into a data folder. The names of the participant folders don't matter, but the files inside must look like this:

```
my_data/
├── participant_01/
│   ├── <anything>_user_session.csv
│   └── EEG_data/
│       └── EEG_data_EPOCFLEX_<anything>.csv
├── participant_02/
│   └── ...
```

Then run:

```bash
python -m eeg_emotion.pipeline --data my_data --out my_results
```

**Session log** (`*_user_session.csv`), as written by our GUI:

| Column | Example | Used for |
|---|---|---|
| `Started`, `Ended` | `1725452468000` | event start and end in ms (Unix time) |
| `Type` | `video`, `relax` | only these two types are used, other rows are ignored |
| `Emotion` | `"fear"` | label of a video; quotes are removed, relax rows get `relax` |

`User ID`, `Video Path` and `User Rating` can be present but are not used.

**EEG file** (`EEG_data/EEG_data_EPOCFLEX_*.csv`): the CSV export of Emotiv PRO. Line 1 is Emotiv's metadata line, line 2 the column names. The pipeline needs `Timestamp` (Unix time in seconds) and the `EEG.*` channels listed in [`config.py`](eeg_emotion/config.py). All other columns (`CQ.*`, `EQ.*`, markers, battery) are ignored.

Both files must use the same clock, because segmentation matches the GUI times with the EEG timestamps.

**Other headsets or settings:** sampling rate, channel names, classes, filter settings and the blink threshold are all in [`eeg_emotion/config.py`](eeg_emotion/config.py). For a different headset, change `FS` and `EEG_CHANNELS` there. For 60 Hz power lines (America), set `NOTCH_FREQ = 60.0`.

The real recordings of our study are not part of this repository; they are personal data of the participants. The `.gitignore` blocks all CSV files except the sample data, so recordings can't be committed by accident.

## Pipeline

```
EEG export ──┐
             ├─► 1 load ─► 2 filter ─► 3 segment ─► 4 stack ─► 5 features ─► 6 train / evaluate
session log ─┘
```

| Step | Code | What happens |
|---|---|---|
| 1 Load | [`io.py`](eeg_emotion/io.py) | read the session log (ms → s, clean labels) and the Emotiv export (29 channels) |
| 2 Filter | [`filtering.py`](eeg_emotion/filtering.py) | bandpass 0.5–50 Hz and 50 Hz notch on the continuous recording |
| 3 Segment | [`segmentation.py`](eeg_emotion/segmentation.py) | cut out every video and relax phase and label the samples |
| 4 Stack | [`stacking.py`](eeg_emotion/stacking.py) | put all participants into one table |
| 5 Features | [`features.py`](eeg_emotion/features.py) | differential entropy per channel on 1 s windows, blink windows dropped |
| 6 Train | [`train.py`](eeg_emotion/train.py), [`models.py`](eeg_emotion/models.py) | CNN, LSTM, hybrid, ensemble; evaluation with the chosen split |

Every step can also be used on its own:

```python
from eeg_emotion.io import find_participant_files, load_session_events, load_emotiv_eeg
from eeg_emotion.filtering import filter_eeg
from eeg_emotion.segmentation import segment_by_events
from eeg_emotion.features import de_features

session_file, eeg_file = find_participant_files("sample_data/participant_01")
events = load_session_events(session_file)
eeg = filter_eeg(load_emotiv_eeg(eeg_file))
segments = segment_by_events(events, eeg)
X, y = de_features(segments)          # X: (windows, 29), y: emotion per window
```

A longer explanation of every step, written for people new to EEG, is in [docs/pipeline.md](docs/pipeline.md).

### Artifact removal

| Artifact | Frequency | Handling |
|---|---|---|
| DC offset, slow drift (sweat, electrode contact) | < 0.5 Hz | bandpass |
| Muscle activity | > 50 Hz | bandpass |
| Power line | 50 Hz | notch filter |
| Eye blinks | 1–5 Hz | window rejection: > 120 µV peak-to-peak on Fp1, Fp2, F7 or F8 |

All filters run forward and backward (`filtfilt`), so the signal is not shifted in time. The filter is applied to the whole recording before segmentation, so filter edge effects only appear at the very beginning and end.

![Filtering](docs/assets/02_filtering.png)

The bandpass removes the offset and the drift, but the blink peaks are still there afterwards. They lie in the same frequency range as the EEG itself, which is why they are handled by rejecting windows and not by filtering.

### Segmentation

![Segmentation](docs/assets/03_segmentation.png)

### Features

Differential entropy, `0.5 · log(2πe·σ²)`, per channel and 1 s window. Windows never cross the border between two segments.

![DE features](docs/assets/05_de_features.png)

### Models

| Model | Layers | Input |
|---|---|---|
| 1D-CNN | Conv1D 64 → 128 → 256 (kernel 3, max pooling, dropout 0.25), Dense 128 → 64 | (29, 1) |
| LSTM | LSTM 128 → 256 → 256 → 256 (dropout 0.3), Dense 512 → 256 → 64 | (1, 29) |
| CNN-LSTM hybrid | Conv1D 64 → 128, LSTM 64, Dense 128 → 64 | (29, 1) |
| Ensemble | average of the three softmax outputs | |

Adam optimiser, categorical cross-entropy. Features are standardised with the mean and standard deviation of the training set only.

## Evaluation

How the data is split into training and test set has a big influence on the accuracy, so the pipeline supports three options:

| `--split` | Training / test | What the number means |
|---|---|---|
| `random` | windows shuffled, 80 / 20 | what we did in the project; too optimistic, see below |
| `stimulus` (default) | whole videos go to either training or test | can the model recognise the emotion in a video it has not seen? |
| `participant` | leave-one-participant-out | can the model recognise emotions of a person it has never seen? |

With `random`, windows from the same video end up in both training and test. Neighbouring windows are very similar, so the model can partly recognise the recording instead of the emotion. `stimulus` and `participant` avoid this, and the test suite checks that they really never put the same video or person on both sides.

Besides accuracy, `results.json` also contains balanced accuracy, because relax is the largest class (one relax phase after every video).

## Results

In the project we trained every model twice: on raw EEG samples and on differential-entropy features. Results on our real recordings with the random split, 5 classes, chance level 20 %:

| Model | Raw EEG samples | DE features |
|---|---|---|
| 1D-CNN | 77.8 % | 69.9 % |
| LSTM | 80.7 % | 57.1 % |
| CNN-LSTM hybrid | 73.8 % | 72.8 % |
| **Ensemble** | **85.2 %** | 72.4 % |

In the project, the raw variant used unfiltered samples. In this repository both variants use the filtered signal (`--inputs raw` or `--inputs de`).

The raw-data numbers are higher, but they are also the least reliable. Every sample is one example, so with a random split, samples only 8 ms apart end up in training and test. The DE windows are 1 s long and far fewer, which makes that variant more realistic. All numbers are subject-dependent and come from the random split, so they overestimate how well the models generalise. With `--split stimulus` or `--split participant`, accuracy on real data will be lower.

Other points I would change in a next version:

- The LSTM gets one time step with 29 features, so it doesn't actually model time. Feeding it sequences, for example 1 s × 29 channels, would make more sense.
- The CNN convolves over the channels in list order, and neighbours in that list are not necessarily neighbours on the head. Sorting channels by position or using 2D electrode maps would fix that.
- Only 6 participants, so the cross-subject results have a high variance.

## Tests

```bash
pytest                     # all tests, about 45 s
pytest -m "not slow"       # without the end-to-end training
pytest --save-figures      # also saves one figure per step to tests/figures/
pytest --live              # opens the live window during the end-to-end test
```

The tests run on synthetic data and are grouped by pipeline step:

| File | Checks |
|---|---|
| `test_1_loading.py` | files found, labels cleaned, ms → s, 29 channels kept, 128 Hz |
| `test_2_filtering.py` | brain rhythms kept, drift and 50 Hz removed, no phase shift, clean signal recovered, blinks detected |
| `test_3_segmentation.py` | one segment per event, right labels and lengths, events outside the recording skipped |
| `test_4_stacking.py` | no samples lost, participant ids, all classes present |
| `test_5_features.py` | DE formula, windows inside segments, blink windows rejected |
| `test_6_evaluation_splits.py` | random split mixes videos, stimulus and participant splits don't |
| `test_7_models.py` | model outputs and architecture |
| `test_8_end_to_end.py` | whole pipeline; ensemble clearly above chance |

The tests also run in CI on every push (`.gitlab-ci.yml` for GitLab, `.github/workflows/tests.yml` for GitHub).

## Repository layout

```
eeg_emotion/                 the pipeline
    config.py                sampling rate, channels, classes, filter settings
    io.py                    reading session log and Emotiv export
    filtering.py             bandpass, notch, blink detection
    segmentation.py          cutting the EEG by stimulus
    stacking.py              merging participants
    features.py              differential entropy
    models.py                CNN, LSTM, hybrid
    train.py                 training, ensemble, evaluation splits
    pipeline.py              command-line entry point
    plots.py                 figures
    live.py                  live window
    synthetic.py             synthetic data in our file format
recording/eeg_recorder.py    recording with the Emotiv Cortex API
sample_data/                 two synthetic participants + generator script
tests/                       tests, one file per pipeline step
demo/pipeline_demo.py        creates the GIF at the top
docs/pipeline.md             detailed description of every step
```

To create more or different synthetic participants:

```bash
python sample_data/generate_sample_data.py 5      # 5 participants
```

## Recording new data

[`recording/eeg_recorder.py`](recording/eeg_recorder.py) records EEG through the Emotiv Cortex API. It subscribes to the EEG, device and EEG-quality streams, records until you press `q`, and exports the record as CSV into `Experiment_Data/<record title>/`.

You need the Emotiv Launcher with an Emotiv PRO licence, your own Cortex app credentials, and `cortex.py` from [Emotiv's examples](https://github.com/Emotiv/cortex-example) next to the script.

```bash
pip install -r requirements-recording.txt
export EMOTIV_CLIENT_ID=<your client id>
export EMOTIV_CLIENT_SECRET=<your client secret>
python recording/eeg_recorder.py
```

The credentials are read from environment variables only. Don't put them into the code.

## Credits

Team project of seven students in the Signal and System Theory group at Paderborn University (Prof. Dr. Peter Schreier), supervised by Dr.-Ing. Tanuj Hasija and Dr.-Ing. Mohammad Soleymani. The wristband data, the experiment GUI and the classical classifiers (SVM, kNN, DNN, PCA/LDA) were done by other team members and are not part of this repository.

My part was the EEG side: recording via the Cortex API, segmentation, stacking and filtering, the DE features, and the CNN, LSTM, hybrid and ensemble models. In 2026 I cleaned up the code for publication: I restructured it into a package, added the notch filter, blink rejection, the leak-free evaluation splits, the synthetic data, the tests and the live view, and fixed a segmentation bug where events outside the recording produced a one-sample segment.

Surya Mani Kumar Jakka
