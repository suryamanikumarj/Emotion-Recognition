"""Settings for the whole pipeline. Change things here, not in the modules."""

# Emotiv EPOC Flex sampling rate (Hz)
FS = 128

# The 29 EEG electrodes of the Emotiv EPOC Flex, as named in Emotiv's CSV export
EEG_CHANNELS = [
    "EEG.Cz", "EEG.Fz", "EEG.Fp1", "EEG.F7", "EEG.F3", "EEG.FC1", "EEG.C3",
    "EEG.FC5", "EEG.FT9", "EEG.T7", "EEG.CP5", "EEG.CP1", "EEG.P3", "EEG.O1",
    "EEG.Pz", "EEG.Oz", "EEG.O2", "EEG.P8", "EEG.P4", "EEG.CP2", "EEG.CP6",
    "EEG.T8", "EEG.FT10", "EEG.FC6", "EEG.C4", "EEG.FC2", "EEG.F4", "EEG.F8", "EEG.Fp2",
]

# The five classes: four emotions induced by videos plus the neutral relax phase
EMOTIONS = ["excitement", "fear", "happiness", "sadness", "relax"]

# Bandpass used for artifact removal (Hz)
BANDPASS_LOW = 0.5
BANDPASS_HIGH = 50.0
FILTER_ORDER = 4

# Power-line notch (Hz); 50 Hz in Europe, 60 Hz in the Americas. None disables it.
NOTCH_FREQ = 50.0
NOTCH_Q = 30.0

# Artifact rejection: a 1 s window is dropped if any of these channels has a
# peak-to-peak amplitude above the threshold (eye blinks are largest frontally)
ARTIFACT_CHANNELS = ["EEG.Fp1", "EEG.Fp2", "EEG.F7", "EEG.F8"]
ARTIFACT_PTP_UV = 120.0

# Window length for differential-entropy features (samples): 1 s
DE_WINDOW = FS

# File-name patterns written by the experiment GUI and by Emotiv
SESSION_FILE_SUFFIX = "_user_session.csv"
EEG_FILE_PREFIX = "EEG_data_EPOCFLEX_"
EEG_SUBFOLDER = "EEG_data"
