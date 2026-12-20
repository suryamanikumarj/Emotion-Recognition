"""(Re)creates the synthetic sample dataset in this folder.

Usage:  python sample_data/generate_sample_data.py [n_participants]
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from eeg_emotion.synthetic import write_dataset  # noqa: E402

if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 2
    for session_file, eeg_file in write_dataset(Path(__file__).parent, n):
        print(f"wrote {session_file.parent.name}: {session_file.name}, EEG_data/{eeg_file.name}")
