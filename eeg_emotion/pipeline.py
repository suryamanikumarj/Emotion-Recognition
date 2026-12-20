"""Runs the complete pipeline on a data folder.

    python -m eeg_emotion.pipeline --data sample_data --out outputs

Steps: load -> filter -> segment -> stack -> DE features -> train/evaluate.
Everything is written to --out (stacked_data.csv, results.json, figures/).
"""
import argparse
import json
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from . import plots
from .config import EEG_CHANNELS
from .features import de_features
from .filtering import filter_eeg
from .io import find_participant_files, load_emotiv_eeg, load_session_events
from .segmentation import segment_by_events
from .stacking import class_distribution, stack_segments
from .train import SPLITS

try:
    from rich.console import Console
    console = Console()
except ImportError:  # rich is optional
    console = None


def log(msg):
    console.print(msg) if console else print(msg)


class Step:
    """Prints '[n/6] name ...' while a step runs and a check mark with the time when done."""

    def __init__(self, n, name):
        self.label = f"[{n}/6] {name}"
        self.info = ""

    def __enter__(self):
        self.start = time.time()
        self.spinner = console.status(f"[cyan]{self.label} ...") if console else None
        if self.spinner:
            self.spinner.__enter__()
        return self

    def __exit__(self, exc_type, *args):
        if self.spinner:
            self.spinner.__exit__(exc_type, *args)
        if exc_type is None:
            log(f"[green]✔[/green] {self.label} ({time.time() - self.start:.1f} s) {self.info}"
                if console else f"OK {self.label} ({time.time() - self.start:.1f} s) {self.info}")


def save(fig_or_ax, path):
    fig = getattr(fig_or_ax, "figure", fig_or_ax)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def find_participants(data_dir):
    return sorted(p for p in Path(data_dir).iterdir() if p.is_dir() and all(find_participant_files(p)))


def run(data_dir, out_dir, epochs=20, train=True, inputs="de", split="stimulus", live=False, hold=True):
    data_dir, out_dir = Path(data_dir), Path(out_dir)
    figs = out_dir / "figures"
    figs.mkdir(parents=True, exist_ok=True)

    view = None
    if live:
        from .live import LiveView
        view = LiveView()
        if not view.interactive:
            log("No display found, running without the live window.")
    else:
        plt.switch_backend("Agg")

    folders = find_participants(data_dir)
    if not folders:
        raise SystemExit(f"No participant folders found in {data_dir} (see README, 'Using your own data').")

    with Step(1, "Load raw files") as s:
        raw = {}
        for folder in folders:
            session_file, eeg_file = find_participant_files(folder)
            raw[folder.name] = (load_session_events(session_file), load_emotiv_eeg(eeg_file))
        s.info = f"{len(raw)} participants"
    first = next(iter(raw))

    with Step(2, "Filter (bandpass 0.5-50 Hz + 50 Hz notch)") as s:
        filtered = {pid: filter_eeg(eeg) for pid, (_, eeg) in raw.items()}
        save(plots.plot_filter_comparison(raw[first][1], filtered[first], "EEG.Fp1"), figs / "02_filtering.png")
        s.info = f"{len(EEG_CHANNELS)} channels"
    if view:
        view.show_filtering(raw[first][1], filtered[first])

    with Step(3, "Segment by stimulus") as s:
        segmented = {pid: segment_by_events(raw[pid][0], filtered[pid]) for pid in raw}
        save(plots.plot_segmentation(filtered[first], raw[first][0], "EEG.Oz"), figs / "03_segmentation.png")
        s.info = f"{sum(seg['segment_id'].nunique() for seg in segmented.values())} segments"
    if view:
        view.show_segmentation(raw[first][0], filtered[first])
        view.show_windows(segmented[first])

    with Step(4, "Stack participants") as s:
        stacked = stack_segments(list(segmented.values()), list(segmented.keys()))
        # segment ids restart at 0 for every person, so make them unique
        stacked["segment_id"] = stacked["participant"] + "_" + stacked["segment_id"].astype(str)
        stacked.to_csv(out_dir / "stacked_data.csv", index=False, float_format="%.3f")
        counts = class_distribution(stacked)
        save(plots.plot_class_distribution(counts), figs / "04_class_distribution.png")
        s.info = f"{len(stacked):,} samples"

    with Step(5, "Differential entropy features") as s:
        X, y, rejected, groups = de_features(stacked, return_rejected=True, return_groups=True)
        save(plots.plot_de_features(X, y, EEG_CHANNELS), figs / "05_de_features.png")
        s.info = f"{X.shape[0]} windows x {X.shape[1]} channels, {rejected} blink windows rejected"
    if view:
        view.show_features(X, y)

    results = {"participants": len(raw), "samples": len(stacked), "windows": int(X.shape[0]),
               "rejected_windows": int(rejected), "class_distribution": counts.to_dict()}

    if train:
        from .train import evaluate
        if inputs == "raw":
            cols = [c for c in EEG_CHANNELS if c in stacked.columns]
            X, y, groups = stacked[cols].values, stacked["emotion"].values, stacked["segment_id"].values
        participants = np.array([g.rsplit("_", 1)[0] for g in groups]) if split == "participant" else None
        with Step(6, f"Train and evaluate ({split} split, {epochs} epochs)") as s:
            res = evaluate(X, y, groups=groups, participants=participants, split=split, epochs=epochs,
                           batch_size=16 if inputs == "de" else 256,
                           callback_factory=view.training_callback if view else None)
            fig, axes = plt.subplots(1, 4, figsize=(18, 4.2))
            for ax, name in zip(axes, res["accuracy"]):
                plots.plot_confusion(res["confusion"][name], res["classes"],
                                     f"{name}: {res['accuracy'][name]:.0%}", ax=ax)
            save(fig, figs / "06_confusion_matrices.png")
            s.info = "  ".join(f"{k} {v:.0%}" for k, v in res["accuracy"].items())
        results.update(inputs=inputs, split=split,
                       test_accuracy={k: round(float(v), 4) for k, v in res["accuracy"].items()},
                       balanced_accuracy={k: round(float(v), 4) for k, v in res["balanced_accuracy"].items()})

    (out_dir / "results.json").write_text(json.dumps(results, indent=2))
    log(f"\nResults in {out_dir}/")

    if view:
        if "test_accuracy" in results:
            view.show_results(results["test_accuracy"])
        view.fig.savefig(figs / "live_view.png", dpi=110)
        if hold and view.interactive:
            log("Close the window to finish.")
        view.close(hold=hold)
    return results


def main():
    ap = argparse.ArgumentParser(description="EEG emotion recognition pipeline")
    ap.add_argument("--data", default="sample_data", help="folder with one sub-folder per participant")
    ap.add_argument("--out", default="outputs", help="output folder")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--inputs", choices=["de", "raw"], default="de", help="DE features or raw samples")
    ap.add_argument("--split", choices=SPLITS, default="stimulus",
                    help="random (as in the project), stimulus or participant (leave-one-out)")
    ap.add_argument("--no-train", action="store_true", help="stop after feature extraction")
    ap.add_argument("--live", action="store_true", help="show the live window while running")
    args = ap.parse_args()
    run(args.data, args.out, epochs=args.epochs, train=not args.no_train, inputs=args.inputs,
        split=args.split, live=args.live)


if __name__ == "__main__":
    main()
