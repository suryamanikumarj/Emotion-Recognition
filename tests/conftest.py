"""Shared fixtures: one synthetic participant, pushed through the pipeline stage by stage.

Run all tests:            pytest
Also save stage figures:  pytest --save-figures      (written to tests/figures/)
Skip the slow ones:       pytest -m "not slow"
Watch it run:             pytest --live          (opens the live pipeline window)
"""
from pathlib import Path

import sys

import matplotlib
import pytest

if "--live" not in sys.argv:
    matplotlib.use("Agg")  # headless unless the live window was requested

from eeg_emotion.filtering import filter_eeg  # noqa: E402
from eeg_emotion.io import find_participant_files, load_emotiv_eeg, load_session_events  # noqa: E402
from eeg_emotion.segmentation import segment_by_events  # noqa: E402
from eeg_emotion.synthetic import make_participant, write_participant  # noqa: E402

FIG_DIR = Path(__file__).parent / "figures"


def pytest_addoption(parser):
    parser.addoption("--save-figures", action="store_true",
                     help="save a figure for each pipeline stage to tests/figures/")
    parser.addoption("--live", action="store_true",
                     help="end-to-end test opens the live window that animates every stage")


def pytest_configure(config):
    config.addinivalue_line("markers", "slow: trains neural networks (about a minute)")


# --- Stage banners -------------------------------------------------------------
# Prints a header whenever pytest moves on to the next pipeline stage, so the
# test run reads like the pipeline itself.
_state = {"config": None, "module": None}


def pytest_sessionstart(session):
    _state["config"] = session.config


def pytest_itemcollected(item):
    item.config.stash.setdefault(_docs_key, {})[item.nodeid.split("::")[0]] = item.module.__doc__


_docs_key = pytest.StashKey[dict]()


@pytest.hookimpl(tryfirst=True)
def pytest_runtest_logstart(nodeid, location):
    module = nodeid.split("::")[0]
    config = _state["config"]
    if module == _state["module"] or config is None:
        return
    _state["module"] = module
    doc = config.stash.get(_docs_key, {}).get(module)
    reporter = config.pluginmanager.get_plugin("terminalreporter")
    if reporter and doc:
        reporter.ensure_newline()
        reporter.write_sep("─", doc.strip().splitlines()[0], cyan=True, bold=True)


# --- Data fixtures ---------------------------------------------------------------
@pytest.fixture(scope="session")
def participant_dir(tmp_path_factory):
    """A synthetic participant written to disk in the real Emotiv/GUI file format."""
    folder = tmp_path_factory.mktemp("data") / "participant_01"
    write_participant(folder, seed=0)
    return folder


@pytest.fixture(scope="session")
def ground_truth():
    """(session, noisy_eeg, clean_eeg) straight from the generator, before any file I/O."""
    return make_participant(seed=0)


@pytest.fixture(scope="session")
def events(participant_dir):
    return load_session_events(find_participant_files(participant_dir)[0])


@pytest.fixture(scope="session")
def raw_eeg(participant_dir):
    return load_emotiv_eeg(find_participant_files(participant_dir)[1])


@pytest.fixture(scope="session")
def filtered_eeg(raw_eeg):
    return filter_eeg(raw_eeg)


@pytest.fixture(scope="session")
def segmented(events, filtered_eeg):
    return segment_by_events(events, filtered_eeg)


@pytest.fixture(scope="session")
def figure_dir(request):
    """Folder for stage figures, or None if --save-figures was not given."""
    if not request.config.getoption("--save-figures"):
        return None
    FIG_DIR.mkdir(exist_ok=True)
    return FIG_DIR
