"""Records EEG from an Emotiv EPOC Flex headset through the Emotiv Cortex API.

Subscribes to the EEG, device and EEG-quality streams, creates a record,
keeps recording until the experimenter presses `q` (or Ctrl+C), then
exports the record as CSV into Experiment_Data/<record_title>/.
This was called from the experiment GUI while participants watched the
emotion-eliciting video stimuli.

Credentials are read from environment variables, never stored in code:
    EMOTIV_CLIENT_ID, EMOTIV_CLIENT_SECRET

Requires `cortex.py`, the Cortex API wrapper from Emotiv's official
examples: https://github.com/Emotiv/cortex-example (python/cortex.py)
"""
import os
import threading  # noqa: F401  (used by marker-injection variant)
import time
from os.path import abspath

import keyboard

from cortex import Cortex


class EEGRecorder:

    def __init__(self, app_client_id, app_client_secret, **kwargs):
        self.c = Cortex(app_client_id, app_client_secret, debug_mode=True, **kwargs)
        self.c.bind(create_session_done=self.on_create_session_done)
        self.c.bind(new_data_labels=self.on_new_data_labels)
        self.c.bind(create_record_done=self.on_create_record_done)
        self.c.bind(stop_record_done=self.on_stop_record_done)
        self.c.bind(warn_cortex_stop_all_sub=self.on_warn_cortex_stop_all_sub)
        self.c.bind(export_record_done=self.on_export_record_done)
        self.c.bind(inform_error=self.on_inform_error)

    def start(self, streams=("eeg",), record_duration_s=3600, headset_id=""):
        self.streams = list(streams)
        self.record_duration_s = record_duration_s
        if headset_id:
            self.c.set_wanted_headset(headset_id)
        self.c.open()

    def sub(self, streams):
        self.c.sub_request(streams)

    def unsub(self, streams):
        self.c.unsub_request(streams)

    def create_record(self, record_title, **kwargs):
        self.c.create_record(record_title, **kwargs)

    def stop_record(self):
        self.c.stop_record()

    def export_record(self, folder, stream_types, fmt, record_ids, version, **kwargs):
        self.c.export_record(folder, stream_types, fmt, record_ids, version, **kwargs)

    def wait(self):
        """Keeps the session open until the experimenter stops it."""
        print("Start recording -------------------------")
        try:
            while True:
                if keyboard.is_pressed("q") or keyboard.is_pressed("ctrl+c"):
                    print("Recording stopped by user")
                    break
                time.sleep(0.05)
        except KeyboardInterrupt:
            pass
        print("End recording -------------------------")

    # ---- Cortex callbacks -------------------------------------------------
    def on_new_data_labels(self, *args, **kwargs):
        data = kwargs.get("data")
        print(f"{data['streamName']} labels are: {data['labels']}")

    def on_create_session_done(self, *args, **kwargs):
        self.sub(self.streams)
        self.create_record(self.record_title, description=self.record_description)

    def on_create_record_done(self, *args, **kwargs):
        data = kwargs.get("data")
        self.record_id = data["uuid"]
        print(f"Record created: id={self.record_id}, title={data['title']}, "
              f"start={data['startDatetime']}")
        self.wait()
        self.stop_record()

    def on_stop_record_done(self, *args, **kwargs):
        data = kwargs.get("data")
        print(f"Record stopped: id={data['uuid']}, start={data['startDatetime']}, "
              f"end={data['endDatetime']}")
        self.unsub(self.streams)
        # The headset must be disconnected before the record can be exported
        self.c.disconnect_headset()

    def on_warn_cortex_stop_all_sub(self, *args, **kwargs):
        # Cortex has closed the session; give it time before exporting
        time.sleep(20)
        self.export_record(self.record_export_folder, self.record_export_data_types,
                           self.record_export_format, [self.record_id],
                           self.record_export_version)

    def on_export_record_done(self, *args, **kwargs):
        print("Record exported:", kwargs.get("data"))
        self.c.close()

    def on_inform_error(self, *args, **kwargs):
        print(kwargs.get("error_data"))


def main(record_title="EEG_data"):
    client_id = os.environ["EMOTIV_CLIENT_ID"]
    client_secret = os.environ["EMOTIV_CLIENT_SECRET"]
    recorder = EEGRecorder(client_id, client_secret)

    recorder.record_title = record_title
    recorder.record_description = ""

    export_folder = os.path.join(abspath("./Experiment_Data"), record_title)
    os.makedirs(export_folder, exist_ok=True)
    recorder.record_export_folder = export_folder
    recorder.record_export_data_types = ["EEG"]
    recorder.record_export_format = "CSV"
    recorder.record_export_version = "V2"

    recorder.start(streams=["eeg", "dev", "eq"])
    print(f"Exporting record to {export_folder}")


if __name__ == "__main__":
    main()
