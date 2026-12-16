import json
import threading
from queue import Queue

import cv2


class MP4Writer:
    """Writes the `<name>.mp4` and `<name>_timestamps.json` pair that `MP4Reader` plays back.

    Encoding a frame takes longer than reading one, so it happens in a background thread to not slow down robot control.
    """

    # One frame is recorded per control step, so this matches `RobotEnv.control_hz`. It only affects playback speed in
    # a video player: the exact time of each frame is in the timestamps file.
    playback_fps = 15

    # If encoding falls this far behind, `write` waits for it: no frame is dropped, and memory use stays bounded
    max_pending_frames = 60

    def __init__(self, filepath, resolution):
        assert filepath.endswith(".mp4")
        self._timestamp_filepath = filepath[:-4] + "_timestamps.json"
        self._timestamps = []
        self._video = cv2.VideoWriter(filepath, cv2.VideoWriter_fourcc(*"mp4v"), self.playback_fps, resolution)
        if not self._video.isOpened():
            raise RuntimeError(f"Could not open {filepath} for writing")

        self._encoding_error = None
        self._pending_frames = Queue(maxsize=self.max_pending_frames)
        self._encoder = threading.Thread(target=self._encode_pending_frames, daemon=True)
        self._encoder.start()

    def write(self, bgra_image, timestamp):
        self._raise_encoding_error()
        # Converting here also copies the image, so the caller is free to modify it afterwards
        self._pending_frames.put(cv2.cvtColor(bgra_image, cv2.COLOR_BGRA2BGR))
        self._timestamps.append(timestamp)

    def _encode_pending_frames(self):
        while True:
            frame = self._pending_frames.get()
            if frame is None:
                return
            try:
                self._video.write(frame)
            except Exception as error:  # Keep emptying the queue, so that `write` and `close` can report it
                self._encoding_error = error

    def _raise_encoding_error(self):
        if self._encoding_error is not None:
            raise RuntimeError(f"Recording {self._timestamp_filepath} failed") from self._encoding_error

    def close(self):
        self._pending_frames.put(None)
        self._encoder.join()
        self._video.release()
        with open(self._timestamp_filepath, "w") as jsonFile:
            json.dump(self._timestamps, jsonFile)
        self._raise_encoding_error()
