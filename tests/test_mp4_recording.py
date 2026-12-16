from types import SimpleNamespace

import numpy as np
import pytest

from droid.camera_utils.recording_readers.mp4_reader import MP4Reader
from droid.camera_utils.recording_writers.mp4_writer import MP4Writer

BRIGHTNESS = [20, 80, 140, 200]


def record(path, width, height):
    writer = MP4Writer(str(path), resolution=(width, height))
    for index, brightness in enumerate(BRIGHTNESS):
        writer.write(np.full((height, width, 4), brightness, dtype=np.uint8), timestamp=1000 + index)
    writer.close()


def open_recording(path, **reading_parameters):
    reader = MP4Reader(str(path), "111")
    reader.set_reading_parameters(**reading_parameters)
    return reader


def test_round_trip_keeps_frames_timestamps_and_size(tmp_path):
    record(tmp_path / "111.mp4", 320, 180)
    reader = open_recording(tmp_path / "111.mp4")
    assert reader.get_frame_resolution() == (320, 180)
    assert reader.get_frame_count() == len(BRIGHTNESS)
    for index, brightness in enumerate(BRIGHTNESS):
        data, timestamp = reader.read_camera(return_timestamp=True)
        assert timestamp == 1000 + index
        assert data["image"]["111"].mean() == pytest.approx(brightness, abs=3)
    assert reader.read_camera() is None, "reading past the end should report that there is no frame"


@pytest.mark.parametrize("index", [0, 2])
def test_rewinding_returns_the_requested_frame(tmp_path, index):
    record(tmp_path / "111.mp4", 320, 180)
    reader = open_recording(tmp_path / "111.mp4")
    for _ in range(3):
        reader.read_camera()
    reader.set_frame_index(index)
    data, timestamp = reader.read_camera(return_timestamp=True)
    assert timestamp == 1000 + index
    assert data["image"]["111"].mean() == pytest.approx(BRIGHTNESS[index], abs=3)


def test_side_by_side_stereo_recordings_are_still_split(tmp_path):
    record(tmp_path / "111.mp4", 640, 180)
    images = open_recording(tmp_path / "111.mp4").read_camera()["image"]
    assert {key: image.shape for key, image in images.items()} == {"111_left": (180, 320, 3), "111_right": (180, 320, 3)}


def test_recording_without_timestamps_can_be_read(tmp_path):
    record(tmp_path / "111.mp4", 320, 180)
    (tmp_path / "111_timestamps.json").unlink()
    _, timestamp = open_recording(tmp_path / "111.mp4").read_camera(return_timestamp=True)
    assert timestamp is None


def test_image_can_be_modified_after_writing_it(tmp_path):
    """Encoding happens later, in another thread, so it must not depend on the caller's array."""
    writer = MP4Writer(str(tmp_path / "111.mp4"), resolution=(320, 180))
    for index in range(20):
        image = np.full((180, 320, 4), 200, dtype=np.uint8)
        writer.write(image, timestamp=index)
        image[:] = 0
    writer.close()
    reader = open_recording(tmp_path / "111.mp4")
    assert all(reader.read_camera()["image"]["111"].mean() > 190 for _ in range(20))


def test_encoding_failure_is_reported_and_does_not_hang(tmp_path):
    def fail(frame):
        raise OSError("disk full")

    writer = MP4Writer(str(tmp_path / "111.mp4"), resolution=(320, 180))
    writer._video = SimpleNamespace(write=fail, release=lambda: None)
    writer.write(np.zeros((180, 320, 4), dtype=np.uint8), timestamp=0)
    with pytest.raises(RuntimeError, match="failed"):
        writer.close()
    with pytest.raises(RuntimeError, match="failed"):
        writer.write(np.zeros((180, 320, 4), dtype=np.uint8), timestamp=1)


def test_unwritable_path_is_reported(tmp_path):
    with pytest.raises(RuntimeError, match="Could not open"):
        MP4Writer(str(tmp_path / "missing" / "111.mp4"), resolution=(320, 180))
