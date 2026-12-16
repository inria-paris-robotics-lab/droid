"""
Checks the real cameras. Stop the camera viewer first, since only one program can use a camera at a time, then run:
    docker compose -f .docker/realsense/docker-compose.yaml run --rm cameras -m pytest -m hardware
"""
import time

import numpy as np
import pytest

from droid.camera_utils.info import camera_type_dict
from droid.camera_utils.wrappers.multi_camera_wrapper import MultiCameraWrapper
from droid.camera_utils.wrappers.recorded_multi_camera_wrapper import RecordedMultiCameraWrapper
from droid.misc.time import time_ms

pytestmark = pytest.mark.hardware

CONTROL_HZ = 15  # RobotEnv.control_hz


@pytest.fixture(scope="module")
def cameras():
    wrapper = MultiCameraWrapper()
    for _ in range(30):  # Let the automatic exposure settle
        wrapper.read_cameras()
    yield wrapper
    wrapper.disable_cameras()


def run_control_loop(cameras, steps):
    """Reads the cameras at the rate of the robot control loop. Returns the readings and how long each one took."""
    readings, durations = [], []
    for _ in range(steps):
        start = time.monotonic()
        readings.append(cameras.read_cameras())
        durations.append(time.monotonic() - start)
        time.sleep(max(0, 1 / CONTROL_HZ - durations[-1]))
    return readings, durations


def test_the_cameras_in_parameters_are_the_connected_ones(cameras):
    assert len(camera_type_dict) == 3, "the three camera ids in parameters.py should be set and different"
    assert set(cameras.camera_dict) == set(camera_type_dict)


def test_images_are_real_pictures(cameras):
    images = cameras.read_cameras()[0]["image"]
    assert set(images) == set(camera_type_dict)
    for serial, image in images.items():
        assert image.shape == (240, 424, 4)
        assert 10 < image[:, :, :3].mean() < 245, f"{serial} is almost completely dark or overexposed"
        assert image[:, :, :3].std() > 5, f"{serial} shows no detail"


def test_every_control_step_gets_a_new_recent_image(cameras):
    readings, durations = run_control_loop(cameras, steps=10 * CONTROL_HZ)
    for serial, camera in cameras.camera_dict.items():
        captures = np.array([timestamps[serial + "_estimated_capture"] for _, timestamps in readings])
        ages = np.array([timestamps[serial + "_read_end"] for _, timestamps in readings]) - captures
        print(f"{serial}: {camera.color_mode.fps} fps, image age median {np.median(ages):.0f} ms, max {ages.max()} ms")
        assert np.all(np.diff(captures) > 0), f"{serial} returned the same image twice"
        assert np.all(ages >= 0)
        assert np.median(ages) < 2.5 * 1000 / camera.color_mode.fps
    print(f"reading all cameras: median {1e3 * np.median(durations):.0f} ms, max {1e3 * max(durations):.0f} ms")
    assert np.median(durations) < 1 / CONTROL_HZ


def test_image_is_not_stale_after_a_pause(cameras):
    """Calibration stops the arm, waits, then reads: it must not get an image from while the arm was moving."""
    time.sleep(1)
    resumed = time_ms()
    _, timestamps = cameras.read_cameras()
    for serial, camera in cameras.camera_dict.items():
        assert resumed - timestamps[serial + "_estimated_capture"] < 4 * 1000 / camera.color_mode.fps


def test_recording_matches_what_was_read(cameras, tmp_path):
    cameras.start_recording(str(tmp_path))
    readings, durations = run_control_loop(cameras, steps=2 * CONTROL_HZ)
    cameras.stop_recording()
    print(f"reading and recording: median {1e3 * np.median(durations):.0f} ms, max {1e3 * max(durations):.0f} ms")

    camera_types = {serial: "varied_camera" for serial in cameras.camera_dict}
    recording = RecordedMultiCameraWrapper(str(tmp_path / "MP4"))
    for index, (live, timestamps) in enumerate(readings):
        played = recording.read_cameras(index=index, camera_type_dict=camera_types, timestamp_dict=timestamps)
        for serial, image in live["image"].items():
            difference = np.abs(played["image"][serial].astype(int) - image[:, :, :3].astype(int)).mean()
            assert difference < 10, f"{serial} frame {index} differs from the image that was read"
    recording.disable_cameras()


def test_high_resolution_calibration_and_back(cameras):
    serial = next(iter(camera_type_dict))
    cameras.enable_advanced_calibration()
    cameras.set_calibration_mode(serial)
    images = cameras.read_cameras()[0]["image"]
    assert {key: image.shape for key, image in images.items()} == {serial: (1080, 1920, 4)}

    cameras.set_trajectory_mode()
    cameras.disable_advanced_calibration()
    images = cameras.read_cameras()[0]["image"]
    assert {image.shape for image in images.values()} == {(240, 424, 4)} and len(images) == 3
