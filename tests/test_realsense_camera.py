import numpy as np
import pytest
from fake_realsense import USB2_MODES, USB3_MODES, FakeDevice

from droid.camera_utils.camera_readers import realsense_camera
from droid.camera_utils.camera_readers.realsense_camera import (
    STANDARD_MODE,
    ColorMode,
    RealSenseCamera,
    gather_realsense_cameras,
    select_color_mode,
)


def open_camera(device, **reading_parameters):
    camera = RealSenseCamera(device)
    camera.set_reading_parameters(**reading_parameters)
    camera.set_trajectory_mode()
    return camera


### Finding cameras ###
def test_gather_returns_nothing_without_the_sdk(monkeypatch):
    monkeypatch.setattr(realsense_camera, "rs", None)
    assert gather_realsense_cameras() == []


def test_gather_finds_every_camera_and_recognizes_the_hand_camera(fake_sdk, monkeypatch):
    monkeypatch.setattr(realsense_camera, "hand_camera_id", "222")
    fake_sdk.devices = [FakeDevice("111"), FakeDevice("222")]
    cameras = gather_realsense_cameras()
    assert [(cam.serial_number, cam.is_hand_camera) for cam in cameras] == [("111", False), ("222", True)]


### Color modes ###
@pytest.mark.parametrize("available_fps, expected_fps", [([6, 15, 30, 60], 30), ([6, 10, 15], 15)])
def test_select_color_mode_picks_the_closest_frame_rate(available_fps, expected_fps):
    available = [ColorMode(1280, 720, fps) for fps in available_fps] + [ColorMode(640, 480, 30)]
    assert select_color_mode(available, ColorMode(1280, 720, 30)) == (1280, 720, expected_fps)


def test_select_color_mode_never_changes_resolution():
    with pytest.raises(ValueError, match="1280x720"):
        select_color_mode([ColorMode(640, 480, 30)], ColorMode(1280, 720, 30))


@pytest.mark.parametrize("modes", [USB3_MODES, USB2_MODES], ids=["USB 3", "USB 2"])
def test_camera_runs_in_the_standard_mode(fake_sdk, capsys, modes):
    open_camera(FakeDevice("111", modes=modes))
    assert fake_sdk.running[0].mode == STANDARD_MODE
    assert "WARNING" not in capsys.readouterr().out


def test_camera_warns_when_it_runs_slower(fake_sdk, capsys):
    open_camera(FakeDevice("111", modes=[(424, 240, 6)]))
    assert fake_sdk.running[0].mode == (424, 240, 6)
    assert "111 runs at 6 fps only" in capsys.readouterr().out


### Reading ###
def test_read_returns_one_full_resolution_bgra_view(fake_sdk):
    data, _ = open_camera(FakeDevice("111")).read_camera()
    assert list(data["image"]) == ["111"]
    assert data["image"]["111"].shape == (240, 424, 4)
    assert data["image"]["111"].dtype == np.uint8


@pytest.mark.parametrize("resize_func", [None, "cv2"])
def test_read_resizes_to_width_by_height(fake_sdk, resize_func):
    data, _ = open_camera(FakeDevice("111"), resolution=(128, 96), resize_func=resize_func).read_camera()
    assert data["image"]["111"].shape == (96, 128, 4)


def test_read_is_skipped_when_images_are_disabled(fake_sdk):
    assert open_camera(FakeDevice("111"), image=False).read_camera() == ({}, {})


def test_timestamps_use_measured_times(fake_sdk):
    _, timestamps = open_camera(FakeDevice("111")).read_camera()
    assert set(timestamps) == {"111_read_start", "111_read_end", "111_frame_received", "111_estimated_capture"}
    assert timestamps["111_frame_received"] == 1_000_001
    assert timestamps["111_estimated_capture"] == 999_971


def test_timestamps_are_estimated_when_the_camera_clock_is_unavailable(fake_sdk):
    fake_sdk.has_arrival_time = False
    fake_sdk.clock = "system_time"
    camera = open_camera(FakeDevice("111"))
    _, timestamps = camera.read_camera()
    assert timestamps["111_read_start"] <= timestamps["111_frame_received"]
    assert timestamps["111_estimated_capture"] == timestamps["111_frame_received"] - camera.latency


def test_errors_name_the_camera(fake_sdk):
    camera = open_camera(FakeDevice("111"))
    fake_sdk.frozen.add("111")
    with pytest.raises(RuntimeError, match="111 stopped sending frames"):
        camera.read_camera()

    fake_sdk.start_error = "Device or resource busy"
    with pytest.raises(RuntimeError, match="222 failed to open.*busy"):
        open_camera(FakeDevice("222"))


@pytest.mark.parametrize("unsupported", ["depth", "pointcloud"])
def test_unsupported_data_is_refused_rather_than_ignored(fake_sdk, unsupported):
    with pytest.raises(NotImplementedError):
        RealSenseCamera(FakeDevice("111")).set_reading_parameters(**{unsupported: True})


### Intrinsics ###
def test_intrinsics_use_the_same_key_as_images(fake_sdk):
    camera = open_camera(FakeDevice("111"))
    intrinsics = camera.get_intrinsics()
    assert intrinsics.keys() == camera.read_camera()[0]["image"].keys()
    np.testing.assert_array_equal(intrinsics["111"]["cameraMatrix"], [[910, 0, 212], [0, 909, 120], [0, 0, 1]])
    assert intrinsics["111"]["distCoeffs"].shape == (5,)


def test_returned_intrinsics_are_a_copy(fake_sdk):
    camera = open_camera(FakeDevice("111"))
    camera.get_intrinsics()["111"]["cameraMatrix"][:] = 0
    assert camera.get_intrinsics()["111"]["cameraMatrix"][0, 0] == 910


### Modes ###
def test_calibration_ignores_trajectory_resizing(fake_sdk):
    camera = open_camera(FakeDevice("111"), image=False, resolution=(128, 128))
    camera.set_calibration_mode()
    assert camera.current_mode == "calibration"
    assert camera.read_camera()[0]["image"]["111"].shape == (240, 424, 4)
    assert len(fake_sdk.started) == 1, "the camera should not restart when its settings stay the same"


def test_advanced_calibration_switches_to_high_resolution_and_back(fake_sdk):
    camera = open_camera(FakeDevice("111"))
    camera.enable_advanced_calibration()
    camera.set_calibration_mode()
    assert camera.read_camera()[0]["image"]["111"].shape == (1080, 1920, 4)
    assert camera.get_intrinsics()["111"]["cameraMatrix"][0, 2] == 960, "intrinsics should match the new resolution"

    camera.set_trajectory_mode()
    assert [pipeline.mode[:2] for pipeline in fake_sdk.started] == [(424, 240), (1920, 1080), (424, 240)]
    assert len(fake_sdk.running) == 1


def test_camera_can_be_disabled_twice_and_reopened(fake_sdk):
    camera = open_camera(FakeDevice("111"))
    camera.disable_camera()
    camera.disable_camera()
    assert not camera.is_running()
    assert fake_sdk.running == []

    camera.set_trajectory_mode()
    assert camera.is_running()
    assert "image" in camera.read_camera()[0]
