import pytest
from fake_realsense import FakeDevice

from droid.camera_utils.wrappers import multi_camera_wrapper
from droid.camera_utils.wrappers.multi_camera_wrapper import MultiCameraWrapper
from droid.camera_utils.wrappers.recorded_multi_camera_wrapper import RecordedMultiCameraWrapper

SERIALS = ["111", "222", "333"]
CAMERA_TYPES = {"111": "hand_camera", "222": "varied_camera", "333": "varied_camera"}


@pytest.fixture
def three_cameras(fake_sdk, monkeypatch):
    fake_sdk.devices = [FakeDevice(serial) for serial in SERIALS]
    monkeypatch.setattr(multi_camera_wrapper, "gather_zed_cameras", list)
    monkeypatch.setattr(multi_camera_wrapper, "get_camera_type", CAMERA_TYPES.get)
    monkeypatch.setattr(multi_camera_wrapper, "camera_type_dict", {"111": 0, "222": 1, "333": 1})
    return fake_sdk


def test_reads_every_camera(three_cameras):
    images, timestamps = MultiCameraWrapper().read_cameras()
    assert sorted(images["image"]) == SERIALS
    assert {key.split("_")[0] for key in timestamps} == set(SERIALS)


def test_settings_apply_by_camera_type(three_cameras):
    camera_kwargs = {"hand_camera": {"image": True, "resolution": (64, 48)}, "varied_camera": {"image": False}}
    images, _ = MultiCameraWrapper(camera_kwargs).read_cameras()
    assert {serial: image.shape for serial, image in images["image"].items()} == {"111": (48, 64, 4)}


def test_warns_about_configured_cameras_that_are_missing(three_cameras, capsys):
    three_cameras.devices.pop()
    MultiCameraWrapper()
    output = capsys.readouterr().out
    assert "(333) is in parameters.py but is not connected" in output
    assert "(111) is in" not in output


def test_advanced_calibration_runs_one_camera_at_a_time(three_cameras):
    cameras = MultiCameraWrapper()
    cameras.enable_advanced_calibration()
    cameras.set_calibration_mode("222")
    assert [pipeline.serial_number for pipeline in three_cameras.running] == ["222"]
    assert list(cameras.read_cameras()[0]["image"]) == ["222"]

    cameras.disable_advanced_calibration()
    cameras.set_trajectory_mode()
    assert sorted(cameras.read_cameras()[0]["image"]) == SERIALS


def test_disable_releases_every_camera(three_cameras):
    MultiCameraWrapper().disable_cameras()
    assert three_cameras.running == []


def test_recorded_frames_play_back_at_the_step_they_were_read(three_cameras, tmp_path):
    """Covers the path data collection relies on: frame `i` of a recording must be the image of timestep `i`."""
    cameras = MultiCameraWrapper({kind: {"resolution": (64, 36)} for kind in ["hand_camera", "varied_camera"]})
    cameras.read_cameras()  # Read before recording starts, so it must not be in the video
    cameras.start_recording(str(tmp_path))
    steps = [cameras.read_cameras() for _ in range(4)]
    cameras.stop_recording()
    cameras.read_cameras()

    recording = RecordedMultiCameraWrapper(str(tmp_path / "MP4"))
    assert sorted(recording.camera_dict) == SERIALS
    for index, (images, timestamps) in enumerate(steps):
        # Raises or returns None if a timestamp differs from the recorded one
        played = recording.read_cameras(index=index, camera_type_dict=CAMERA_TYPES, timestamp_dict=timestamps)
        for serial in SERIALS:
            assert played["image"][serial].shape == (240, 424, 3), "recordings should keep the full resolution"
            assert abs(played["image"][serial].mean() - images["image"][serial][:, :, :3].mean()) < 3
    recording.disable_cameras()
