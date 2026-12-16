import pytest
from fake_realsense import FakeRealSenseSDK

from droid.camera_utils.camera_readers import realsense_camera


@pytest.fixture
def fake_sdk(monkeypatch):
    """Replaces pyrealsense2 with a fake that has no cameras until a test plugs some in."""
    sdk = FakeRealSenseSDK()
    monkeypatch.setattr(realsense_camera, "rs", sdk)
    return sdk
