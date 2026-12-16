"""A stand-in for the parts of pyrealsense2 that DROID uses, modeled on the D435s it was developed with."""
from types import SimpleNamespace

import numpy as np

USB3_MODES = [(1920, 1080, 30), (1920, 1080, 15), (1280, 720, 30), (640, 480, 60), (424, 240, 30), (424, 240, 15)]
USB2_MODES = [(1920, 1080, 8), (1280, 720, 15), (640, 480, 30), (424, 240, 30), (424, 240, 15)]


class FakeProfile:
    def __init__(self, mode, stream="color", pixel_format="bgra8"):
        self._mode, self._stream, self._format = mode, stream, pixel_format

    def stream_type(self):
        return self._stream

    def format(self):  # noqa: A003
        return self._format

    def fps(self):
        return self._mode[2]

    def as_video_stream_profile(self):
        return self

    def width(self):
        return self._mode[0]

    def height(self):
        return self._mode[1]

    def get_intrinsics(self):
        width, height, _ = self._mode
        return SimpleNamespace(fx=910.0, fy=909.0, ppx=width / 2, ppy=height / 2, coeffs=[0.0] * 5)


class FakeDevice:
    def __init__(self, serial_number, modes=USB3_MODES):
        self.info = {"serial_number": serial_number}
        self.modes = modes

    def get_info(self, key):
        return self.info[key]

    def query_sensors(self):
        # Like the real camera, also offer streams that must not be picked: depth, and color in another format
        profiles = [FakeProfile(mode) for mode in self.modes]
        profiles += [FakeProfile((1280, 720, 90), stream="depth"), FakeProfile((1280, 720, 20), pixel_format="rgb8")]
        return [SimpleNamespace(get_stream_profiles=lambda: profiles)]


class FakeFrame:
    def __init__(self, sdk, mode, index):
        self._sdk, self._mode, self._index = sdk, mode, index

    def get_color_frame(self):
        return self

    def get_data(self):
        width, height, _ = self._mode
        image = np.full((height, width, 4), 255, dtype=np.uint8)
        image[:, :, :3] = (self._index * 40) % 256
        return image

    def supports_frame_metadata(self, key):
        return self._sdk.has_arrival_time

    def get_frame_metadata(self, key):
        return 1_000_000 + self._index

    def get_frame_timestamp_domain(self):
        return self._sdk.clock

    def get_timestamp(self):
        return 999_970.6 + self._index


class FakePipeline:
    def __init__(self, sdk):
        self._sdk = sdk
        self._frame_count = 0
        self.running = False

    def start(self, config):
        if self._sdk.start_error:
            raise RuntimeError(self._sdk.start_error)
        self.serial_number, self.mode = config.serial_number, config.mode
        self.running = True
        self._sdk.started.append(self)
        return SimpleNamespace(get_stream=lambda stream: FakeProfile(self.mode))

    def stop(self):
        assert self.running, "stopping a pipeline that is not running is an error in the real SDK"
        self.running = False

    def wait_for_frames(self, timeout_ms):
        if self.serial_number in self._sdk.frozen:
            raise RuntimeError("Frame didn't arrive within " + str(timeout_ms))
        self._frame_count += 1
        return FakeFrame(self._sdk, self.mode, self._frame_count)


class FakeConfig:
    def enable_device(self, serial_number):
        self.serial_number = serial_number

    def enable_stream(self, stream, width, height, pixel_format, fps):
        assert (stream, pixel_format) == ("color", "bgra8")
        self.mode = (width, height, fps)


class FakeRealSenseSDK:
    camera_info = SimpleNamespace(serial_number="serial_number")
    stream = SimpleNamespace(color="color")
    format = SimpleNamespace(bgra8="bgra8")  # noqa: A003
    frame_metadata_value = SimpleNamespace(time_of_arrival="time_of_arrival")
    timestamp_domain = SimpleNamespace(global_time="global_time", system_time="system_time")
    config = FakeConfig

    def __init__(self):
        self.devices = []
        self.started = []  # Every pipeline ever started, in order
        self.frozen = set()  # Serial numbers of cameras that stop sending frames
        self.start_error = None
        self.has_arrival_time = True
        self.clock = "global_time"

    def context(self):
        return SimpleNamespace(query_devices=lambda: self.devices)

    def pipeline(self):
        return FakePipeline(self)

    @property
    def running(self):
        return [pipeline for pipeline in self.started if pipeline.running]
