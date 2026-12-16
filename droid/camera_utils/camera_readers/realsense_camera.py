"""
realsense_camera.py

RealSense counterpart of `ZedCamera`, with the same interface so the rest of DROID can use either one.

The one difference callers can see: a RealSense has a single color view instead of a stereo pair, so images and
intrinsics are keyed by `<serial>` rather than `<serial>_left` / `<serial>_right`. Images are BGRA, as for the ZEDs.
"""
from copy import deepcopy
from typing import List, NamedTuple

import cv2
import numpy as np

from droid.camera_utils.recording_writers.mp4_writer import MP4Writer
from droid.misc.parameters import hand_camera_id
from droid.misc.time import time_ms

try:
    import pyrealsense2 as rs
except ModuleNotFoundError:
    rs = None
    print("WARNING: You have not setup the RealSense cameras, and currently cannot use them")


class ColorMode(NamedTuple):
    width: int
    height: int
    fps: int


# Small and slow on purpose: recording 1280x720 at 30 fps kept the computer so busy that commands for the robot it also
# controls arrived too late. 424x240 shows the same field of view, and 15 fps is one image per step of the control loop.
STANDARD_MODE = ColorMode(424, 240, 15)
HIGH_RES_MODE = ColorMode(1920, 1080, 30)

# Generous, because the first frame after opening a camera can take over a second to arrive
FRAME_TIMEOUT_MS = 5000

resize_func_map = {"cv2": cv2.resize, None: cv2.resize}


def gather_realsense_cameras():
    if rs is None:
        return []
    return [RealSenseCamera(device) for device in rs.context().query_devices()]


def get_color_modes(device) -> List[ColorMode]:
    """Lists the BGRA color modes a device offers, which depend on the speed of its USB link."""
    modes = set()
    for sensor in device.query_sensors():
        for profile in sensor.get_stream_profiles():
            if profile.stream_type() == rs.stream.color and profile.format() == rs.format.bgra8:
                video = profile.as_video_stream_profile()
                modes.add(ColorMode(video.width(), video.height(), video.fps()))
    return sorted(modes)


def select_color_mode(available: List[ColorMode], requested: ColorMode) -> ColorMode:
    """Picks the requested resolution at the highest available frame rate up to the requested one.

    Resolution is never traded for speed: the 4:3 RealSense resolutions crop the field of view, which would silently
    change what a policy sees and invalidate the camera's calibration.
    """
    suitable = [mode for mode in available if mode[:2] == requested[:2] and mode.fps <= requested.fps]
    if not suitable:
        raise ValueError(f"No {requested.width}x{requested.height} color mode, only: {[tuple(m) for m in available]}")
    return max(suitable)


class RealSenseCamera:
    recording_format = "mp4"

    def __init__(self, device):
        # Save Parameters #
        self.serial_number = device.get_info(rs.camera_info.serial_number)
        self.is_hand_camera = self.serial_number == hand_camera_id
        self.high_res_calibration = False
        self.current_mode = None
        self.color_mode = None
        self._requested_color_mode = None
        self._available_color_modes = get_color_modes(device)
        self._pipeline = None
        self._recorder = None

        print("Opening RealSense: ", self.serial_number)

    def enable_advanced_calibration(self):
        self.high_res_calibration = True

    def disable_advanced_calibration(self):
        self.high_res_calibration = False

    def set_reading_parameters(
        self,
        image=True,
        depth=False,
        pointcloud=False,
        concatenate_images=False,  # No effect: there is only one view
        resolution=(0, 0),
        resize_func=None,
    ):
        if depth or pointcloud:
            raise NotImplementedError("Only color images are supported for RealSense cameras")
        self.traj_image = image
        self.traj_resolution = tuple(resolution)
        self.resize_func = resize_func_map[resize_func]

    ### Camera Modes ###
    def set_calibration_mode(self):
        self.skip_reading = False
        self.output_resolution = (0, 0)
        self._open(HIGH_RES_MODE if self.high_res_calibration else STANDARD_MODE)
        self.current_mode = "calibration"

    def set_trajectory_mode(self):
        self.skip_reading = not self.traj_image
        self.output_resolution = self.traj_resolution
        self._open(STANDARD_MODE)
        self.current_mode = "trajectory"

    def _open(self, requested: ColorMode):
        if self._pipeline is not None and self._requested_color_mode == requested:
            return
        self.disable_camera()

        color_mode = select_color_mode(self._available_color_modes, requested)
        config = rs.config()
        config.enable_device(self.serial_number)
        config.enable_stream(rs.stream.color, color_mode.width, color_mode.height, rs.format.bgra8, color_mode.fps)
        pipeline = rs.pipeline()
        try:
            profile = pipeline.start(config)
        except RuntimeError as error:
            raise RuntimeError(
                f"RealSense {self.serial_number} failed to open, is another program using it? ({error})"
            ) from error

        self._pipeline = pipeline
        self._requested_color_mode = requested
        self.color_mode = color_mode
        self.latency = int(2.5 * (1e3 / color_mode.fps))
        self._intrinsics = {self.serial_number: self._process_intrinsics(profile)}
        if color_mode.fps < requested.fps:
            print(f"WARNING: RealSense {self.serial_number} runs at {color_mode.fps} fps only. Is it on a USB 3 port?")

    ### Calibration Utilities ###
    def _process_intrinsics(self, profile):
        params = profile.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
        return {
            "cameraMatrix": np.array([[params.fx, 0, params.ppx], [0, params.fy, params.ppy], [0, 0, 1]]),
            "distCoeffs": np.array(params.coeffs),
        }

    def get_intrinsics(self):
        return deepcopy(self._intrinsics)

    ### Recording Utilities ###
    def start_recording(self, filename):
        """Records every frame returned by `read_camera`, at full resolution."""
        self._recorder = MP4Writer(filename, resolution=self.color_mode[:2])

    def stop_recording(self):
        if self._recorder is not None:
            self._recorder.close()
            self._recorder = None

    ### Basic Camera Utilities ###
    def _get_frame_timestamps(self, frame):
        """Returns when a frame reached this computer and when it was captured, in ms on this computer's clock."""
        arrival = rs.frame_metadata_value.time_of_arrival
        received = int(frame.get_frame_metadata(arrival)) if frame.supports_frame_metadata(arrival) else time_ms()
        has_capture_time = frame.get_frame_timestamp_domain() == rs.timestamp_domain.global_time
        captured = int(frame.get_timestamp()) if has_capture_time else received - self.latency
        return received, captured

    def read_camera(self):
        # Skip if Read Unnecesary #
        if self.skip_reading:
            return {}, {}

        # Read Camera #
        timestamp_dict = {self.serial_number + "_read_start": time_ms()}
        try:
            frame = self._pipeline.wait_for_frames(FRAME_TIMEOUT_MS).get_color_frame()
        except RuntimeError as error:
            raise RuntimeError(f"RealSense {self.serial_number} stopped sending frames ({error})") from error
        timestamp_dict[self.serial_number + "_read_end"] = time_ms()

        # Benchmark Latency #
        received_time, capture_time = self._get_frame_timestamps(frame)
        timestamp_dict[self.serial_number + "_frame_received"] = received_time
        timestamp_dict[self.serial_number + "_estimated_capture"] = capture_time

        # Return Data #
        image = np.asanyarray(frame.get_data()).copy()
        if self._recorder is not None:
            self._recorder.write(image, received_time)
        if self.output_resolution != (0, 0):
            image = self.resize_func(image, self.output_resolution)
        return {"image": {self.serial_number: image}}, timestamp_dict

    def disable_camera(self):
        self.stop_recording()
        if self._pipeline is not None:
            self._pipeline.stop()
            self._pipeline = None
        self.current_mode = "disabled"

    def is_running(self):
        return self.current_mode != "disabled"
