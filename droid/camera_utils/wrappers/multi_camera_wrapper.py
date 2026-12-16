import os
import random
from collections import defaultdict

import cv2

from droid.camera_utils.camera_readers.realsense_camera import gather_realsense_cameras
from droid.camera_utils.camera_readers.zed_camera import gather_zed_cameras
from droid.camera_utils.info import camera_type_dict, get_camera_name, get_camera_type


class MultiCameraWrapper:
    def __init__(self, camera_kwargs={}):
        # OpenCV would use every CPU for each small conversion, which delays the commands for a robot on this computer
        cv2.setNumThreads(1)

        # Open Cameras #
        cameras = gather_zed_cameras() + gather_realsense_cameras()
        self.camera_dict = {cam.serial_number: cam for cam in cameras}
        for cam_id in camera_type_dict:
            if cam_id and cam_id not in self.camera_dict:
                print(f"WARNING: {get_camera_name(cam_id)} ({cam_id}) is in parameters.py but is not connected")

        # Set Correct Parameters #
        for cam_id in self.camera_dict.keys():
            cam_type = get_camera_type(cam_id)
            curr_cam_kwargs = camera_kwargs.get(cam_type, {})
            self.camera_dict[cam_id].set_reading_parameters(**curr_cam_kwargs)

        # Launch Camera #
        self.set_trajectory_mode()

    ### Calibration Functions ###
    def get_camera(self, camera_id):
        return self.camera_dict[camera_id]

    def enable_advanced_calibration(self):
        for cam in self.camera_dict.values():
            cam.enable_advanced_calibration()

    def disable_advanced_calibration(self):
        for cam in self.camera_dict.values():
            cam.disable_advanced_calibration()

    def set_calibration_mode(self, cam_id):
        # If High Res Calibration, Only One Can Run #
        close_all = any([cam.high_res_calibration for cam in self.camera_dict.values()])

        if close_all:
            for curr_cam_id in self.camera_dict:
                if curr_cam_id != cam_id:
                    self.camera_dict[curr_cam_id].disable_camera()

        self.camera_dict[cam_id].set_calibration_mode()

    def set_trajectory_mode(self):
        # If High Res Calibration, Close All #
        close_all = any(
            [cam.high_res_calibration and cam.current_mode == "calibration" for cam in self.camera_dict.values()]
        )

        if close_all:
            for cam in self.camera_dict.values():
                cam.disable_camera()

        # Put All Cameras In Trajectory Mode #
        for cam in self.camera_dict.values():
            cam.set_trajectory_mode()

    ### Data Storing Functions ###
    def start_recording(self, recording_folderpath):
        for cam in self.camera_dict.values():
            subdir = os.path.join(recording_folderpath, cam.recording_format.upper())
            os.makedirs(subdir, exist_ok=True)
            cam.start_recording(os.path.join(subdir, cam.serial_number + "." + cam.recording_format))

    def stop_recording(self):
        for cam in self.camera_dict.values():
            cam.stop_recording()

    ### Basic Camera Functions ###
    def read_cameras(self):
        full_obs_dict = defaultdict(dict)
        full_timestamp_dict = {}

        # Read Cameras In Randomized Order #
        all_cam_ids = list(self.camera_dict.keys())
        random.shuffle(all_cam_ids)

        for cam_id in all_cam_ids:
            if not self.camera_dict[cam_id].is_running():
                continue
            data_dict, timestamp_dict = self.camera_dict[cam_id].read_camera()

            for key in data_dict:
                full_obs_dict[key].update(data_dict[key])
            full_timestamp_dict.update(timestamp_dict)

        return full_obs_dict, full_timestamp_dict

    def disable_cameras(self):
        for camera in self.camera_dict.values():
            camera.disable_camera()
